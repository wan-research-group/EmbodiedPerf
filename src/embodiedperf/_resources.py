"""Private CPU/GPU resource collection backend."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

import psutil

from ._resources_perf import ResourceCollectionError


_MIB = 1024.0 * 1024.0
_MAX_RESOURCE_SAMPLES_PER_EPISODE = 100_000
_MAX_DCGM_SAMPLES_PER_SESSION = 100_000
_DEFAULT_POWERCAP_ROOT = Path("/sys/class/powercap")
_DCGM_FIELD_SPECS = (
    (1001, "gr_engine_active_pct", "dcgm_dmon.gr_engine_active", "percent"),
    (1002, "sm_active_pct", "dcgm_dmon.sm_active", "percent"),
    (1003, "sm_occupancy_pct", "dcgm_dmon.sm_occupancy", "percent"),
    (1004, "tensor_active_pct", "dcgm_dmon.tensor_active", "percent"),
    (1005, "dram_active_pct", "dcgm_dmon.dram_active", "percent"),
    (1006, "fp64_active_pct", "dcgm_dmon.fp64_active", "percent"),
    (1007, "fp32_active_pct", "dcgm_dmon.fp32_active", "percent"),
    (1008, "fp16_active_pct", "dcgm_dmon.fp16_active", "percent"),
    (1009, "pcie_tx_bytes_per_s", "dcgm_dmon.pcie_tx_bytes", "bytes_per_second"),
    (1010, "pcie_rx_bytes_per_s", "dcgm_dmon.pcie_rx_bytes", "bytes_per_second"),
)
_DCGM_VALUE_KEYS = tuple(spec[1] for spec in _DCGM_FIELD_SPECS)
_DCGM_FIELD_UNITS = {spec[1]: spec[3] for spec in _DCGM_FIELD_SPECS}
_DCGM_PERCENT_KEYS = tuple(
    key for key, unit in _DCGM_FIELD_UNITS.items() if unit == "percent"
)
_DCGM_PCIE_KEYS = tuple(
    key for key, unit in _DCGM_FIELD_UNITS.items() if unit == "bytes_per_second"
)
_IO_COUNTER_KEYS = (
    "read_bytes",
    "write_bytes",
    "logical_read_bytes",
    "logical_write_bytes",
)
_DCGM_STAGE_ALIGNMENT_LAG_INTERVALS = 2.5
# NVML clocks-throttle/event reason bits (stable ABI values).
_GPU_THROTTLE_REASONS = (
    ("gpu_idle", 0x1),
    ("applications_clocks_setting", 0x2),
    ("sw_power_cap", 0x4),
    ("hw_slowdown", 0x8),
    ("sync_boost", 0x10),
    ("sw_thermal_slowdown", 0x20),
    ("hw_thermal_slowdown", 0x40),
    ("hw_power_brake_slowdown", 0x80),
    ("display_clock_setting", 0x100),
)
# Bits that indicate the device was actually slowed down (idle and
# application clock settings are excluded on purpose).
_GPU_ACTIVE_THROTTLE_MASK = 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80
_GPU_VIOLATION_POLICIES = (("power", 0), ("thermal", 1))
_ALLOCATOR_STAT_KEYS = (
    ("allocated_bytes", "allocated_bytes.all.current"),
    ("reserved_bytes", "reserved_bytes.all.current"),
    ("active_bytes", "active_bytes.all.current"),
    ("inactive_split_bytes", "inactive_split_bytes.all.current"),
)


class _RaplZone:
    __slots__ = ("energy_path", "max_range_uj", "last_raw_uj", "cumulative_uj")

    def __init__(self, energy_path: Path, max_range_uj: int, initial_uj: int) -> None:
        self.energy_path = energy_path
        self.max_range_uj = max_range_uj
        self.last_raw_uj = initial_uj
        self.cumulative_uj = 0

    def advance(self, raw_uj: int) -> None:
        delta = raw_uj - self.last_raw_uj
        if delta < 0:
            delta += self.max_range_uj
        if delta < 0:
            raise ResourceCollectionError("RAPL counter moved backwards beyond range")
        self.cumulative_uj += delta
        self.last_raw_uj = raw_uj


class _RaplCollector:
    """Cumulative package/DRAM socket energy from Linux powercap RAPL.

    RAPL counters cover the whole socket, not one process; the exported
    fields are named accordingly and never claim process attribution.
    """

    def __init__(self, root: str | Path = _DEFAULT_POWERCAP_ROOT) -> None:
        base = Path(root)
        self._packages: list[_RaplZone] = []
        self._dram: list[_RaplZone] = []
        try:
            zone_dirs = sorted(
                path
                for path in base.glob("intel-rapl:*")
                if path.is_dir() and ":" in path.name
            )
            for zone_dir in zone_dirs:
                self._add_zone(zone_dir)
                for child in sorted(zone_dir.glob("intel-rapl:*:*")):
                    if child.is_dir():
                        self._add_zone(child)
        except OSError as exc:
            raise ResourceCollectionError(
                "CPU RAPL energy was requested but powercap is unreadable"
            ) from exc
        if not self._packages:
            raise ResourceCollectionError(
                "CPU RAPL energy was requested but no readable package zone exists"
            )

    def _add_zone(self, zone_dir: Path) -> None:
        name_path = zone_dir / "name"
        energy_path = zone_dir / "energy_uj"
        range_path = zone_dir / "max_energy_range_uj"
        if not (name_path.is_file() and energy_path.is_file()):
            return
        name = name_path.read_text(encoding="ascii").strip()
        if name.startswith("package"):
            group = self._packages
        elif name == "dram":
            group = self._dram
        else:
            return
        max_range = int(range_path.read_text(encoding="ascii").strip())
        initial = int(energy_path.read_text(encoding="ascii").strip())
        if max_range <= 0 or initial < 0:
            raise ResourceCollectionError("RAPL zone reported invalid counters")
        group.append(_RaplZone(energy_path, max_range, initial))

    def sample(self) -> dict[str, float | None]:
        try:
            for zone in (*self._packages, *self._dram):
                zone.advance(int(zone.energy_path.read_text(encoding="ascii").strip()))
        except (OSError, ValueError) as exc:
            raise ResourceCollectionError("RAPL sampling failed") from exc
        package_j = sum(zone.cumulative_uj for zone in self._packages) / 1_000_000.0
        dram_j = (
            sum(zone.cumulative_uj for zone in self._dram) / 1_000_000.0
            if self._dram
            else None
        )
        return {"package_j": package_j, "dram_j": dram_j}


def _read_vm_hwm_bytes(pid: int) -> int | None:
    """Kernel lifetime peak-RSS high watermark from /proc/<pid>/status."""

    try:
        with open(f"/proc/{pid}/status", "rb") as stream:
            for line in stream:
                if line.startswith(b"VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _read_pid_parent(pid: int) -> int | None:
    """Return the ppid from /proc/<pid>/stat, or None if the process is gone."""

    try:
        with open(f"/proc/{pid}/stat", "rb") as stream:
            data = stream.read()
    except OSError:
        return None
    try:
        return int(data.rpartition(b")")[2].split()[1])
    except (IndexError, ValueError):
        return None


class _PerCpuStatCollector:
    """System-wide per-logical-CPU busy/total time snapshots from /proc/stat.

    Snapshots are whole-machine evidence (every process, all cores), not a
    process attribution; busy excludes idle and iowait. Values are jiffy
    quantized. No frequency normalization is applied — utilization is time
    busy over time elapsed at whatever clock the core ran.
    """

    def __init__(self, stat_path: str | Path = "/proc/stat") -> None:
        self._path = Path(stat_path)
        self._ticks_per_s = float(os.sysconf("SC_CLK_TCK"))
        if self._ticks_per_s <= 0.0:
            raise ResourceCollectionError("SC_CLK_TCK reported a non-positive rate")
        first = self.snapshot()
        if not first[0]:
            raise ResourceCollectionError(
                f"no per-cpu lines were found in {self._path}"
            )

    def snapshot(self) -> tuple[list[float], list[float]]:
        """Return cumulative (busy_s, total_s) per logical CPU."""

        busy_s: list[float] = []
        total_s: list[float] = []
        try:
            lines = self._path.read_text(encoding="ascii").splitlines()
        except OSError as exc:
            raise ResourceCollectionError(f"{self._path} became unreadable") from exc
        for line in lines:
            parts = line.split()
            if not parts or not parts[0].startswith("cpu") or parts[0] == "cpu":
                continue
            try:
                fields = [int(value) for value in parts[1:]]
            except ValueError as exc:
                raise ResourceCollectionError(
                    f"{self._path} contains an invalid cpu line"
                ) from exc
            while len(fields) < 8:
                fields.append(0)
            user, nice, system, idle, iowait, irq, softirq, steal = fields[:8]
            busy = user + nice + system + irq + softirq + steal
            total = busy + idle + iowait
            if busy < 0 or total < 0:
                raise ResourceCollectionError(
                    f"{self._path} reported negative cpu time"
                )
            busy_s.append(busy / self._ticks_per_s)
            total_s.append(total / self._ticks_per_s)
        return busy_s, total_s


def summarize_percpu(
    begin: tuple[Sequence[float], Sequence[float]],
    end: tuple[Sequence[float], Sequence[float]],
) -> dict[str, Any]:
    """Per-core utilization between two _PerCpuStatCollector snapshots."""

    begin_busy, begin_total = begin
    end_busy, end_total = end
    if not (
        len(begin_busy) == len(begin_total) == len(end_busy) == len(end_total)
    ) or not begin_busy:
        raise ResourceCollectionError(
            "per-cpu snapshots changed shape during the episode"
        )
    busy_s: list[float] = []
    total_s: list[float] = []
    busy_pct: list[float | None] = []
    for index in range(len(begin_busy)):
        busy = float(end_busy[index]) - float(begin_busy[index])
        total = float(end_total[index]) - float(begin_total[index])
        if busy < 0.0 or total < 0.0:
            raise ResourceCollectionError(
                "per-cpu counters decreased during the episode"
            )
        busy_s.append(busy)
        total_s.append(total)
        busy_pct.append(busy / total * 100.0 if total > 0.0 else None)
    observed = [value for value in busy_pct if value is not None]
    return {
        "scope": "system_wide_per_logical_cpu",
        "clock_normalization": "none",
        "logical_cpu_count": len(busy_s),
        "busy_s": busy_s,
        "total_s": total_s,
        "busy_pct": busy_pct,
        "mean_busy_pct": sum(observed) / len(observed) if observed else None,
        "max_busy_pct": max(observed) if observed else None,
    }


class _ProcessTreeCollector:
    """Process-tree CPU/RSS plus cumulative disk I/O.

    Cumulative counters (CPU seconds, I/O bytes) accumulate per-process
    deltas keyed by (pid, create_time) so a child exiting mid-run never
    makes a tree-wide counter go backwards. ``logical_*`` I/O counts bytes
    passed to read()/write() syscalls including page-cache hits (rchar and
    wchar), while ``read_bytes``/``write_bytes`` are storage-layer bytes.

    ``vm_hwm_bytes`` sums each process's kernel peak-RSS high watermark
    (``VmHWM``), keeping the last-seen watermark of exited children. The
    per-process peaks need not be simultaneous, so the sum is an upper
    bound on the true tree-wide peak; the sampled ``rss_bytes`` maximum is
    the matching lower bound.

    Tree discovery is incremental: each sample lists ``/proc`` once and reads
    ``/proc/<pid>/stat`` only for previously unseen pids, so the per-sample
    cost scales with the tree size instead of the whole machine's process
    count. Membership is sticky — a descendant once observed stays tracked
    (even across orphan reparenting) until it exits. A child whose parent was
    born and exited entirely between two samples cannot be attributed and is
    missed, exactly as with full-scan discovery.
    """

    def __init__(
        self, pid: int | None = None, exclude_pids: Sequence[int] = ()
    ) -> None:
        self._root_pid = int(pid if pid is not None else os.getpid())
        try:
            root = psutil.Process(self._root_pid)
        except psutil.NoSuchProcess as exc:
            raise ResourceCollectionError(
                "cannot inspect the profiler process tree"
            ) from exc
        self._excluded = {int(value) for value in exclude_pids}
        self._members: set[int] = {self._root_pid}
        self._member_create_time: dict[int, float] = {}
        self._known_pids: set[int] = set()
        self._parent_by_pid: dict[int, int] = {}
        self._previous_cpu_by_process: dict[tuple[int, float], float] = {}
        self._previous_io_by_process: dict[
            tuple[int, float], tuple[int, int, int, int]
        ] = {}
        self._cumulative_cpu_s = 0.0
        self._cumulative_io = [0, 0, 0, 0]
        self._cpu_count = psutil.cpu_count(logical=True) or 1
        self.last_pids: frozenset[int] = frozenset()
        try:
            io = root.io_counters()
            self._io_supported = hasattr(io, "read_chars")
        except Exception:
            self._io_supported = False
        self._hwm_by_process: dict[tuple[int, float], int] = {}
        self._exited_hwm_bytes = 0
        self._hwm_supported = _read_vm_hwm_bytes(self._root_pid) is not None
        self._discover()

    def _classify(self, pid: int) -> None:
        chain: list[int] = []
        cursor = pid
        while True:
            if cursor in self._excluded:
                return
            if cursor == self._root_pid or cursor in self._members:
                self._members.update(chain)
                return
            parent = self._parent_by_pid.get(cursor)
            if parent is None or parent == cursor or parent in chain:
                return
            chain.append(cursor)
            cursor = parent

    def _discover(self) -> None:
        try:
            current = {int(name) for name in os.listdir("/proc") if name.isdigit()}
        except OSError as exc:
            raise ResourceCollectionError("/proc became unlistable") from exc
        if self._root_pid not in current:
            raise ResourceCollectionError(
                "cannot inspect the profiler process tree"
            )
        for pid in self._known_pids - current:
            self._parent_by_pid.pop(pid, None)
            self._members.discard(pid)
            self._member_create_time.pop(pid, None)
        new_pids = current - self._known_pids
        for pid in new_pids:
            parent = _read_pid_parent(pid)
            if parent is not None:
                self._parent_by_pid[pid] = parent
        for pid in sorted(new_pids):
            if pid in self._parent_by_pid:
                self._classify(pid)
        self._known_pids = current

    def sample(self) -> tuple[dict[str, float | int], dict[str, int] | None]:
        self._discover()
        processes: list[psutil.Process] = []
        for pid in sorted(self._members):
            try:
                process = psutil.Process(pid)
                create_time = float(process.create_time())
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            # Sticky membership is keyed to the process identity observed at
            # classification time: a pid reused by an unrelated process
            # between two samples is evicted (and re-classified from its own
            # parent chain on the next discovery pass).
            recorded = self._member_create_time.get(pid)
            if recorded is None:
                self._member_create_time[pid] = create_time
            elif create_time != recorded:
                self._members.discard(pid)
                self._member_create_time.pop(pid, None)
                self._parent_by_pid.pop(pid, None)
                self._known_pids.discard(pid)
                continue
            processes.append(process)

        rss_bytes = 0
        live_processes = 0
        thread_count = 0
        current_cpu_by_process: dict[tuple[int, float], float] = {}
        current_io_by_process: dict[tuple[int, float], tuple[int, int, int, int]] = {}
        current_hwm_by_process: dict[tuple[int, float], int] = {}
        for process in processes:
            try:
                with process.oneshot():
                    identity = (process.pid, float(process.create_time()))
                    cpu_times = process.cpu_times()
                    cpu_s = float(cpu_times.user) + float(cpu_times.system)
                    rss = int(process.memory_info().rss)
                    threads = int(process.num_threads())
                    io_counts: tuple[int, int, int, int] | None = None
                    if self._io_supported:
                        try:
                            io = process.io_counters()
                            io_counts = (
                                int(io.read_bytes),
                                int(io.write_bytes),
                                int(io.read_chars),
                                int(io.write_chars),
                            )
                        except (
                            psutil.NoSuchProcess,
                            psutil.AccessDenied,
                            psutil.ZombieProcess,
                        ):
                            io_counts = None
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            if not math.isfinite(cpu_s) or cpu_s < 0.0 or rss < 0 or threads < 0:
                raise ResourceCollectionError(
                    "process telemetry returned invalid values"
                )
            if self._hwm_supported:
                hwm = _read_vm_hwm_bytes(identity[0])
                if hwm is not None:
                    current_hwm_by_process[identity] = max(
                        hwm, self._hwm_by_process.get(identity, 0)
                    )
                elif identity in self._hwm_by_process:
                    current_hwm_by_process[identity] = self._hwm_by_process[identity]
            previous = self._previous_cpu_by_process.get(identity)
            if previous is not None:
                self._cumulative_cpu_s += max(0.0, cpu_s - previous)
            current_cpu_by_process[identity] = cpu_s
            if io_counts is not None:
                if any(value < 0 for value in io_counts):
                    raise ResourceCollectionError(
                        "process I/O counters returned invalid values"
                    )
                previous_io = self._previous_io_by_process.get(identity)
                if previous_io is not None:
                    for position in range(4):
                        self._cumulative_io[position] += max(
                            0, io_counts[position] - previous_io[position]
                        )
                current_io_by_process[identity] = io_counts
            rss_bytes += rss
            thread_count += threads
            live_processes += 1

        if live_processes == 0:
            raise ResourceCollectionError(
                "the profiler process tree has no readable process"
            )
        if self._hwm_supported:
            for identity, hwm in self._hwm_by_process.items():
                if identity not in current_hwm_by_process:
                    self._exited_hwm_bytes += hwm
            self._hwm_by_process = current_hwm_by_process
        self._previous_cpu_by_process = current_cpu_by_process
        self._previous_io_by_process = current_io_by_process
        self.last_pids = frozenset(pid for pid, _ in current_cpu_by_process)
        cpu = {
            "cpu_time_s": self._cumulative_cpu_s,
            "rss_bytes": rss_bytes,
            "logical_cpu_count": self._cpu_count,
            "process_count": live_processes,
            "thread_count": thread_count,
        }
        if self._hwm_supported:
            cpu["vm_hwm_bytes"] = self._exited_hwm_bytes + sum(
                self._hwm_by_process.values()
            )
        io_result = (
            dict(zip(_IO_COUNTER_KEYS, self._cumulative_io))
            if self._io_supported
            else None
        )
        return cpu, io_result


def _parse_dcgm_dmon_line(line: str, *, timestamp_ns: int) -> dict[str, Any] | None:
    parts = line.strip().split()
    if not parts or parts[0].startswith("#") or parts[0] == "ID":
        return None
    if parts[0] != "GPU":
        return None
    if len(parts) != 2 + len(_DCGM_FIELD_SPECS):
        raise ResourceCollectionError(
            "dcgmi dmon emitted an unexpected GPU row column count"
        )
    try:
        gpu_id = int(parts[1])
    except ValueError as exc:
        raise ResourceCollectionError("dcgmi dmon emitted an invalid GPU id") from exc

    sample: dict[str, Any] = {
        "timestamp_ns": timestamp_ns,
        "physical_gpu_id": gpu_id,
    }
    for (_, key, _, unit), raw in zip(_DCGM_FIELD_SPECS, parts[2:]):
        if raw in {"N/A", "NA", "-"}:
            continue
        try:
            value = float(raw)
        except ValueError as exc:
            raise ResourceCollectionError(f"dcgmi dmon emitted invalid {key}") from exc
        if unit == "percent":
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ResourceCollectionError(f"dcgmi dmon emitted out-of-range {key}")
            sample[key] = value * 100.0
        else:
            if not math.isfinite(value) or value < 0.0:
                raise ResourceCollectionError(f"dcgmi dmon emitted out-of-range {key}")
            sample[key] = value
    return sample if any(key in sample for key in _DCGM_VALUE_KEYS) else None


class _DcgmDmonCollector:
    """Session-long DCGM profiling stream, sliced at episode boundaries."""

    def __init__(
        self,
        gpu_ids: Sequence[int],
        interval_s: float,
        *,
        alignment_lag_ms: float = 215.0,
    ) -> None:
        self._alignment_lag_ms = float(alignment_lag_ms)
        if not gpu_ids:
            raise ResourceCollectionError("DCGM profiling requires selected GPU ids")
        executable = shutil.which("dcgmi")
        if executable is None:
            raise ResourceCollectionError(
                "DCGM profiling was requested but dcgmi is unavailable"
            )
        self._gpu_ids = tuple(gpu_ids)
        self._interval_s = interval_s
        self._samples: deque[dict[str, Any]] = deque()
        self._last_dropped_ns: int | None = None
        self._active_start_ns: int | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._error: BaseException | None = None
        command = [
            executable,
            "dmon",
            "-i",
            ",".join(str(gpu_id) for gpu_id in self._gpu_ids),
            "-e",
            ",".join(str(field_id) for field_id, _, _, _ in _DCGM_FIELD_SPECS),
            "-d",
            str(max(1, round(interval_s * 1000.0))),
        ]
        try:
            self._process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            raise ResourceCollectionError("dcgmi dmon could not be started") from exc
        self._thread = threading.Thread(
            target=self._read_loop,
            name="embodiedperf-dcgm-dmon",
            daemon=True,
        )
        self._thread.start()

    def _read_loop(self) -> None:
        stream = self._process.stdout
        if stream is None:
            self._error = ResourceCollectionError("dcgmi dmon stdout is unavailable")
            return
        try:
            for line in stream:
                if self._stop.is_set():
                    break
                lowered = line.lower()
                if any(
                    marker in lowered
                    for marker in ("error", "unable", "failed", "not supported")
                ):
                    raise ResourceCollectionError(
                        f"dcgmi dmon reported an error: {line.strip()[:160]}"
                    )
                sample = _parse_dcgm_dmon_line(
                    line, timestamp_ns=time.perf_counter_ns()
                )
                if sample is None:
                    continue
                if int(sample["physical_gpu_id"]) not in self._gpu_ids:
                    raise ResourceCollectionError(
                        "dcgmi dmon returned an unselected physical GPU"
                    )
                with self._lock:
                    if len(self._samples) >= _MAX_DCGM_SAMPLES_PER_SESSION:
                        dropped = self._samples.popleft()
                        self._last_dropped_ns = int(dropped["timestamp_ns"])
                    self._samples.append(sample)
        except BaseException as exc:
            self._error = exc
        finally:
            if not self._stop.is_set() and self._error is None:
                self._error = ResourceCollectionError(
                    "dcgmi dmon terminated unexpectedly"
                )

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise ResourceCollectionError(
                "DCGM background sampling failed"
            ) from self._error
        if self._process.poll() is not None and not self._stop.is_set():
            raise ResourceCollectionError("dcgmi dmon is not running")

    def begin_episode(self, start_ns: int) -> None:
        self._raise_if_failed()
        with self._lock:
            if self._active_start_ns is not None:
                raise RuntimeError("a DCGM episode is already active")
            self._active_start_ns = start_ns
            while self._samples and int(self._samples[0]["timestamp_ns"]) < start_ns:
                self._samples.popleft()

    def end_episode(self, start_ns: int, end_ns: int) -> dict[str, Any]:
        self._raise_if_failed()
        with self._lock:
            if self._active_start_ns != start_ns:
                raise RuntimeError("DCGM episode boundary mismatch")
            self._active_start_ns = None
            if self._last_dropped_ns is not None and self._last_dropped_ns >= start_ns:
                raise ResourceCollectionError(
                    "episode exceeded the DCGM sample safety limit"
                )
            selected = [
                dict(sample)
                for sample in self._samples
                if start_ns <= int(sample["timestamp_ns"]) <= end_ns
            ]
        self._raise_if_failed()
        if not selected:
            raise ResourceCollectionError(
                "DCGM profiling produced no usable samples for the episode"
            )
        return {
            "backend": "dcgmi_dmon",
            "target_interval_ms": self._interval_s * 1000.0,
            "scope": "selected_physical_gpu_wide_interval",
            "timestamp_semantics": "stdout_arrival_perf_counter_trailing_interval_proxy",
            "alignment_lag_ms": self._alignment_lag_ms,
            "fields": {
                key: {
                    "dcgm_field_id": field_id,
                    "source": source,
                    "unit": unit,
                }
                for field_id, key, source, unit in _DCGM_FIELD_SPECS
            },
            "samples": selected,
        }

    def abort_episode(self) -> None:
        with self._lock:
            self._active_start_ns = None

    def close(self) -> None:
        self._stop.set()
        if self._process.poll() is None:
            try:
                self._process.terminate()
                self._process.wait(timeout=max(1.0, self._interval_s * 4.0))
            except Exception:
                try:
                    self._process.kill()
                    self._process.wait(timeout=1.0)
                except Exception:
                    pass
        self._thread.join(timeout=max(1.0, self._interval_s * 4.0))


class _NvmlCollector:
    def __init__(
        self,
        gpu_ids: Sequence[int],
        *,
        process_accounting: bool = False,
        energy_counter: bool = False,
    ) -> None:
        self._module: Any | None = None
        self._handles: tuple[tuple[int, Any], ...] = ()
        self._process_accounting = bool(process_accounting)
        self._energy_counter = bool(energy_counter)
        self._graphics_supported: dict[int, bool] = {}
        self._last_util_ts_us: dict[int, int] = {}
        self._clocks_supported = False
        self._throttle_getter: Any | None = None
        self._violation_policies: tuple[tuple[str, int], ...] = ()
        if not gpu_ids:
            if self._energy_counter:
                raise ResourceCollectionError(
                    "gpu_energy_counter requires at least one selected GPU id"
                )
            return
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._module = pynvml
            count = int(pynvml.nvmlDeviceGetCount())
            invalid = [gpu_id for gpu_id in gpu_ids if gpu_id >= count]
            if invalid:
                raise ResourceCollectionError(
                    f"physical NVML gpu id(s) out of range: {invalid}; detected {count} device(s)"
                )
            self._handles = tuple(
                (gpu_id, pynvml.nvmlDeviceGetHandleByIndex(gpu_id))
                for gpu_id in gpu_ids
            )
            if self._process_accounting:
                self._probe_process_accounting()
            self._probe_clocks()
            if self._energy_counter:
                self._probe_energy_counter()
        except ResourceCollectionError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise ResourceCollectionError(
                "GPU profiling was requested but NVML could not be initialized"
            ) from exc

    def _probe_clocks(self) -> None:
        """Clock/temperature/throttle support is decided once and then fixed."""

        module = self._module
        getter = getattr(
            module, "nvmlDeviceGetCurrentClocksThrottleReasons", None
        ) or getattr(module, "nvmlDeviceGetCurrentClocksEventReasons", None)
        if getter is None:
            return
        try:
            for _, handle in self._handles:
                module.nvmlDeviceGetClockInfo(handle, 1)  # NVML_CLOCK_SM
                module.nvmlDeviceGetClockInfo(handle, 2)  # NVML_CLOCK_MEM
                module.nvmlDeviceGetTemperature(handle, 0)  # NVML_TEMPERATURE_GPU
                getter(handle)
        except Exception:
            return
        self._clocks_supported = True
        self._throttle_getter = getter
        supported: list[tuple[str, int]] = []
        for name, policy in _GPU_VIOLATION_POLICIES:
            try:
                for _, handle in self._handles:
                    module.nvmlDeviceGetViolationStatus(handle, policy)
            except Exception:
                continue
            supported.append((name, policy))
        self._violation_policies = tuple(supported)

    def _probe_energy_counter(self) -> None:
        for gpu_id, handle in self._handles:
            try:
                value = int(self._module.nvmlDeviceGetTotalEnergyConsumption(handle))
            except Exception as exc:
                raise ResourceCollectionError(
                    "gpu_energy_counter was requested but NVML total energy "
                    f"consumption is unavailable on gpu {gpu_id} (needs Volta or "
                    "newer)"
                ) from exc
            if value < 0:
                raise ResourceCollectionError(
                    f"NVML energy counter on gpu {gpu_id} is negative"
                )

    def _device_clocks(self, handle: Any) -> dict[str, Any] | None:
        if not self._clocks_supported:
            return None
        module = self._module
        clocks: dict[str, Any] = {
            "sm_mhz": float(module.nvmlDeviceGetClockInfo(handle, 1)),
            "mem_mhz": float(module.nvmlDeviceGetClockInfo(handle, 2)),
            "temperature_c": float(module.nvmlDeviceGetTemperature(handle, 0)),
            "throttle_reasons_bitmask": int(self._throttle_getter(handle)),
        }
        violation: dict[str, int] = {}
        for name, policy in self._violation_policies:
            status = module.nvmlDeviceGetViolationStatus(handle, policy)
            violation[f"{name}_ns"] = int(status.violationTime)
        clocks["violation"] = violation
        for key in ("sm_mhz", "mem_mhz"):
            if not math.isfinite(clocks[key]) or clocks[key] < 0.0:
                raise ResourceCollectionError(f"NVML returned invalid {key}")
        if not math.isfinite(clocks["temperature_c"]):
            raise ResourceCollectionError("NVML returned invalid temperature_c")
        if clocks["throttle_reasons_bitmask"] < 0:
            raise ResourceCollectionError("NVML returned an invalid throttle bitmask")
        if any(value < 0 for value in violation.values()):
            raise ResourceCollectionError("NVML returned a negative violation time")
        return clocks

    def _is_nvml_not_found(self, exc: BaseException) -> bool:
        module = self._module
        if module is None:
            return False
        error_cls = getattr(module, "NVMLError", None)
        not_found = getattr(module, "NVML_ERROR_NOT_FOUND", None)
        return (
            error_cls is not None
            and not_found is not None
            and isinstance(exc, error_cls)
            and getattr(exc, "value", None) == not_found
        )

    def _probe_process_accounting(self) -> None:
        for gpu_id, handle in self._handles:
            try:
                self._module.nvmlDeviceGetComputeRunningProcesses(handle)
            except Exception as exc:
                raise ResourceCollectionError(
                    "GPU process accounting was requested but NVML cannot "
                    "list compute processes"
                ) from exc
            try:
                self._module.nvmlDeviceGetGraphicsRunningProcesses(handle)
                self._graphics_supported[gpu_id] = True
            except Exception:
                self._graphics_supported[gpu_id] = False
            try:
                self._module.nvmlDeviceGetProcessUtilization(handle, 0)
            except Exception as exc:
                if not self._is_nvml_not_found(exc):
                    raise ResourceCollectionError(
                        "GPU process accounting was requested but NVML "
                        "per-process utilization is unavailable"
                    ) from exc
            self._last_util_ts_us[gpu_id] = 0

    def _device_processes(
        self, gpu_id: int, handle: Any, profiler_pids: frozenset[int]
    ) -> list[dict[str, Any]]:
        queries = [("compute", self._module.nvmlDeviceGetComputeRunningProcesses)]
        if self._graphics_supported.get(gpu_id, False):
            queries.append(
                ("graphics", self._module.nvmlDeviceGetGraphicsRunningProcesses)
            )
        processes: list[dict[str, Any]] = []
        for kind, query in queries:
            for entry in query(handle):
                pid = int(entry.pid)
                if pid <= 0:
                    raise ResourceCollectionError("NVML returned an invalid process id")
                used = getattr(entry, "usedGpuMemory", None)
                used_mib = None
                if used is not None and 0 <= int(used) < (1 << 62):
                    used_mib = int(used) / _MIB
                processes.append(
                    {
                        "pid": pid,
                        "kind": kind,
                        "used_memory_mib": used_mib,
                        "in_profiler_tree": pid in profiler_pids,
                    }
                )
        return processes

    def _device_utilization_window(
        self, gpu_id: int, handle: Any, profiler_pids: frozenset[int]
    ) -> dict[str, Any] | None:
        try:
            entries = self._module.nvmlDeviceGetProcessUtilization(
                handle, self._last_util_ts_us[gpu_id]
            )
        except Exception as exc:
            if self._is_nvml_not_found(exc):
                return None
            raise
        per_pid: dict[int, list[tuple[float, float]]] = {}
        dropped = 0
        max_ts = self._last_util_ts_us[gpu_id]
        for entry in entries:
            max_ts = max(max_ts, int(getattr(entry, "timeStamp", 0)))
            pid = int(entry.pid)
            sm_pct = float(entry.smUtil)
            mem_pct = float(entry.memUtil)
            if pid <= 0 or not 0.0 <= sm_pct <= 100.0 or not 0.0 <= mem_pct <= 100.0:
                dropped += 1
                continue
            per_pid.setdefault(pid, []).append((sm_pct, mem_pct))
        self._last_util_ts_us[gpu_id] = max_ts
        return {
            "invalid_samples_dropped": dropped,
            "processes": [
                {
                    "pid": pid,
                    "sm_pct": sum(sm for sm, _ in values) / len(values),
                    "mem_pct": sum(mem for _, mem in values) / len(values),
                    "sample_count": len(values),
                    "in_profiler_tree": pid in profiler_pids,
                }
                for pid, values in sorted(per_pid.items())
            ],
        }

    def sample_processes(self, profiler_pids: frozenset[int]) -> dict[str, Any] | None:
        """Per-PID NVML accounting: which tenants hold memory and SM time.

        Utilization windows are driver-sampled at the driver's own coarse
        cadence; a window can be absent for a sample when the driver has no
        new data. Classification is "profiler process tree at sampling time
        vs any other pid" - it never claims renderer/policy semantics.
        """

        if not self._process_accounting or not self._handles or self._module is None:
            return None
        devices: list[dict[str, Any]] = []
        try:
            for gpu_id, handle in self._handles:
                devices.append(
                    {
                        "physical_gpu_id": gpu_id,
                        "graphics_query_supported": self._graphics_supported.get(
                            gpu_id, False
                        ),
                        "processes": self._device_processes(
                            gpu_id, handle, profiler_pids
                        ),
                        "utilization_window": self._device_utilization_window(
                            gpu_id, handle, profiler_pids
                        ),
                    }
                )
        except ResourceCollectionError:
            raise
        except Exception as exc:
            raise ResourceCollectionError(
                "NVML process accounting sampling failed"
            ) from exc
        return {"devices": devices}

    def sample(self) -> dict[str, Any] | None:
        if not self._handles or self._module is None:
            return None
        devices: list[dict[str, Any]] = []
        try:
            for gpu_id, handle in self._handles:
                utilization = self._module.nvmlDeviceGetUtilizationRates(handle)
                memory = self._module.nvmlDeviceGetMemoryInfo(handle)
                device: dict[str, Any] = {
                    "physical_gpu_id": gpu_id,
                    "power_w": float(self._module.nvmlDeviceGetPowerUsage(handle))
                    / 1000.0,
                    "memory_used_mib": float(memory.used) / _MIB,
                    "utilization_pct": float(utilization.gpu),
                    "clocks": self._device_clocks(handle),
                }
                if self._energy_counter:
                    energy_mj = int(
                        self._module.nvmlDeviceGetTotalEnergyConsumption(handle)
                    )
                    if energy_mj < 0:
                        raise ResourceCollectionError(
                            "NVML energy counter went negative"
                        )
                    device["energy_counter_mj"] = energy_mj
                devices.append(device)
        except ResourceCollectionError:
            raise
        except Exception as exc:
            raise ResourceCollectionError("NVML sampling failed") from exc

        for device in devices:
            for key in ("power_w", "memory_used_mib", "utilization_pct"):
                value = float(device[key])
                if not math.isfinite(value) or value < 0.0:
                    raise ResourceCollectionError(f"NVML returned invalid {key}")
        return {
            "power_w": sum(float(device["power_w"]) for device in devices),
            "memory_used_mib": sum(
                float(device["memory_used_mib"]) for device in devices
            ),
            "utilization_pct": sum(
                float(device["utilization_pct"]) for device in devices
            )
            / len(devices),
            "devices": devices,
        }

    def close(self) -> None:
        module, self._module = self._module, None
        self._handles = ()
        if module is not None:
            try:
                module.nvmlShutdown()
            except Exception:
                pass


class _GpuAllocatorCollector:
    """CUDA caching-allocator statistics from a duck-typed user source.

    The source only needs ``device_count() -> int`` and
    ``memory_stats(device) -> Mapping`` — ``torch.cuda`` satisfies both;
    the package never imports torch. Statistics cover the calling
    process's allocator on torch-visible device indices, which are not
    mapped to physical NVML ids (CUDA_VISIBLE_DEVICES may reorder them).
    Before the workload initializes CUDA the stats mapping is empty and
    every value reports None rather than a fabricated zero.
    """

    def __init__(self, source: Any) -> None:
        memory_stats = getattr(source, "memory_stats", None)
        device_count = getattr(source, "device_count", None)
        if not callable(memory_stats) or not callable(device_count):
            raise ResourceCollectionError(
                "gpu allocator source must provide callable memory_stats(device) "
                "and device_count() methods (torch.cuda satisfies both)"
            )
        self._source = source
        try:
            count = int(device_count())
        except Exception as exc:
            raise ResourceCollectionError(
                "gpu allocator source device_count() failed"
            ) from exc
        if count < 1:
            raise ResourceCollectionError(
                "gpu allocator source reports no visible CUDA device"
            )
        self._device_count = count
        self.sample()

    def sample(self) -> dict[str, Any]:
        devices: list[dict[str, Any]] = []
        for index in range(self._device_count):
            try:
                stats = dict(self._source.memory_stats(index))
            except ResourceCollectionError:
                raise
            except Exception as exc:
                raise ResourceCollectionError(
                    "gpu allocator source sampling failed"
                ) from exc
            entry: dict[str, Any] = {"torch_device_index": index}
            for key, stat_key in _ALLOCATOR_STAT_KEYS:
                value = stats.get(stat_key)
                if value is None:
                    entry[key] = None
                    continue
                value = int(value)
                if value < 0:
                    raise ResourceCollectionError(
                        f"gpu allocator source reported negative {stat_key}"
                    )
                entry[key] = value
            devices.append(entry)
        return {"devices": devices}


class _RobotCollector:
    """Named-joint actuator power from a duck-typed user-supplied source.

    The source only needs ``sample() -> Mapping[joint_name, power_w]``; the
    package never imports a robot SDK. Power is signed: mechanical shaft
    power (tau x omega) goes negative while decelerating or lowering under
    gravity, so the derived energy is an honest signed net integral of the
    reported signal, never a claimed "consumption".
    """

    def __init__(self, source: Any, joints: Sequence[str]) -> None:
        if not joints:
            raise ResourceCollectionError(
                "robot power collection requires explicit joint names"
            )
        sample_method = getattr(source, "sample", None)
        if not callable(sample_method):
            raise ResourceCollectionError(
                "robot power source must provide a callable sample() method"
            )
        self._source = source
        self._joints = tuple(joints)
        self.sample()

    def sample(self) -> dict[str, Any]:
        try:
            raw = dict(self._source.sample())
        except ResourceCollectionError:
            raise
        except Exception as exc:
            raise ResourceCollectionError("robot power source sampling failed") from exc
        if set(raw) != set(self._joints):
            raise ResourceCollectionError(
                "robot power source joints do not match the declared joint names"
            )
        joints: dict[str, dict[str, float]] = {}
        for name in self._joints:
            power_w = float(raw[name])
            if not math.isfinite(power_w):
                raise ResourceCollectionError(
                    f"robot joint {name!r} reported a non-finite power"
                )
            joints[name] = {"power_w": power_w}
        return {
            "joints": joints,
            "total_power_w": sum(joint["power_w"] for joint in joints.values()),
        }

    def close(self) -> None:
        close_method = getattr(self._source, "close", None)
        if callable(close_method):
            close_method()


class ResourceMonitor:
    """Synchronous machine/tree-observable resource bundle.

    The bundle deliberately contains only sources readable from outside the
    workload process (``/proc``, NVML, powercap, DCGM, Tegra hwmon rails) so
    the sampler child process can own it. In-process sources (perf fds,
    uncore IMC, the CUDA allocator, robot SDKs) are handled by the profiler
    in the evaluator process instead.

    Board power rails and NVML are independent capabilities, not exclusive
    platforms: a Tegra device whose driver stack exposes the NVML sampling
    fields can run both in the same bundle. As of JetPack 7 no Tegra does
    (Thor NVML lacks power/memory; Orin NVML lacks nearly everything), so
    Tegra profiles leave ``gpu_ids`` empty and NVML fails closed if selected
    anyway.
    """

    def __init__(
        self,
        gpu_ids: Sequence[int],
        *,
        root_pid: int | None = None,
        exclude_pids: Sequence[int] = (),
        cpu_rapl: bool = False,
        dcgm_profile: bool = False,
        dcgm_interval_s: float = 0.1,
        dcgm_alignment_lag_ms: float = 215.0,
        gpu_process_accounting: bool = False,
        gpu_energy_counter: bool = False,
        rapl_root: str | Path = _DEFAULT_POWERCAP_ROOT,
        rails: Sequence[str] = (),
        hwmon_root: str | Path | None = None,
        gr3d_load_path: str | Path | None = None,
    ) -> None:
        self._rapl = None
        self._dcgm = None
        self._rails = None
        self._gr3d = None
        self._process = _ProcessTreeCollector(root_pid, exclude_pids=exclude_pids)
        self._nvml = _NvmlCollector(
            gpu_ids,
            process_accounting=gpu_process_accounting,
            energy_counter=gpu_energy_counter,
        )
        try:
            self._rapl = _RaplCollector(rapl_root) if cpu_rapl else None
            self._dcgm = (
                _DcgmDmonCollector(
                    gpu_ids,
                    dcgm_interval_s,
                    alignment_lag_ms=dcgm_alignment_lag_ms,
                )
                if dcgm_profile
                else None
            )
            if rails:
                from ._resources_jetson import build_gr3d_collector, build_rail_collector

                self._rails = build_rail_collector(rails, hwmon_root)
                self._gr3d = build_gr3d_collector(gr3d_load_path)
        except BaseException:
            self._nvml.close()
            raise
        self._lock = threading.Lock()

    def sample(
        self,
        timestamp_ns: int | None = None,
        *,
        timings_ms: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        def _timed(name: str, call: Any) -> Any:
            if timings_ms is None:
                return call()
            begin = time.perf_counter_ns()
            try:
                return call()
            finally:
                timings_ms[name] = (time.perf_counter_ns() - begin) / 1_000_000.0

        with self._lock:
            cpu, io = _timed("process_tree", self._process.sample)
            gpu = _timed("nvml", self._nvml.sample)
            gpu_processes = _timed(
                "nvml_processes",
                lambda: self._nvml.sample_processes(self._process.last_pids),
            )
            rapl = (
                _timed("rapl", self._rapl.sample) if self._rapl is not None else None
            )
            rails = (
                _timed("rails", self._rails.sample) if self._rails is not None else None
            )
            gr3d = (
                _timed("gr3d", self._gr3d.sample) if self._gr3d is not None else None
            )
        result: dict[str, Any] = {
            "timestamp_ns": time.perf_counter_ns()
            if timestamp_ns is None
            else timestamp_ns,
            "cpu": cpu,
            "gpu": gpu,
        }
        if rails is not None:
            result["jetson"] = {
                "rails": rails,
                "total_power_w": sum(float(rail["power_w"]) for rail in rails.values()),
                "ram_used_mib": float(psutil.virtual_memory().used) / _MIB,
                "gr3d_load_pct": gr3d,
            }
        if io is not None:
            result["io"] = io
        if rapl is not None:
            result["rapl"] = rapl
        if gpu_processes is not None:
            result["gpu_processes"] = gpu_processes
        return result

    def close(self) -> None:
        if self._dcgm is not None:
            self._dcgm.close()
        self._nvml.close()

    def begin_episode(self, start_ns: int) -> None:
        if self._dcgm is not None:
            self._dcgm.begin_episode(start_ns)

    def end_episode(self, start_ns: int, end_ns: int) -> dict[str, Any] | None:
        if self._dcgm is None:
            return None
        return self._dcgm.end_episode(start_ns, end_ns)

    def abort_episode(self) -> None:
        if self._dcgm is not None:
            self._dcgm.abort_episode()


def measure_idle_baseline(
    monitor: Any, *, duration_s: float, interval_s: float
) -> dict[str, Any]:
    """Sample the current quiescent floor and return time-weighted mean powers.

    The caller is responsible for invoking this while the workload is not
    stepping; the result describes whatever the system was doing during the
    window, including an idling loaded model.
    """

    if not (math.isfinite(duration_s) and duration_s > 0.0):
        raise ValueError("idle baseline duration must be positive and finite")
    samples = [monitor.sample()]
    deadline = time.perf_counter_ns() + round(duration_s * 1_000_000_000.0)
    while time.perf_counter_ns() < deadline:
        time.sleep(min(interval_s, 0.25))
        samples.append(monitor.sample())
    elapsed_s = (
        int(samples[-1]["timestamp_ns"]) - int(samples[0]["timestamp_ns"])
    ) / 1_000_000_000.0
    if elapsed_s <= 0.0 or len(samples) < 2:
        raise ResourceCollectionError("idle baseline window has no time coverage")

    baseline: dict[str, Any] = {
        "duration_s": elapsed_s,
        "sample_count": len(samples),
    }
    if samples[0].get("gpu") is not None:
        energy = 0.0
        for left, right in zip(samples, samples[1:]):
            delta_s = (
                int(right["timestamp_ns"]) - int(left["timestamp_ns"])
            ) / 1_000_000_000.0
            energy += (
                (float(left["gpu"]["power_w"]) + float(right["gpu"]["power_w"]))
                * 0.5
                * delta_s
            )
        baseline["selected_gpu_power_w"] = energy / elapsed_s
    if samples[0].get("rapl") is not None:
        first, last = samples[0]["rapl"], samples[-1]["rapl"]
        baseline["rapl_package_power_w"] = (
            float(last["package_j"]) - float(first["package_j"])
        ) / elapsed_s
        if first.get("dram_j") is not None:
            baseline["rapl_dram_power_w"] = (
                float(last["dram_j"]) - float(first["dram_j"])
            ) / elapsed_s
    if samples[0].get("jetson") is not None:
        energy = 0.0
        for left, right in zip(samples, samples[1:]):
            delta_s = (
                int(right["timestamp_ns"]) - int(left["timestamp_ns"])
            ) / 1_000_000_000.0
            energy += (
                (
                    float(left["jetson"]["total_power_w"])
                    + float(right["jetson"]["total_power_w"])
                )
                * 0.5
                * delta_s
            )
        baseline["jetson_total_rails_power_w"] = energy / elapsed_s
    return baseline


def _summarize_cpu_perf(
    first: dict[str, Any], last: dict[str, Any]
) -> dict[str, Any]:
    if set(first) != set(last):
        raise ResourceCollectionError("perf event set changed mid-episode")
    events: dict[str, Any] = {}
    for name in sorted(first):
        count = int(last[name]["count"]) - int(first[name]["count"])
        enabled_ns = int(last[name]["time_enabled_ns"]) - int(
            first[name]["time_enabled_ns"]
        )
        running_ns = int(last[name]["time_running_ns"]) - int(
            first[name]["time_running_ns"]
        )
        if count < 0 or enabled_ns < 0 or running_ns < 0:
            raise ResourceCollectionError(
                f"perf event {name!r} counters decreased mid-episode"
            )
        events[name] = {
            "count": count,
            "time_enabled_ns": enabled_ns,
            "time_running_ns": running_ns,
            "scaled_count": (
                count * (enabled_ns / running_ns) if running_ns > 0 else None
            ),
            "running_fraction": (
                running_ns / enabled_ns if enabled_ns > 0 else None
            ),
        }

    def _ratio(numerator: str, denominator: str) -> float | None:
        if numerator not in events or denominator not in events:
            return None
        top = events[numerator]["scaled_count"]
        bottom = events[denominator]["scaled_count"]
        if top is None or bottom is None or bottom <= 0.0:
            return None
        return top / bottom

    return {
        "scope": "profiler_process_tree_user_space_inherit_since_init",
        "events": events,
        "derived": {
            "ipc": _ratio("instructions", "cycles"),
            "branch_miss_rate": _ratio("branch_misses", "branches"),
            "cache_miss_rate": _ratio("cache_misses", "cache_references"),
            "l1d_read_miss_rate": _ratio("l1d_read_miss", "l1d_read_access"),
            "llc_read_miss_rate": _ratio("llc_read_miss", "llc_read_access"),
        },
    }


def _summarize_gpu_clocks(samples: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    presence = {
        device.get("clocks") is not None
        for sample in samples
        for device in sample["gpu"]["devices"]
    }
    if presence == {False}:
        return None
    if presence != {True}:
        raise ResourceCollectionError(
            "GPU clock telemetry presence changed mid-episode"
        )
    sm_values: list[float] = []
    mem_values: list[float] = []
    temperatures: list[float] = []
    throttled = 0
    observed_bits = 0
    device_samples = 0
    for sample in samples:
        for device in sample["gpu"]["devices"]:
            clocks = device["clocks"]
            sm_values.append(float(clocks["sm_mhz"]))
            mem_values.append(float(clocks["mem_mhz"]))
            temperatures.append(float(clocks["temperature_c"]))
            bitmask = int(clocks["throttle_reasons_bitmask"])
            observed_bits |= bitmask
            if bitmask & _GPU_ACTIVE_THROTTLE_MASK:
                throttled += 1
            device_samples += 1
    violation_keys = set(samples[0]["gpu"]["devices"][0]["clocks"]["violation"])
    violation: dict[str, int] = {}
    for key in sorted(violation_keys):
        total = 0
        for first_device, last_device in zip(
            samples[0]["gpu"]["devices"], samples[-1]["gpu"]["devices"]
        ):
            delta = int(last_device["clocks"]["violation"][key]) - int(
                first_device["clocks"]["violation"][key]
            )
            if delta < 0:
                raise ResourceCollectionError(
                    f"GPU violation counter {key} decreased mid-episode"
                )
            total += delta
        violation[key] = total
    return {
        "mean_sm_mhz": sum(sm_values) / len(sm_values),
        "min_sm_mhz": min(sm_values),
        "mean_mem_mhz": sum(mem_values) / len(mem_values),
        "max_temperature_c": max(temperatures),
        "throttled_device_sample_fraction": throttled / device_samples,
        "throttle_reasons_observed": [
            name for name, bit in _GPU_THROTTLE_REASONS if observed_bits & bit
        ],
        "violation": violation,
    }


def _summarize_gpu_energy_counter(
    samples: Sequence[dict[str, Any]],
) -> float | None:
    presence = {
        "energy_counter_mj" in device
        for sample in samples
        for device in sample["gpu"]["devices"]
    }
    if presence == {False}:
        return None
    if presence != {True}:
        raise ResourceCollectionError(
            "GPU energy counter presence changed mid-episode"
        )
    total_mj = 0
    for first_device, last_device in zip(
        samples[0]["gpu"]["devices"], samples[-1]["gpu"]["devices"]
    ):
        delta = int(last_device["energy_counter_mj"]) - int(
            first_device["energy_counter_mj"]
        )
        if delta < 0:
            raise ResourceCollectionError(
                "GPU energy counter decreased mid-episode"
            )
        total_mj += delta
    return total_mj / 1000.0


def _summarize_gpu_allocator(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    device_count = len(samples[0]["gpu_allocator"]["devices"])
    peaks: dict[str, float | None] = {}
    for key, _ in _ALLOCATOR_STAT_KEYS:
        peak: int | None = None
        for sample in samples:
            allocator = sample.get("gpu_allocator")
            if allocator is None:
                raise ResourceCollectionError(
                    "GPU allocator telemetry disappeared mid-episode"
                )
            if len(allocator["devices"]) != device_count:
                raise ResourceCollectionError(
                    "GPU allocator device count changed mid-episode"
                )
            observed = [
                int(device[key])
                for device in allocator["devices"]
                if device[key] is not None
            ]
            if observed:
                total = sum(observed)
                peak = total if peak is None else max(peak, total)
        peaks[f"peak_{key[: -len('_bytes')]}_mib"] = (
            peak / _MIB if peak is not None else None
        )
    return {
        "scope": "profiler_process_torch_caching_allocator_visible_devices",
        "device_count": device_count,
        **peaks,
    }


def _series_percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _summarize_robot(series: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Signed net trapezoidal joint energy over one robot power series."""

    if len(series) < 2:
        raise ResourceCollectionError(
            "robot power needs at least two samples per episode"
        )
    joint_energy: dict[str, float] = {
        str(name): 0.0 for name in series[0]["robot"]["joints"]
    }
    total_energy_j = 0.0
    elapsed_s = 0.0
    peak_total_power_w = float(series[0]["robot"]["total_power_w"])
    for left, right in zip(series, series[1:]):
        if left.get("robot") is None or right.get("robot") is None:
            raise ResourceCollectionError("robot telemetry disappeared mid-episode")
        delta_s = (
            int(right["timestamp_ns"]) - int(left["timestamp_ns"])
        ) / 1_000_000_000.0
        if delta_s <= 0.0:
            continue
        elapsed_s += delta_s
        for name in joint_energy:
            joint_energy[name] += (
                (
                    float(left["robot"]["joints"][name]["power_w"])
                    + float(right["robot"]["joints"][name]["power_w"])
                )
                * 0.5
                * delta_s
            )
        total_energy_j += (
            (
                float(left["robot"]["total_power_w"])
                + float(right["robot"]["total_power_w"])
            )
            * 0.5
            * delta_s
        )
    if elapsed_s <= 0.0:
        raise ResourceCollectionError("robot samples have no positive time coverage")
    for sample in series:
        peak_total_power_w = max(
            peak_total_power_w, float(sample["robot"]["total_power_w"])
        )
    return {
        "joints": {
            name: {"net_energy_j": energy} for name, energy in joint_energy.items()
        },
        "total_net_energy_j": total_energy_j,
        "average_total_power_w": total_energy_j / elapsed_s,
        "peak_total_power_w": peak_total_power_w,
    }


def _summarize_sampler(
    samples: Sequence[dict[str, Any]],
    *,
    engine_stats: Mapping[str, Any],
    episode_span_ns: tuple[int, int],
    inproc_stats: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Achieved-cadence facts recomputable from the sample timestamps."""

    start_ns, end_ns = episode_span_ns
    timestamps = [int(sample["timestamp_ns"]) for sample in samples]
    intervals_ms = [
        (right - left) / 1_000_000.0
        for left, right in zip(timestamps, timestamps[1:])
    ]
    coverage_s = (timestamps[-1] - timestamps[0]) / 1_000_000_000.0
    block: dict[str, Any] = {
        "target_interval_ms": float(engine_stats["target_interval_ms"]),
        "scheduler": "absolute_deadline_bounded_skip_v1",
        "periodic_sample_count": int(engine_stats["periodic_sample_count"]),
        "skipped_deadlines": int(engine_stats["skipped_deadlines"]),
        "achieved_hz": (
            len(intervals_ms) / coverage_s if coverage_s > 0.0 else None
        ),
        "interval_p50_ms": _series_percentile(intervals_ms, 0.5),
        "interval_p95_ms": _series_percentile(intervals_ms, 0.95),
        "interval_max_ms": max(intervals_ms),
        "head_skew_ms": (timestamps[0] - start_ns) / 1_000_000.0,
        "tail_skew_ms": (timestamps[-1] - end_ns) / 1_000_000.0,
        "probe_ms": engine_stats.get("probe_ms"),
    }
    if inproc_stats is not None:
        block["inproc"] = dict(inproc_stats)
    return block


def summarize_resources(
    samples: Sequence[dict[str, Any]],
    *,
    boundary: Mapping[str, Any] | None = None,
    allocator_samples: Sequence[dict[str, Any]] | None = None,
    robot_samples: Sequence[dict[str, Any]] | None = None,
    engine_stats: Mapping[str, Any] | None = None,
    episode_span_ns: tuple[int, int] | None = None,
    inproc_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if len(samples) < 2:
        raise ResourceCollectionError("an episode needs at least two resource samples")

    elapsed_s = 0.0
    cpu_core_seconds = 0.0
    logical_cpu_count = int(samples[-1]["cpu"]["logical_cpu_count"])
    peak_rss_bytes = max(int(sample["cpu"]["rss_bytes"]) for sample in samples)
    gpu_enabled = samples[0]["gpu"] is not None
    gpu_energy_j = 0.0
    gpu_utilization_pct_seconds = 0.0
    gpu_peak_memory_mib = 0.0

    for left, right in zip(samples, samples[1:]):
        delta_s = (
            int(right["timestamp_ns"]) - int(left["timestamp_ns"])
        ) / 1_000_000_000.0
        if delta_s <= 0.0:
            continue
        elapsed_s += delta_s
        cpu_delta = float(right["cpu"]["cpu_time_s"]) - float(left["cpu"]["cpu_time_s"])
        cpu_core_seconds += max(0.0, cpu_delta)
        if gpu_enabled:
            if left["gpu"] is None or right["gpu"] is None:
                raise ResourceCollectionError(
                    "GPU telemetry disappeared during an episode"
                )
            gpu_energy_j += (
                (float(left["gpu"]["power_w"]) + float(right["gpu"]["power_w"]))
                * 0.5
                * delta_s
            )
            gpu_utilization_pct_seconds += (
                (
                    float(left["gpu"]["utilization_pct"])
                    + float(right["gpu"]["utilization_pct"])
                )
                * 0.5
                * delta_s
            )
        for sample in (left, right):
            if sample["gpu"] is not None:
                gpu_peak_memory_mib = max(
                    gpu_peak_memory_mib, float(sample["gpu"]["memory_used_mib"])
                )

    if elapsed_s <= 0.0:
        raise ResourceCollectionError("resource samples have no positive time coverage")
    cpu_one_core_pct = cpu_core_seconds / elapsed_s * 100.0
    thread_present = "thread_count" in samples[0]["cpu"]
    hwm_present = "vm_hwm_bytes" in samples[0]["cpu"]
    summary: dict[str, Any] = {
        "sample_count": len(samples),
        "coverage_s": elapsed_s,
        "process_tree_cpu_one_core_pct": cpu_one_core_pct,
        "process_tree_cpu_machine_pct": cpu_one_core_pct / logical_cpu_count,
        "process_tree_peak_rss_mib": peak_rss_bytes / _MIB,
        "process_tree_peak_thread_count": (
            max(int(sample["cpu"]["thread_count"]) for sample in samples)
            if thread_present
            else None
        ),
        "process_tree_vm_hwm_mib": (
            max(int(sample["cpu"]["vm_hwm_bytes"]) for sample in samples) / _MIB
            if hwm_present
            else None
        ),
        "logical_cpu_count": logical_cpu_count,
    }
    if gpu_enabled:
        summary["selected_gpu"] = {
            "energy_j": gpu_energy_j,
            "average_power_w": gpu_energy_j / elapsed_s,
            "mean_utilization_pct": gpu_utilization_pct_seconds / elapsed_s,
            "peak_memory_mib": gpu_peak_memory_mib,
            "clocks": _summarize_gpu_clocks(samples),
            "energy_counter_j": _summarize_gpu_energy_counter(samples),
        }
    else:
        summary["selected_gpu"] = None

    boundary_perf = boundary.get("cpu_perf") if boundary else None
    if boundary_perf is not None:
        summary["cpu_perf"] = _summarize_cpu_perf(
            boundary_perf["begin"], boundary_perf["end"]
        )
    elif samples[0].get("cpu_perf") is not None:
        if samples[-1].get("cpu_perf") is None:
            raise ResourceCollectionError(
                "perf event telemetry disappeared mid-episode"
            )
        summary["cpu_perf"] = _summarize_cpu_perf(
            samples[0]["cpu_perf"], samples[-1]["cpu_perf"]
        )
    else:
        summary["cpu_perf"] = None

    boundary_bandwidth = boundary.get("memory_bandwidth") if boundary else None
    if boundary_bandwidth is not None:
        first_mb = boundary_bandwidth["begin"]
        last_mb = boundary_bandwidth["end"]
    elif samples[0].get("memory_bandwidth") is not None:
        if samples[-1].get("memory_bandwidth") is None:
            raise ResourceCollectionError(
                "memory bandwidth telemetry disappeared mid-episode"
            )
        first_mb = samples[0]["memory_bandwidth"]
        last_mb = samples[-1]["memory_bandwidth"]
    else:
        first_mb = last_mb = None
    if first_mb is not None and last_mb is not None:
        read_bytes = int(last_mb["read_bytes"]) - int(first_mb["read_bytes"])
        write_bytes = int(last_mb["write_bytes"]) - int(first_mb["write_bytes"])
        if read_bytes < 0 or write_bytes < 0:
            raise ResourceCollectionError(
                "memory bandwidth counters decreased mid-episode"
            )
        bandwidth_elapsed_s = (
            (episode_span_ns[1] - episode_span_ns[0]) / 1_000_000_000.0
            if boundary_bandwidth is not None and episode_span_ns is not None
            else elapsed_s
        )
        summary["memory_bandwidth"] = {
            "scope": "socket_wide_imc_uncore",
            "read_bytes": read_bytes,
            "write_bytes": write_bytes,
            "read_mib_per_s": read_bytes / _MIB / bandwidth_elapsed_s,
            "write_mib_per_s": write_bytes / _MIB / bandwidth_elapsed_s,
        }
    else:
        summary["memory_bandwidth"] = None

    if allocator_samples is not None:
        summary["gpu_allocator"] = _summarize_gpu_allocator(allocator_samples)
    elif samples[0].get("gpu_allocator") is not None:
        summary["gpu_allocator"] = _summarize_gpu_allocator(samples)
    else:
        summary["gpu_allocator"] = None

    rapl_enabled = samples[0].get("rapl") is not None
    if rapl_enabled:
        if samples[-1].get("rapl") is None:
            raise ResourceCollectionError("RAPL telemetry disappeared mid-episode")
        first, last = samples[0]["rapl"], samples[-1]["rapl"]
        package_j = float(last["package_j"]) - float(first["package_j"])
        if package_j < 0.0:
            raise ResourceCollectionError("RAPL package energy decreased mid-episode")
        summary["rapl"] = {
            "package_energy_j": package_j,
            "package_average_power_w": package_j / elapsed_s,
            "dram_energy_j": (
                float(last["dram_j"]) - float(first["dram_j"])
                if first.get("dram_j") is not None
                else None
            ),
        }
    else:
        summary["rapl"] = None

    jetson_enabled = samples[0].get("jetson") is not None
    if jetson_enabled:
        rail_energy: dict[str, float] = {
            str(name): 0.0 for name in samples[0]["jetson"]["rails"]
        }
        total_energy_j = 0.0
        peak_ram_mib = 0.0
        gr3d_pct_seconds = 0.0
        gr3d_present = samples[0]["jetson"].get("gr3d_load_pct") is not None
        for left, right in zip(samples, samples[1:]):
            if left.get("jetson") is None or right.get("jetson") is None:
                raise ResourceCollectionError(
                    "Jetson telemetry disappeared mid-episode"
                )
            delta_s = (
                int(right["timestamp_ns"]) - int(left["timestamp_ns"])
            ) / 1_000_000_000.0
            if delta_s <= 0.0:
                continue
            for name in rail_energy:
                rail_energy[name] += (
                    (
                        float(left["jetson"]["rails"][name]["power_w"])
                        + float(right["jetson"]["rails"][name]["power_w"])
                    )
                    * 0.5
                    * delta_s
                )
            total_energy_j += (
                (
                    float(left["jetson"]["total_power_w"])
                    + float(right["jetson"]["total_power_w"])
                )
                * 0.5
                * delta_s
            )
            if gr3d_present:
                gr3d_pct_seconds += (
                    (
                        float(left["jetson"]["gr3d_load_pct"])
                        + float(right["jetson"]["gr3d_load_pct"])
                    )
                    * 0.5
                    * delta_s
                )
        for sample in samples:
            peak_ram_mib = max(peak_ram_mib, float(sample["jetson"]["ram_used_mib"]))
        summary["jetson"] = {
            "rails": {
                name: {"energy_j": energy} for name, energy in rail_energy.items()
            },
            "total_rails_energy_j": total_energy_j,
            "average_total_power_w": total_energy_j / elapsed_s,
            "peak_ram_used_mib": peak_ram_mib,
            "mean_gr3d_load_pct": (
                gr3d_pct_seconds / elapsed_s if gr3d_present else None
            ),
        }
    else:
        summary["jetson"] = None

    if robot_samples is not None:
        summary["robot"] = _summarize_robot(robot_samples)
    elif samples[0].get("robot") is not None:
        summary["robot"] = _summarize_robot(samples)
    else:
        summary["robot"] = None

    io_enabled = samples[0].get("io") is not None
    if io_enabled:
        if samples[-1].get("io") is None:
            raise ResourceCollectionError(
                "process I/O telemetry disappeared mid-episode"
            )
        first_io, last_io = samples[0]["io"], samples[-1]["io"]
        io_summary: dict[str, int] = {}
        for key in _IO_COUNTER_KEYS:
            delta = int(last_io[key]) - int(first_io[key])
            if delta < 0:
                raise ResourceCollectionError(
                    "process I/O counters decreased mid-episode"
                )
            io_summary[key] = delta
        summary["process_io"] = io_summary
    else:
        summary["process_io"] = None

    gp_enabled = samples[0].get("gpu_processes") is not None
    if gp_enabled:
        other_counts: list[float] = []
        peak_other_memory_mib: float | None = None
        window_count = 0
        tree_sm_values: list[float] = []
        other_sm_values: list[float] = []
        for sample in samples:
            gpu_processes = sample.get("gpu_processes")
            if gpu_processes is None:
                raise ResourceCollectionError(
                    "GPU process accounting disappeared mid-episode"
                )
            other_pids: set[int] = set()
            other_memory_mib = 0.0
            memory_known = False
            window_present = False
            tree_sm = 0.0
            other_sm = 0.0
            for device in gpu_processes["devices"]:
                for process in device["processes"]:
                    if process["in_profiler_tree"]:
                        continue
                    other_pids.add(int(process["pid"]))
                    if process["used_memory_mib"] is not None:
                        other_memory_mib += float(process["used_memory_mib"])
                        memory_known = True
                window = device["utilization_window"]
                if window is None:
                    continue
                window_present = True
                for process in window["processes"]:
                    if process["in_profiler_tree"]:
                        tree_sm += float(process["sm_pct"])
                    else:
                        other_sm += float(process["sm_pct"])
            other_counts.append(float(len(other_pids)))
            if memory_known:
                peak_other_memory_mib = max(
                    peak_other_memory_mib or 0.0, other_memory_mib
                )
            if window_present:
                window_count += 1
                tree_sm_values.append(tree_sm)
                other_sm_values.append(other_sm)
        summary["gpu_processes"] = {
            "scope": "nvml_per_process_accounting_sum_across_selected_gpus",
            "mean_other_process_count": sum(other_counts) / len(other_counts),
            "peak_other_used_memory_mib": peak_other_memory_mib,
            "utilization_window_count": window_count,
            "profiler_tree_mean_sm_pct": (
                sum(tree_sm_values) / len(tree_sm_values) if window_count else None
            ),
            "other_mean_sm_pct": (
                sum(other_sm_values) / len(other_sm_values) if window_count else None
            ),
            "other_peak_sm_pct": max(other_sm_values) if window_count else None,
        }
    else:
        summary["gpu_processes"] = None

    if engine_stats is not None:
        if episode_span_ns is None:
            raise ValueError("engine_stats require the episode span")
        summary["sampler"] = _summarize_sampler(
            samples,
            engine_stats=engine_stats,
            episode_span_ns=episode_span_ns,
            inproc_stats=inproc_stats,
        )
    return summary


__all__ = [
    "ResourceCollectionError",
    "ResourceMonitor",
    "measure_idle_baseline",
    "summarize_percpu",
    "summarize_resources",
]
