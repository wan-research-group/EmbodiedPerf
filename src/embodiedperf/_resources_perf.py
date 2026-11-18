"""Private perf_event backends: CPU PMU counters and uncore IMC bandwidth.

Both collectors speak the ``perf_event_open`` syscall directly through
ctypes so no ``perf`` binary is required.

``_PerfEventCollector`` opens counting-mode counters on the profiler
process with ``inherit=1`` before the workload forks, so every child
created afterwards is aggregated into the same counters; processes that
existed before the profiler are not counted, and ``exclude_kernel``
restricts counts to user space. Under multiplexing the kernel reports
``time_enabled``/``time_running`` per counter; raw counts and both times
are recorded so scaling stays an explicit, disclosed correction.

``_UncoreImcCollector`` opens system-wide integrated-memory-controller
counters discovered from sysfs. IMC counters cover the whole socket, not
one process, and need perf system-wide permission (root, CAP_PERFMON, or
``kernel.perf_event_paranoid<=0``); they are typically absent inside
virtual machines.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
import fcntl
import os
from pathlib import Path
import platform
import re
import struct


class ResourceCollectionError(RuntimeError):
    """Raised when an explicitly requested resource source is unavailable."""


_PERF_EVENT_OPEN_SYSCALL = {"x86_64": 298, "aarch64": 241, "arm64": 241}
_PERF_TYPE_HARDWARE = 0
_PERF_TYPE_HW_CACHE = 3
_PERF_TYPE_RAW = 4
_PERF_IOC_ENABLE = 0x2400
# read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING
_PERF_READ_FORMAT = (1 << 0) | (1 << 1)
_RAW_EVENT_RE = re.compile(r"^raw:0x[0-9a-fA-F]{1,16}$")

# hw_cache config: cache_id | (op_id << 8) | (result_id << 16)
_KNOWN_PERF_EVENTS: dict[str, tuple[int, int]] = {
    "cycles": (_PERF_TYPE_HARDWARE, 0),
    "instructions": (_PERF_TYPE_HARDWARE, 1),
    "cache_references": (_PERF_TYPE_HARDWARE, 2),
    "cache_misses": (_PERF_TYPE_HARDWARE, 3),
    "branches": (_PERF_TYPE_HARDWARE, 4),
    "branch_misses": (_PERF_TYPE_HARDWARE, 5),
    "l1d_read_access": (_PERF_TYPE_HW_CACHE, 0 | (0 << 8) | (0 << 16)),
    "l1d_read_miss": (_PERF_TYPE_HW_CACHE, 0 | (0 << 8) | (1 << 16)),
    "llc_read_access": (_PERF_TYPE_HW_CACHE, 2 | (0 << 8) | (0 << 16)),
    "llc_read_miss": (_PERF_TYPE_HW_CACHE, 2 | (0 << 8) | (1 << 16)),
}

# Fills the general-purpose counters of common PMUs (AMD Zen and ARMv8 have
# 6) without kernel multiplexing; documented for callers, not applied
# implicitly.
PORTABLE_PERF_EVENT_SET = (
    "cycles",
    "instructions",
    "branches",
    "branch_misses",
    "cache_references",
    "cache_misses",
)


def _is_valid_perf_event_name(name: str) -> bool:
    return name in _KNOWN_PERF_EVENTS or bool(_RAW_EVENT_RE.match(name))


def _event_type_and_config(name: str) -> tuple[int, int]:
    if name in _KNOWN_PERF_EVENTS:
        return _KNOWN_PERF_EVENTS[name]
    if _RAW_EVENT_RE.match(name):
        return _PERF_TYPE_RAW, int(name.split(":", 1)[1], 16)
    raise ResourceCollectionError(f"unknown perf event name: {name!r}")


class _PerfEventAttr(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64),
        ("sample_period", ctypes.c_uint64),
        ("sample_type", ctypes.c_uint64),
        ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("wakeup_events", ctypes.c_uint32),
        ("bp_type", ctypes.c_uint32),
        ("config1", ctypes.c_uint64),
        ("config2", ctypes.c_uint64),
        ("branch_sample_type", ctypes.c_uint64),
        ("sample_regs_user", ctypes.c_uint64),
        ("sample_stack_user", ctypes.c_uint32),
        ("clockid", ctypes.c_int32),
        ("sample_regs_intr", ctypes.c_uint64),
        ("aux_watermark", ctypes.c_uint32),
        ("sample_max_stack", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
    ]


def _open_perf_event(
    event_type: int,
    config: int,
    *,
    pid: int,
    cpu: int,
    inherit: bool,
    exclude_kernel: bool,
) -> int:
    """Open one disabled counting-mode counter; returns the fd or raises OSError."""

    machine = platform.machine()
    syscall_nr = _PERF_EVENT_OPEN_SYSCALL.get(machine)
    if syscall_nr is None:
        raise OSError(0, f"perf_event_open syscall number unknown for {machine!r}")
    attr = _PerfEventAttr()
    attr.type = event_type
    attr.size = ctypes.sizeof(_PerfEventAttr)
    attr.config = config
    attr.read_format = _PERF_READ_FORMAT
    # flag bits: disabled(0), inherit(1), exclude_kernel(5), exclude_hv(6)
    flags = 1
    if inherit:
        flags |= 1 << 1
    if exclude_kernel:
        flags |= (1 << 5) | (1 << 6)
    attr.flags = flags
    libc = ctypes.CDLL(None, use_errno=True)
    # PERF_FLAG_FD_CLOEXEC: keep counter fds out of exec'd children; kernel-side
    # inherit counting is unaffected.
    fd = libc.syscall(syscall_nr, ctypes.byref(attr), pid, cpu, -1, 1 << 3)
    if fd < 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    return fd


def _enable_perf_event(fd: int) -> None:
    fcntl.ioctl(fd, _PERF_IOC_ENABLE, 0)


def _read_counter(fd: int) -> tuple[int, int, int]:
    """Read (count, time_enabled_ns, time_running_ns) from a counter fd."""

    payload = os.read(fd, 24)
    if len(payload) != 24:
        raise ResourceCollectionError("perf counter read returned a short payload")
    return struct.unpack("qqq", payload)


def _open_failure_error(context: str, exc: OSError) -> ResourceCollectionError:
    import errno as errno_module

    if exc.errno in (errno_module.EACCES, errno_module.EPERM):
        hint = (
            "perf permission denied; lower kernel.perf_event_paranoid to 2 or "
            "lower (sysctl kernel.perf_event_paranoid=2), or grant CAP_PERFMON"
        )
    elif exc.errno in (errno_module.ENOENT, errno_module.ENODEV, errno_module.EOPNOTSUPP):
        hint = "the event is not supported by this CPU/PMU (common inside VMs)"
    else:
        hint = os.strerror(exc.errno) if exc.errno else str(exc)
    return ResourceCollectionError(f"{context}: {hint} (errno {exc.errno})")


class _PerfEventCollector:
    """Cumulative process-tree user-space PMU counts for explicit named events."""

    def __init__(self, events: Sequence[str]) -> None:
        if not events:
            raise ResourceCollectionError("perf event collection requires event names")
        self._events = tuple(events)
        self._fds: dict[str, int] = {}
        try:
            for name in self._events:
                event_type, config = _event_type_and_config(name)
                try:
                    fd = _open_perf_event(
                        event_type,
                        config,
                        pid=0,
                        cpu=-1,
                        inherit=True,
                        exclude_kernel=True,
                    )
                except OSError as exc:
                    raise _open_failure_error(
                        f"perf event {name!r} could not be opened", exc
                    ) from exc
                self._fds[name] = fd
            for fd in self._fds.values():
                _enable_perf_event(fd)
        except BaseException:
            self.close()
            raise

    def sample(self) -> dict[str, dict[str, int]]:
        result: dict[str, dict[str, int]] = {}
        for name, fd in self._fds.items():
            try:
                count, enabled_ns, running_ns = _read_counter(fd)
            except ResourceCollectionError:
                raise
            except OSError as exc:
                raise ResourceCollectionError(
                    f"perf event {name!r} became unreadable"
                ) from exc
            if count < 0 or enabled_ns < 0 or running_ns < 0:
                raise ResourceCollectionError(
                    f"perf event {name!r} returned negative counters"
                )
            result[name] = {
                "count": count,
                "time_enabled_ns": enabled_ns,
                "time_running_ns": running_ns,
            }
        return result

    def close(self) -> None:
        fds, self._fds = self._fds, {}
        for fd in fds.values():
            try:
                os.close(fd)
            except OSError:
                pass


_DEFAULT_EVENT_SOURCE_ROOT = Path("/sys/bus/event_source/devices")
_IMC_EVENT_PAIRS = (("cas_count_read", "cas_count_write"), ("data_read", "data_write"))


def _parse_pmu_config(pmu_dir: Path, event_spec: str) -> int:
    """Resolve 'event=0x04,umask=0x03' against the PMU's format/ directory."""

    config = 0
    for term in event_spec.strip().split(","):
        name, _, raw_value = term.partition("=")
        if not raw_value:
            raise ResourceCollectionError(
                f"unsupported IMC event term {term!r} in {pmu_dir.name}"
            )
        value = int(raw_value, 0)
        format_spec = (pmu_dir / "format" / name).read_text(encoding="ascii").strip()
        field, _, bit_range = format_spec.partition(":")
        if field != "config":
            raise ResourceCollectionError(
                f"IMC format field {name!r} targets unsupported {field!r}"
            )
        low_bit = int(bit_range.split("-", 1)[0])
        config |= value << low_bit
    return config


def _first_cpu_of(pmu_dir: Path) -> int:
    text = (pmu_dir / "cpumask").read_text(encoding="ascii").strip()
    return int(re.split(r"[,-]", text)[0])


class _UncoreImcCollector:
    """Socket-wide cumulative DRAM read/write bytes from uncore IMC counters."""

    def __init__(self, sysfs_root: str | Path = _DEFAULT_EVENT_SOURCE_ROOT) -> None:
        root = Path(sysfs_root)
        self._read_fds: list[tuple[int, float]] = []
        self._write_fds: list[tuple[int, float]] = []
        self.pmu_names: tuple[str, ...] = ()
        pmu_dirs = sorted(
            path
            for path in (root.glob("uncore_imc*") if root.is_dir() else [])
            if path.is_dir()
        )
        discovered: list[tuple[Path, str, str]] = []
        for pmu_dir in pmu_dirs:
            for read_name, write_name in _IMC_EVENT_PAIRS:
                if (pmu_dir / "events" / read_name).is_file() and (
                    pmu_dir / "events" / write_name
                ).is_file():
                    discovered.append((pmu_dir, read_name, write_name))
                    break
        if not discovered:
            raise ResourceCollectionError(
                "memory bandwidth was requested but no supported uncore IMC PMU "
                f"was found under {root} (looked for uncore_imc*/events/"
                "cas_count_read|data_read; IMC counters need bare metal and are "
                "typically absent inside VMs)"
            )
        try:
            for pmu_dir, read_name, write_name in discovered:
                try:
                    pmu_type = int(
                        (pmu_dir / "type").read_text(encoding="ascii").strip()
                    )
                    cpu = _first_cpu_of(pmu_dir)
                    for event_name, bucket in (
                        (read_name, self._read_fds),
                        (write_name, self._write_fds),
                    ):
                        events_dir = pmu_dir / "events"
                        spec = (events_dir / event_name).read_text(
                            encoding="ascii"
                        ).strip()
                        scale = float(
                            (events_dir / f"{event_name}.scale")
                            .read_text(encoding="ascii")
                            .strip()
                        )
                        unit = (
                            (events_dir / f"{event_name}.unit")
                            .read_text(encoding="ascii")
                            .strip()
                        )
                        if unit != "MiB" or scale <= 0.0:
                            raise ResourceCollectionError(
                                f"IMC event {event_name!r} in {pmu_dir.name} has "
                                f"unsupported unit {unit!r}"
                            )
                        config = _parse_pmu_config(pmu_dir, spec)
                        try:
                            fd = _open_perf_event(
                                pmu_type,
                                config,
                                pid=-1,
                                cpu=cpu,
                                inherit=False,
                                exclude_kernel=False,
                            )
                        except OSError as exc:
                            raise _open_failure_error(
                                f"IMC counter {pmu_dir.name}/{event_name} could "
                                "not be opened (system-wide counters need root, "
                                "CAP_PERFMON, or kernel.perf_event_paranoid<=0)",
                                exc,
                            ) from exc
                        bucket.append((fd, scale * 1024.0 * 1024.0))
                except (OSError, ValueError) as exc:
                    raise ResourceCollectionError(
                        f"IMC PMU {pmu_dir.name} sysfs description is unreadable"
                    ) from exc
            for fd, _ in (*self._read_fds, *self._write_fds):
                _enable_perf_event(fd)
        except BaseException:
            self.close()
            raise
        self.pmu_names = tuple(pmu_dir.name for pmu_dir, _, _ in discovered)

    @staticmethod
    def _sum_bytes(bucket: Sequence[tuple[int, float]]) -> int:
        total = 0.0
        for fd, bytes_per_count in bucket:
            try:
                count, _, _ = _read_counter(fd)
            except OSError as exc:
                raise ResourceCollectionError(
                    "IMC counter became unreadable"
                ) from exc
            if count < 0:
                raise ResourceCollectionError("IMC counter returned a negative count")
            total += count * bytes_per_count
        return int(round(total))

    def sample(self) -> dict[str, int]:
        return {
            "read_bytes": self._sum_bytes(self._read_fds),
            "write_bytes": self._sum_bytes(self._write_fds),
        }

    def close(self) -> None:
        buckets = (*self._read_fds, *self._write_fds)
        self._read_fds = []
        self._write_fds = []
        for fd, _ in buckets:
            try:
                os.close(fd)
            except OSError:
                pass


__all__ = [
    "PORTABLE_PERF_EVENT_SET",
    "_PerfEventCollector",
    "_UncoreImcCollector",
    "_is_valid_perf_event_name",
]
