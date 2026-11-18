"""Session recording: launch/attach workload, drive hf_sampler, write meta.

A session directory holds ``trace.bin`` (sampler output), ``meta.json``
(config, discovery, provenance, sampler stats), optional workload
stdout/stderr captures, and whatever marks file the workload itself writes.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
import platform
import signal
import subprocess
import sys
import time
from threading import Event
from dataclasses import dataclass
from pathlib import Path

from ._discover import Sources, _children_of, discover_sources, find_pids
from ._native import sampler_binary


class RecordError(RuntimeError):
    pass


@dataclass
class SessionResult:
    session_dir: Path
    trace_path: Path
    meta_path: Path
    stats: dict
    workload_returncode: int | None


def _read_provenance(proc_root: Path) -> dict:
    prov: dict = {
        "uname": " ".join(platform.uname()),
        "python": sys.version.split()[0],
        "ncpu_online": os.cpu_count(),
    }
    for key, path in {
        "device_tree_model": Path("/proc/device-tree/model"),
        "nv_tegra_release": Path("/etc/nv_tegra_release"),
        "nvpmodel_status": Path("/var/lib/nvpmodel/status"),
        "clocksource": Path(
            "/sys/devices/system/clocksource/clocksource0/current_clocksource"
        ),
    }.items():
        try:
            prov[key] = path.read_text(errors="replace").strip().strip("\x00")
        except OSError:
            prov[key] = None
    prov["proc_root"] = str(proc_root)
    return prov


def _cmdline_of(pid: int, proc_root: Path) -> str | None:
    try:
        raw = (proc_root / str(pid) / "cmdline").read_bytes()
    except OSError:
        return None
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()


def _terminate(proc: subprocess.Popen, *, graceful_signal: int, timeout: float) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(graceful_signal)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def record_session(
    session_dir: str | Path,
    *,
    pids: list[int] | None = None,
    match: str | None = None,
    workload_cmd: list[str] | None = None,
    duration_s: float | None = None,
    warmup_s: float = 5.0,
    fast_hz: float = 1000.0,
    slow_hz: float = 47.0,
    thread_every: int = 1,
    cpu_every: int | None = None,
    cpu: int | None = None,
    rt: bool = False,
    max_mb: int = 512,
    no_sources: bool = False,
    tag: str | None = None,
    notes: dict | None = None,
    sys_root: str | Path = "/sys",
    proc_root: str | Path = "/proc",
    sampler_bin: str | Path | None = None,
    stop_event=None,
) -> SessionResult:
    """Run one hf profiling session. Exactly one of pids/match/workload_cmd."""
    chosen = [x is not None for x in (pids, match, workload_cmd)]
    if sum(chosen) != 1:
        raise ValueError("provide exactly one of pids=, match=, workload_cmd=")
    if workload_cmd is None and duration_s is None and stop_event is None:
        raise ValueError("duration_s is required when attaching to existing pids")

    session = Path(session_dir)
    session.mkdir(parents=True, exist_ok=True)
    trace_path = session / "trace.bin"
    meta_path = session / "meta.json"
    proc_root = Path(proc_root)

    binary = Path(sampler_bin) if sampler_bin is not None else sampler_binary()

    workload: subprocess.Popen | None = None
    workload_stdout = workload_stderr = None
    sampler: subprocess.Popen | None = None
    try:
        if workload_cmd is not None:
            workload_stdout = open(session / "workload_stdout.txt", "wb")
            workload_stderr = open(session / "workload_stderr.txt", "wb")
            workload = subprocess.Popen(
                workload_cmd, stdout=workload_stdout, stderr=workload_stderr
            )
            deadline = time.monotonic() + warmup_s
            while time.monotonic() < deadline:
                if workload.poll() is not None:
                    raise RecordError(
                        f"workload exited during warmup (rc={workload.returncode}); "
                        f"see {session / 'workload_stderr.txt'}"
                    )
                time.sleep(0.1)
            target_pids = [workload.pid]
        elif match is not None:
            target_pids = find_pids(match, proc_root=proc_root)
            if not target_pids:
                raise RecordError(f"no process matches {match!r}")
        else:
            assert pids is not None
            target_pids = list(pids)
        # fold in direct children (e.g. the camera process) discovered now
        target_pids = sorted(set(target_pids) | _children_of(set(target_pids), proc_root))

        sources = Sources() if no_sources else discover_sources(sys_root=sys_root)

        ncpu = os.cpu_count() or 1
        if cpu_every is None:
            cpu_every = 1 if ncpu <= 32 else 4

        argv: list[str] = [
            str(binary),
            "--out", str(trace_path),
            "--fast-hz", str(fast_hz),
            "--slow-hz", str(slow_hz),
            "--thread-every", str(thread_every),
            "--cpu-every", str(cpu_every),
            "--max-mb", str(max_mb),
        ]
        for pid in target_pids:
            argv += ["--pid", str(pid)]
        if duration_s is not None:
            argv += ["--duration", str(duration_s)]
        if cpu is not None:
            argv += ["--cpu", str(cpu)]
        if rt:
            argv.append("--rt")
        if str(proc_root) != "/proc":
            argv += ["--proc-root", str(proc_root)]
        if sources.gr3d:
            argv += ["--gr3d", sources.gr3d]
        if sources.devfreq:
            argv += ["--devfreq", sources.devfreq]
        for rail in sources.rails:
            argv += ["--rail", rail.cli_spec()]
        for cpu_id, path in sources.cpufreq:
            argv += ["--cpufreq", f"{cpu_id}:{path}"]
        for name, path in sources.thermal:
            argv += ["--thermal", f"{name}:{path}"]
        if tag:
            argv += ["--tag", tag]

        meta: dict = {
            "schema": "embodiedperf-hf-meta-v1",
            "session_dir": str(session),
            "argv": argv,
            "config": {
                "fast_hz": fast_hz,
                "slow_hz": slow_hz,
                "thread_every": thread_every,
                "cpu_every": cpu_every,
                "duration_s": duration_s,
                "warmup_s": warmup_s if workload_cmd is not None else None,
                "cpu": cpu,
                "rt": rt,
                "max_mb": max_mb,
            },
            "targets": {
                str(pid): _cmdline_of(pid, proc_root) for pid in target_pids
            },
            "workload_cmd": workload_cmd,
            "sources": sources.to_meta(),
            "provenance": _read_provenance(proc_root),
            "notes": notes or {},
            "wall_time_start": time.time(),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        clock_before_ns = time.perf_counter_ns()
        sampler = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )

        # Wait for the sampler (bounded by duration) and the workload.
        while True:
            if stop_event is not None and stop_event.is_set():
                _terminate(sampler, graceful_signal=signal.SIGTERM, timeout=10)
                break
            try:
                sampler.wait(timeout=0.02 if stop_event is not None else 0.2)
                break
            except subprocess.TimeoutExpired:
                pass
            if workload is not None and workload.poll() is not None:
                _terminate(sampler, graceful_signal=signal.SIGTERM, timeout=15)
                break
        if sampler.poll() is None:
            try:
                sampler.wait(timeout=(duration_s or 0) + 30)
            except subprocess.TimeoutExpired:
                _terminate(sampler, graceful_signal=signal.SIGTERM, timeout=15)
        stdout, stderr = sampler.communicate()
        clock_after_ns = time.perf_counter_ns()
        if sampler.returncode != 0:
            raise RecordError(
                f"hf_sampler failed (rc={sampler.returncode}): {stderr.strip()}"
            )

        stats: dict = {}
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                stats = json.loads(line)
        if stderr.strip():
            stats["sampler_stderr"] = stderr.strip()

        # Clock-domain handshake: the trace's t0 must sit inside our own
        # perf_counter window, otherwise alignment with marks is meaningless.
        with open(trace_path, "rb") as f:
            header = json.loads(f.readline().decode("utf-8"))
        t0 = int(header["t0_ns"])
        if not (clock_before_ns <= t0 <= clock_after_ns):
            raise RecordError(
                "sampler clock is not in this process's perf_counter domain "
                f"({clock_before_ns} !<= {t0} !<= {clock_after_ns})"
            )

        workload_rc: int | None = None
        if workload is not None:
            # SIGINT first so the workload's finally/atexit saves its marks.
            _terminate(workload, graceful_signal=signal.SIGINT, timeout=10)
            workload_rc = workload.returncode

        meta["sampler_stats"] = stats
        meta["trace_header"] = header
        meta["clock_handshake_ns"] = [clock_before_ns, t0, clock_after_ns]
        meta["wall_time_end"] = time.time()
        meta["workload_returncode"] = workload_rc
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return SessionResult(session, trace_path, meta_path, stats, workload_rc)
    finally:
        if sampler is not None and sampler.poll() is None:
            _terminate(sampler, graceful_signal=signal.SIGTERM, timeout=10)
        if workload is not None and workload.poll() is None:
            _terminate(workload, graceful_signal=signal.SIGINT, timeout=10)
        if workload_stdout is not None:
            workload_stdout.close()
        if workload_stderr is not None:
            workload_stderr.close()


@contextmanager
def record_workers(
    session_dir: str | Path, pids: Iterable[int], *, cpu: int | None = None, max_mb: int = 512
) -> Iterator[None]:
    """Sample the given workers together, from before the first release through completion."""
    workers = list(pids)
    if not workers:
        raise ValueError("record_workers requires at least one worker PID")
    directory = Path(session_dir)
    directory.mkdir(parents=True, exist_ok=False)
    header = directory / "trace.bin"
    binary = sampler_binary()
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(
            record_session,
            directory,
            pids=workers,
            cpu=cpu,
            max_mb=max_mb,
            sampler_bin=binary,
            stop_event=stop,
        )
        try:
            deadline = time.monotonic() + 30
            while not header.is_file() or header.stat().st_size == 0:
                if job.done():
                    job.result()
                    raise RecordError("native sampler exited before the measurement window")
                if time.monotonic() > deadline:
                    raise RecordError("native sampler did not become ready")
                time.sleep(0.005)
            yield
            if job.done():
                job.result()
                raise RecordError("native sampler stopped during the measurement window")
        finally:
            stop.set()
        session = job.result()
        if session.stats.get("stop_reason") != "signal":
            raise RecordError(f"unexpected sampler stop: {session.stats.get('stop_reason')}")
