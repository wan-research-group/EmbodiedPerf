"""Sampling engine, in-process driver, and the out-of-process sampler child.

One absolute-deadline engine backs three uses:

- ``ChildSampler`` spawns ``python -m embodiedperf._sampler``; the child owns
  the machine/tree-observable monitor (``/proc`` tree, NVML, RAPL, DCGM) so
  sampling cadence survives evaluator-side GIL capture by native extensions.
- ``InProcessSampler`` drives any duck-typed monitor from a thread inside the
  current process. Production uses it only for sources that cannot leave the
  evaluator process (CUDA allocator, robot SDKs); tests use it to inject fake
  monitors.
- The child's command loop reuses the same engine, so scheduler semantics are
  identical in every mode: samples are taken at monotonic absolute deadlines,
  a late sampler skips missed deadlines (counted, never burst-recovered), and
  every sample keeps its honest collection window instead of a forced stamp.

Cross-process timestamps rely on ``time.perf_counter_ns`` being
``CLOCK_MONOTONIC`` on Linux (shared by all processes); the handshake
verifies this fail-closed.
"""

from __future__ import annotations

import inspect
import json
import os
import selectors
import subprocess
import sys
import threading
import time
from typing import Any

from ._resources import (
    ResourceCollectionError,
    _GpuAllocatorCollector,
    _RobotCollector,
    _series_percentile,
    measure_idle_baseline,
)

_HANDSHAKE_TIMEOUT_S = 120.0
_COMMAND_TIMEOUT_S = 120.0
_RAPL_KEEPALIVE_S = 10.0


class _SamplingEngine:
    """Absolute-deadline periodic sampling over one duck-typed monitor."""

    def __init__(self, monitor: Any, *, interval_s: float, max_samples: int) -> None:
        if not (interval_s > 0.0):
            raise ValueError("sampling interval must be positive")
        self._monitor = monitor
        self._interval_ns = round(interval_s * 1_000_000_000.0)
        self._max_samples = int(max_samples)
        try:
            parameters = inspect.signature(monitor.sample).parameters
            self._timed_sample = "timings_ms" in parameters
        except (TypeError, ValueError):
            self._timed_sample = False
        self._samples: list[dict[str, Any]] = []
        self._probe_ms: dict[str, list[float]] = {}
        self._skipped = 0
        self._start_ns: int | None = None
        self._next_deadline_ns: int | None = None

    @property
    def active(self) -> bool:
        return self._start_ns is not None

    def _take_sample(self) -> dict[str, Any]:
        if len(self._samples) >= self._max_samples:
            raise ResourceCollectionError(
                f"episode exceeded the {self._max_samples}-sample resource "
                "safety limit"
            )
        t0_ns = time.perf_counter_ns()
        if self._timed_sample:
            timings: dict[str, float] = {}
            sample = self._monitor.sample(timings_ms=timings)
            for name, value in timings.items():
                self._probe_ms.setdefault(name, []).append(value)
        else:
            sample = self._monitor.sample()
        sample["t0_ns"] = t0_ns
        self._samples.append(sample)
        return sample

    def begin(self, start_ns: int) -> None:
        if self._start_ns is not None:
            raise RuntimeError("sampling engine is already active")
        self._samples = []
        self._probe_ms = {}
        self._skipped = 0
        begin_episode = getattr(self._monitor, "begin_episode", None)
        try:
            if callable(begin_episode):
                begin_episode(start_ns)
            self._take_sample()
        except BaseException:
            self._call_abort_episode()
            raise
        self._start_ns = start_ns
        self._next_deadline_ns = start_ns + self._interval_ns

    def deadline_ns(self) -> int | None:
        return self._next_deadline_ns if self._start_ns is not None else None

    def on_deadline(self) -> None:
        if self._start_ns is None or self._next_deadline_ns is None:
            raise RuntimeError("sampling engine is not active")
        try:
            self._take_sample()
        except BaseException:
            self.abort()
            raise
        now_ns = time.perf_counter_ns()
        self._next_deadline_ns += self._interval_ns
        if self._next_deadline_ns <= now_ns:
            missed = (now_ns - self._next_deadline_ns) // self._interval_ns + 1
            self._skipped += int(missed)
            self._next_deadline_ns += int(missed) * self._interval_ns

    def end(
        self, end_ns: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any]]:
        if self._start_ns is None:
            raise RuntimeError("sampling engine is not active")
        start_ns = self._start_ns
        try:
            final = self._take_sample()
        except BaseException:
            self.abort()
            raise
        boundary_first = self._samples[0]
        periodic = [
            sample
            for sample in self._samples[1:-1]
            if int(sample["timestamp_ns"]) <= end_ns
        ]
        selected = [boundary_first, *periodic, final]
        stats = {
            "target_interval_ms": self._interval_ns / 1_000_000.0,
            "periodic_sample_count": len(periodic),
            "skipped_deadlines": self._skipped,
            "probe_ms": (
                {
                    name: {
                        "p50": _series_percentile(values, 0.5),
                        "p95": _series_percentile(values, 0.95),
                        "max": max(values),
                    }
                    for name, values in sorted(self._probe_ms.items())
                }
                if self._probe_ms
                else None
            ),
        }
        self._start_ns = None
        self._next_deadline_ns = None
        self._samples = []
        end_episode = getattr(self._monitor, "end_episode", None)
        dcgm = end_episode(start_ns, end_ns) if callable(end_episode) else None
        return selected, dcgm, stats

    def _call_abort_episode(self) -> None:
        abort_episode = getattr(self._monitor, "abort_episode", None)
        if callable(abort_episode):
            abort_episode()

    def abort(self) -> None:
        self._start_ns = None
        self._next_deadline_ns = None
        self._samples = []
        self._call_abort_episode()


class InProcessSampler:
    """Thread-driven sampler for monitors that must stay in this process.

    The thread shares the workload's GIL: a native extension that holds the
    GIL starves this sampler, which is exactly why the default machine-level
    backend is the sampler child instead. Only allocator/robot sources (and
    test fakes) use this driver.
    """

    def __init__(
        self, monitor: Any, *, interval_s: float, max_samples: int = 100_000
    ) -> None:
        self._monitor = monitor
        self._engine = _SamplingEngine(
            monitor, interval_s=interval_s, max_samples=max_samples
        )
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._error: BaseException | None = None

    def begin(self, start_ns: int) -> None:
        if self._thread is not None:
            raise RuntimeError("sampler already started")
        self._engine.begin(start_ns)
        self._stop.clear()
        self._error = None
        self._thread = threading.Thread(
            target=self._run, name="embodiedperf-inproc-sampler", daemon=True
        )
        try:
            self._thread.start()
        except BaseException:
            self._thread = None
            self._engine.abort()
            raise

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                deadline = self._engine.deadline_ns()
                if deadline is None:
                    return
                wait_s = (deadline - time.perf_counter_ns()) / 1_000_000_000.0
                if wait_s > 0.0 and self._stop.wait(wait_s):
                    return
                if self._stop.is_set():
                    return
                self._engine.on_deadline()
        except BaseException as exc:
            self._error = exc
            self._stop.set()

    def _join(self) -> None:
        thread, self._thread = self._thread, None
        if thread is not None:
            self._stop.set()
            thread.join()

    def end(
        self, end_ns: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any]]:
        if self._thread is None:
            raise RuntimeError("sampler was not started")
        self._join()
        if self._error is not None:
            raise ResourceCollectionError(
                "background resource sampling failed"
            ) from self._error
        return self._engine.end(end_ns)

    def abort(self) -> None:
        self._join()
        self._engine.abort()

    def idle(self, duration_s: float, interval_s: float) -> dict[str, Any]:
        return measure_idle_baseline(
            self._monitor, duration_s=duration_s, interval_s=interval_s
        )

    def close(self) -> None:
        self._join()
        close = getattr(self._monitor, "close", None)
        if callable(close):
            close()


class InprocTierMonitor:
    """Allocator/robot sources sampled in the evaluator process by contract."""

    def __init__(
        self,
        *,
        allocator_source: Any | None = None,
        robot_source: Any | None = None,
        robot_joints: Any = (),
    ) -> None:
        self._allocator = (
            _GpuAllocatorCollector(allocator_source)
            if allocator_source is not None
            else None
        )
        self._robot = (
            _RobotCollector(robot_source, robot_joints)
            if robot_source is not None
            else None
        )
        if self._allocator is None and self._robot is None:
            raise ValueError("the in-process tier needs at least one source")

    def sample(
        self,
        timestamp_ns: int | None = None,
        *,
        timings_ms: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self._allocator is not None:
            result["gpu_allocator"] = self._allocator.sample()
        if self._robot is not None:
            result["robot"] = self._robot.sample()
        result["timestamp_ns"] = (
            time.perf_counter_ns() if timestamp_ns is None else timestamp_ns
        )
        return result

    def close(self) -> None:
        if self._robot is not None:
            self._robot.close()


class ChildSampler:
    """Parent-side client for the out-of-process sampler child."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        sent_ns = time.perf_counter_ns()
        # The child must import the exact same package even when the parent
        # found it through in-process sys.path edits rather than the env.
        package_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        environment = dict(os.environ)
        existing_path = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = (
            package_parent
            if not existing_path
            else os.pathsep.join([package_parent, existing_path])
        )
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-m", "embodiedperf._sampler_child"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                text=True,
                env=environment,
            )
            assert self._process.stdin is not None
            self._process.stdin.write(
                json.dumps(config, allow_nan=False, separators=(",", ":")) + "\n"
            )
            self._process.stdin.flush()
        except BaseException as exc:
            self._kill()
            raise ResourceCollectionError(
                "the sampler child process could not be started"
            ) from exc
        handshake = self._read_reply(_HANDSHAKE_TIMEOUT_S)
        received_ns = time.perf_counter_ns()
        clock_ns = handshake.get("clock_ns")
        if (
            not isinstance(clock_ns, int)
            or not sent_ns <= clock_ns <= received_ns
        ):
            self._kill()
            raise ResourceCollectionError(
                "the sampler child clock is not in this process's "
                "perf_counter domain"
            )

    def _kill(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.kill()
            process.wait(timeout=5.0)
        except Exception:
            pass

    def _read_reply(self, timeout_s: float) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdout is None:
            raise ResourceCollectionError("the sampler child is not running")
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    self._kill()
                    raise ResourceCollectionError(
                        "the sampler child did not reply before the timeout"
                    )
                if not selector.select(remaining):
                    continue
                line = process.stdout.readline()
                if not line:
                    self._kill()
                    raise ResourceCollectionError(
                        "the sampler child exited unexpectedly"
                    )
                try:
                    reply = json.loads(line)
                except json.JSONDecodeError as exc:
                    self._kill()
                    raise ResourceCollectionError(
                        "the sampler child sent an invalid reply"
                    ) from exc
                if not isinstance(reply, dict):
                    self._kill()
                    raise ResourceCollectionError(
                        "the sampler child sent an invalid reply"
                    )
                if reply.get("error") is not None:
                    raise ResourceCollectionError(
                        f"sampler child: {reply['error']}"
                    )
                return reply
        finally:
            selector.close()

    def _request(
        self, payload: dict[str, Any], *, timeout_s: float = _COMMAND_TIMEOUT_S
    ) -> dict[str, Any]:
        with self._lock:
            process = self._process
            if process is None or process.stdin is None:
                raise ResourceCollectionError("the sampler child is not running")
            try:
                process.stdin.write(
                    json.dumps(payload, allow_nan=False, separators=(",", ":"))
                    + "\n"
                )
                process.stdin.flush()
            except OSError as exc:
                self._kill()
                raise ResourceCollectionError(
                    "the sampler child became unreachable"
                ) from exc
            return self._read_reply(timeout_s)

    def begin(self, start_ns: int) -> None:
        self._request({"cmd": "begin", "start_ns": start_ns})

    def end(
        self, end_ns: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any]]:
        reply = self._request({"cmd": "end", "end_ns": end_ns})
        return reply["samples"], reply.get("dcgm"), reply["stats"]

    def abort(self) -> None:
        self._request({"cmd": "abort"})

    def idle(self, duration_s: float, interval_s: float) -> dict[str, Any]:
        reply = self._request(
            {"cmd": "idle", "duration_s": duration_s, "interval_s": interval_s},
            timeout_s=duration_s + _COMMAND_TIMEOUT_S,
        )
        return reply["baseline"]

    def close(self) -> None:
        with self._lock:
            if self._process is None:
                return
            try:
                self._request_unlocked_close()
            finally:
                self._kill()

    def _request_unlocked_close(self) -> None:
        process = self._process
        if process is None or process.stdin is None:
            return
        try:
            process.stdin.write(json.dumps({"cmd": "close"}) + "\n")
            process.stdin.flush()
            process.wait(timeout=10.0)
            self._process = None
        except Exception:
            pass


def _build_child_monitor(config: dict[str, Any]) -> Any:
    exclude = [os.getpid()]
    from ._resources import ResourceMonitor

    kwargs: dict[str, Any] = {}
    if config.get("rapl_root") is not None:
        kwargs["rapl_root"] = config["rapl_root"]
    if config.get("hwmon_root") is not None:
        kwargs["hwmon_root"] = config["hwmon_root"]
    if config.get("gr3d_load_path") is not None:
        kwargs["gr3d_load_path"] = config["gr3d_load_path"]
    return ResourceMonitor(
        tuple(config["gpu_ids"]),
        root_pid=int(config["root_pid"]),
        exclude_pids=exclude,
        cpu_rapl=bool(config["cpu_rapl"]),
        dcgm_profile=bool(config["dcgm_profile"]),
        dcgm_interval_s=float(config["dcgm_interval_s"]),
        dcgm_alignment_lag_ms=float(config.get("dcgm_alignment_lag_ms", 215.0)),
        gpu_process_accounting=bool(config["gpu_process_accounting"]),
        gpu_energy_counter=bool(config["gpu_energy_counter"]),
        rails=tuple(config.get("rails") or ()),
        **kwargs,
    )


def _child_reply(value: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    config_line = sys.stdin.readline()
    if not config_line:
        return 1
    try:
        config = json.loads(config_line)
        monitor = _build_child_monitor(config)
        engine = _SamplingEngine(
            monitor,
            interval_s=float(config["interval_s"]),
            max_samples=int(config["max_samples"]),
        )
    except BaseException as exc:  # noqa: BLE001 - forwarded fail-closed
        _child_reply({"error": f"{type(exc).__name__}: {exc}"})
        return 1
    rapl_keepalive = bool(config.get("cpu_rapl"))
    _child_reply({"ready": True, "clock_ns": time.perf_counter_ns()})

    selector = selectors.DefaultSelector()
    selector.register(sys.stdin, selectors.EVENT_READ)
    pending_error: BaseException | None = None
    next_keepalive = time.perf_counter_ns() + round(_RAPL_KEEPALIVE_S * 1e9)
    while True:
        now_ns = time.perf_counter_ns()
        deadline = engine.deadline_ns() if pending_error is None else None
        if deadline is None and rapl_keepalive and not engine.active:
            deadline = next_keepalive
        timeout = (
            None if deadline is None else max(0.0, (deadline - now_ns) / 1e9)
        )
        events = selector.select(timeout)
        if not events:
            try:
                if engine.active and pending_error is None:
                    engine.on_deadline()
                elif rapl_keepalive:
                    monitor.sample()
                    next_keepalive = time.perf_counter_ns() + round(
                        _RAPL_KEEPALIVE_S * 1e9
                    )
            except BaseException as exc:  # noqa: BLE001 - surfaced on next command
                pending_error = exc
            continue
        line = sys.stdin.readline()
        if not line:
            monitor.close()
            return 0
        try:
            command = json.loads(line)
            name = command.get("cmd")
            if pending_error is not None and name in {"begin", "end", "idle"}:
                error, pending_error = pending_error, None
                engine.abort()
                raise ResourceCollectionError(
                    "background resource sampling failed"
                ) from error
            if name == "begin":
                engine.begin(int(command["start_ns"]))
                _child_reply({"ok": True})
            elif name == "end":
                samples, dcgm, stats = engine.end(int(command["end_ns"]))
                _child_reply(
                    {"ok": True, "samples": samples, "dcgm": dcgm, "stats": stats}
                )
            elif name == "abort":
                pending_error = None
                engine.abort()
                _child_reply({"ok": True})
            elif name == "idle":
                baseline = measure_idle_baseline(
                    monitor,
                    duration_s=float(command["duration_s"]),
                    interval_s=float(command["interval_s"]),
                )
                _child_reply({"ok": True, "baseline": baseline})
            elif name == "close":
                monitor.close()
                _child_reply({"ok": True})
                return 0
            else:
                raise ValueError(f"unknown sampler command: {name!r}")
        except BaseException as exc:  # noqa: BLE001 - forwarded fail-closed
            try:
                engine.abort()
            except BaseException:
                pass
            _child_reply({"error": f"{type(exc).__name__}: {exc}"})


__all__ = ["ChildSampler", "InProcessSampler", "InprocTierMonitor"]


if __name__ == "__main__":
    raise SystemExit(main())
