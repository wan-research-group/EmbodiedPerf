"""Periodic WBC timing, synchronized with out-of-process telemetry."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .._report import percentiles
from ..config import ProfilerConfig
from ..hardware import hardware_options, window_energy
from ..profiler import _make_sampler_backend
from ._record import record_workers


@dataclass
class ControlTrace:
    release_ns: np.ndarray
    dispatch_ns: np.ndarray
    complete_ns: np.ndarray
    period_ns: int
    end_ns: int

    def summary(self):
        completed = self.complete_ns >= 0
        response = self.complete_ns[completed] - self.release_ns[completed]
        service = self.complete_ns[completed] - self.dispatch_ns[completed]
        return {
            "scheduled": len(completed),
            "completed": int(completed.sum()),
            "skipped": int((~completed).sum()),
            "completed_deadline_misses": int((response > self.period_ns).sum()),
            "response_ms": percentiles(response / 1e6),
            "service_ms": percentiles(service / 1e6),
            "period_ns": self.period_ns,
            "start_ns": int(self.release_ns[0]),
            "end_ns": self.end_ns,
        }

    def write(self, path):
        with Path(path).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ("slot", "release_ns", "dispatch_ns", "complete_ns", "status")
            )
            for slot, (release, dispatch, complete) in enumerate(
                zip(self.release_ns, self.dispatch_ns, self.complete_ns)
            ):
                if complete < 0:
                    writer.writerow((slot, release, "", "", "skipped"))
                else:
                    writer.writerow((slot, release, dispatch, complete, "completed"))


def _sleep_until(deadline_ns):
    remaining = deadline_ns - time.perf_counter_ns()
    while remaining > 0:
        time.sleep(remaining / 1e9)
        remaining = deadline_ns - time.perf_counter_ns()


def run_periodic(update, *, releases, hz=50, wait_for_output=None):
    """Run one update at a time. update(slot) must return host-ready output or a waitable result."""
    if type(releases) is not int or releases <= 0:
        raise ValueError("releases must be a positive integer")
    if not math.isfinite(hz) or hz <= 0 or hz > 1e9:
        raise ValueError("hz must define a positive nanosecond period")
    period = round(1e9 / hz)
    release = np.arange(releases, dtype=np.int64) * period
    dispatch = np.full(releases, -1, dtype=np.int64)
    complete = np.full_like(dispatch, -1)
    release += time.perf_counter_ns()
    for slot, due in enumerate(release):
        _sleep_until(int(due))
        now = time.perf_counter_ns()
        if now > int(due) + period:
            continue
        dispatch[slot] = now
        output = update(slot)
        if wait_for_output is not None:
            wait_for_output(output)
        complete[slot] = time.perf_counter_ns()
    # Include the final period and any last update still executing at its end.
    end_ns = max(int(release[-1]) + period, int(complete.max()))
    _sleep_until(end_ns)
    return ControlTrace(release, dispatch, complete, period, end_ns)


def profile_control(
    output_dir,
    update,
    *,
    model,
    releases,
    hz=50,
    hardware="auto",
    gpu_ids=None,
    wait_for_output=None,
    sampler_cpu=None,
):
    """Capture one warmed-up control window and its hardware energy in a fresh directory."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"control output directory must be empty: {directory}")
    native = directory / "telemetry"
    settings = hardware_options(hardware, gpu_ids)
    config = ProfilerConfig(
        output_dir=directory, model=model, benchmark="WBC", **settings
    )
    with record_workers(native, [os.getpid()], cpu=sampler_cpu):
        collector = _make_sampler_backend(config)
        try:
            collector.begin(time.perf_counter_ns())
            trace = run_periodic(
                update, releases=releases, hz=hz, wait_for_output=wait_for_output
            )
            samples, _, _ = collector.end(trace.end_ns)
        finally:
            collector.close()
    summary = trace.summary()
    summary["model"] = model
    summary["energy"] = window_energy(
        samples, int(trace.release_ns[0]), trace.end_ns, config.rails, config.gpu_ids
    )
    trace.write(directory / "requests.csv")
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
