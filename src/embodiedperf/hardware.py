"""Select the measured power domain and integrate over the active window."""

from __future__ import annotations

from pathlib import Path

import numpy as np


THOR_RAILS = ("VIN",)
ORIN_RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")


def board_rails(model=None):
    if model is None:
        try:
            model = Path("/proc/device-tree/model").read_text().strip("\x00")
        except OSError:
            model = ""
    if "thor" in model.lower():
        return THOR_RAILS
    if "orin" in model.lower():
        return ORIN_RAILS
    raise ValueError("Supply the measured rail names for this Jetson board")


def hardware_options(hardware="auto", gpu_ids=None):
    """Keyword arguments for ProfilerConfig on the policy's physical device."""
    if hardware == "auto":
        if Path("/etc/nv_tegra_release").is_file():
            return dict(platform="jetson", rails=board_rails(), gpu_ids=())
        hardware = "h100"
    if hardware in ("thor", "orin"):
        return dict(platform="jetson", rails=board_rails(hardware), gpu_ids=())
    if hardware == "cpu":
        return dict(platform="cuda", gpu_ids=())
    if hardware == "h100":
        ids = (0,) if gpu_ids is None else tuple(gpu_ids)
        return dict(platform="cuda", gpu_ids=ids, gpu_energy_counter=bool(ids))
    raise ValueError("hardware must be auto, h100, thor, orin, or cpu")


def window_energy(samples, start_ns, end_ns, rails, gpu_ids):
    """Interpolate boundary readings and integrate only inside the measured window."""
    if not rails and not gpu_ids:
        return None
    if len(samples) < 2:
        raise ValueError("power measurement requires two boundary readings")
    times = np.asarray([s["timestamp_ns"] - start_ns for s in samples]) / 1e9
    duration = (end_ns - start_ns) / 1e9
    if (
        duration < 0
        or times[0] > 0
        or times[-1] < duration
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(
            "power samples must bracket the profiling window in time order"
        )
    inside = (times > 0) & (times < duration)
    points = np.r_[0.0, times[inside], duration]

    def integral(power):
        watts = np.interp(points, times, power)
        return float(np.sum((watts[1:] + watts[:-1]) * 0.5 * np.diff(points)))

    if rails:
        by_rail = {
            name: integral([s["jetson"]["rails"][name]["power_w"] for s in samples])
            for name in rails
        }
        if "VIN" in by_rail:
            scope, total = "thor_board_input", by_rail["VIN"]
        elif set(ORIN_RAILS).issubset(by_rail):
            scope, total = "orin_module", sum(by_rail[name] for name in ORIN_RAILS)
        else:
            scope, total = "selected_rails", sum(by_rail.values())
        return dict(
            scope=scope, joules=total, rails_j=by_rail, method="integrated_power"
        )

    gpu = [s["gpu"] for s in samples]
    power_j = integral([r["power_w"] for r in gpu])
    result = dict(
        scope="selected_gpu",
        gpu_ids=list(gpu_ids),
        integrated_power_j=power_j,
        joules=power_j,
        method="integrated_power",
    )
    if "energy_counter_mj" in gpu[0]["devices"][0]:
        counters = np.asarray(
            [[d["energy_counter_mj"] for d in r["devices"]] for r in gpu],
            dtype=np.int64,
        )
        if np.any(np.diff(counters, axis=0) < 0):
            raise ValueError("NVML energy counter decreased within the window")
        delta_j = (counters - counters[0]).sum(axis=1) / 1000.0
        begin, end = np.interp([0.0, duration], times, delta_j)
        result.update(joules=float(end - begin), method="nvml_counter")
    return result
