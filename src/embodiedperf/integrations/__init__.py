"""Benchmark factories use the upstream episode loop, policy, and success criterion."""

from __future__ import annotations

from pathlib import Path

from ..config import ProfilerConfig
from ..hardware import hardware_options
from ..profiler import Profiler


def evaluator_profiler(
    benchmark,
    identity,
    *,
    output_dir,
    model,
    checkpoint,
    gpu_ids=None,
    hardware="auto",
    sample_interval_s=0.05,
    idle_baseline_s=0.0,
    cold_start_episodes=0,
    cpu_rapl=False,
    dcgm_profile=False,
    dcgm_interval_s=0.1,
    gpu_process_accounting=False,
    gpu_energy_counter=None,
    synchronize=None,
    metadata=None,
):
    settings = hardware_options(hardware, gpu_ids)
    if gpu_energy_counter is not None and settings["gpu_ids"]:
        settings["gpu_energy_counter"] = gpu_energy_counter
    config = ProfilerConfig(
        output_dir=Path(output_dir) / "embodiedperf",
        benchmark=benchmark,
        model=model,
        metadata={**(metadata or {}), **identity, "checkpoint": str(checkpoint)},
        sample_interval_s=sample_interval_s,
        idle_baseline_s=idle_baseline_s,
        cold_start_episodes=cold_start_episodes,
        cpu_rapl=cpu_rapl,
        dcgm_profile=dcgm_profile,
        dcgm_interval_s=dcgm_interval_s,
        gpu_process_accounting=gpu_process_accounting,
        **settings,
    )
    return Profiler(config, synchronize=synchronize)
