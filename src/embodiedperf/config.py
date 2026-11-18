"""Validated configuration for the public EmbodiedPerf profiler."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from ._compat import DATACLASS_SLOTS
from .hardware import board_rails
from ._resources_perf import _is_valid_perf_event_name


def _non_empty_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _json_mapping(value: Mapping[str, Any], field_name: str) -> dict[str, Any]:
    result = dict(value)
    if any(not isinstance(key, str) for key in result):
        raise TypeError(f"{field_name} keys must be strings")
    try:
        payload = json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{field_name} must contain finite JSON values") from exc
    return json.loads(payload)


def _gpu_ids(values: Sequence[int]) -> tuple[int, ...]:
    result: list[int] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"gpu_ids[{index}] must be a non-negative integer")
        if value in result:
            raise ValueError(f"gpu_ids contains duplicate physical id {value}")
        result.append(value)
    return tuple(result)


def _rails(values: Sequence[str]) -> tuple[str, ...]:
    result: list[str] = []
    for index, value in enumerate(values):
        rail = _non_empty_text(value, f"rails[{index}]")
        if rail in result:
            raise ValueError(f"rails contains duplicate label {rail!r}")
        result.append(rail)
    return tuple(result)


def _robot_joints(values: Sequence[str]) -> tuple[str, ...]:
    result: list[str] = []
    for index, value in enumerate(values):
        joint = _non_empty_text(value, f"robot_joints[{index}]")
        if joint in result:
            raise ValueError(f"robot_joints contains duplicate name {joint!r}")
        result.append(joint)
    return tuple(result)


def _cpu_perf_events(values: Sequence[str]) -> tuple[str, ...]:
    result: list[str] = []
    for index, value in enumerate(values):
        name = _non_empty_text(value, f"cpu_perf_events[{index}]")
        if not _is_valid_perf_event_name(name):
            raise ValueError(
                f"cpu_perf_events[{index}] is not a known perf event name or "
                f"'raw:0x...' spec: {name!r}"
            )
        if name in result:
            raise ValueError(f"cpu_perf_events contains duplicate event {name!r}")
        result.append(name)
    return tuple(result)


def _detect_platform() -> str:
    return "jetson" if Path("/etc/nv_tegra_release").is_file() else "cuda"


@dataclass(frozen=True, **DATACLASS_SLOTS)
class ProfilerConfig:
    """Configuration shared by all benchmark integrations.

    ``gpu_ids`` selects physical NVML devices on a server. Jetson energy
    uses named power rails. Thor and Orin have board-specific defaults.
    """

    output_dir: str | Path
    benchmark: str
    model: str
    gpu_ids: Sequence[int] = ()
    sample_interval_s: float = 0.05
    cold_start_episodes: int = 1
    metadata: Mapping[str, Any] = field(default_factory=dict)
    platform: str = "auto"
    rails: Sequence[str] = ()
    idle_baseline_s: float = 0.0
    cpu_rapl: bool = False
    cpu_perf_events: Sequence[str] = ()
    memory_bandwidth: bool = False
    dcgm_profile: bool = False
    dcgm_interval_s: float = 0.1
    # Stdout-arrival-to-interval-end correction in absolute milliseconds.
    # Calibrated on H100 (driver 570) with a device-synchronized GPU
    # square wave at the 100 ms query interval (median edge-arrival 317 ms
    # minus the one-period expected update phase; p10-p90 spread ~80 ms). It
    # deliberately does NOT scale with dcgm_interval_s — recalibrate with the
    # square-wave procedure when the query interval, driver, or DCGM version
    # changes.
    dcgm_alignment_lag_ms: float = 215.0
    gpu_process_accounting: bool = False
    gpu_energy_counter: bool = False
    gpu_allocator: bool = False
    robot_joints: Sequence[str] = ()
    robot_power_semantics: str | None = None

    def __post_init__(self) -> None:
        output_dir = Path(self.output_dir).expanduser().resolve()
        benchmark = _non_empty_text(self.benchmark, "benchmark")
        model = _non_empty_text(self.model, "model")
        gpu_ids = _gpu_ids(self.gpu_ids)
        interval = self.sample_interval_s
        if (
            isinstance(interval, bool)
            or not isinstance(interval, (int, float))
            or not math.isfinite(float(interval))
            or float(interval) <= 0.0
        ):
            raise ValueError("sample_interval_s must be a positive finite number")
        cold_start = self.cold_start_episodes
        if (
            isinstance(cold_start, bool)
            or not isinstance(cold_start, int)
            or cold_start < 0
        ):
            raise ValueError("cold_start_episodes must be a non-negative integer")
        if self.platform not in ("auto", "cuda", "jetson"):
            raise ValueError("platform must be 'auto', 'cuda', or 'jetson'")
        platform = _detect_platform() if self.platform == "auto" else self.platform
        rails = _rails(self.rails)
        if platform == "jetson":
            rails = rails or board_rails()
        elif rails:
            raise ValueError("rails are only meaningful on the jetson platform")
        if platform == "jetson" and self.cpu_rapl:
            raise ValueError("cpu_rapl uses x86 powercap and is unavailable on jetson")
        cpu_perf_events = _cpu_perf_events(self.cpu_perf_events)
        if not isinstance(self.memory_bandwidth, bool):
            raise TypeError("memory_bandwidth must be a bool")
        if self.memory_bandwidth and platform == "jetson":
            raise ValueError(
                "memory_bandwidth uses x86 uncore IMC counters and is "
                "unavailable on jetson"
            )
        if not isinstance(self.gpu_energy_counter, bool):
            raise TypeError("gpu_energy_counter must be a bool")
        if self.gpu_energy_counter and not gpu_ids:
            raise ValueError(
                "gpu_energy_counter requires at least one selected GPU id"
            )
        if not isinstance(self.gpu_allocator, bool):
            raise TypeError("gpu_allocator must be a bool")
        if self.gpu_allocator and not gpu_ids:
            raise ValueError("gpu_allocator requires at least one selected GPU id")
        if not isinstance(self.dcgm_profile, bool):
            raise TypeError("dcgm_profile must be a bool")
        dcgm_interval = self.dcgm_interval_s
        if (
            isinstance(dcgm_interval, bool)
            or not isinstance(dcgm_interval, (int, float))
            or not math.isfinite(float(dcgm_interval))
            or float(dcgm_interval) <= 0.0
        ):
            raise ValueError("dcgm_interval_s must be a positive finite number")
        dcgm_interval_ms = float(dcgm_interval) * 1000.0
        if dcgm_interval_ms < 100.0 or not math.isclose(
            dcgm_interval_ms, round(dcgm_interval_ms), rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError(
                "dcgm_interval_s must be a whole number of milliseconds >= 0.1 "
                "(DCGM profiling fields update at a 100 ms minimum period; a "
                "faster query only produces duplicate or blank rows)"
            )
        alignment_lag = self.dcgm_alignment_lag_ms
        if (
            isinstance(alignment_lag, bool)
            or not isinstance(alignment_lag, (int, float))
            or not math.isfinite(float(alignment_lag))
            or not 0.0 <= float(alignment_lag) <= 10_000.0
        ):
            raise ValueError(
                "dcgm_alignment_lag_ms must be a finite number in [0, 10000]"
            )
        if self.dcgm_profile and platform != "cuda":
            raise ValueError("dcgm_profile is only available on the cuda platform")
        if self.dcgm_profile and not gpu_ids:
            raise ValueError("dcgm_profile requires at least one selected GPU id")
        if not isinstance(self.gpu_process_accounting, bool):
            raise TypeError("gpu_process_accounting must be a bool")
        if self.gpu_process_accounting and not gpu_ids:
            raise ValueError(
                "gpu_process_accounting requires at least one selected GPU id"
            )
        robot_joints = _robot_joints(self.robot_joints)
        semantics = self.robot_power_semantics
        if semantics is not None and semantics not in ("electrical", "mechanical"):
            raise ValueError(
                "robot_power_semantics must be 'electrical' or 'mechanical'"
            )
        if bool(robot_joints) != (semantics is not None):
            raise ValueError(
                "robot_joints and robot_power_semantics must be provided together"
            )
        idle_baseline = self.idle_baseline_s
        if (
            isinstance(idle_baseline, bool)
            or not isinstance(idle_baseline, (int, float))
            or not math.isfinite(float(idle_baseline))
            or float(idle_baseline) < 0.0
        ):
            raise ValueError("idle_baseline_s must be a non-negative finite number")
        if not isinstance(self.cpu_rapl, bool):
            raise TypeError("cpu_rapl must be a bool")
        object.__setattr__(self, "output_dir", output_dir)
        object.__setattr__(self, "benchmark", benchmark)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "gpu_ids", gpu_ids)
        object.__setattr__(self, "sample_interval_s", float(interval))
        object.__setattr__(self, "metadata", _json_mapping(self.metadata, "metadata"))
        object.__setattr__(self, "platform", platform)
        object.__setattr__(self, "rails", rails)
        object.__setattr__(self, "cpu_perf_events", cpu_perf_events)
        object.__setattr__(self, "idle_baseline_s", float(idle_baseline))
        object.__setattr__(self, "dcgm_interval_s", float(dcgm_interval))
        object.__setattr__(self, "dcgm_alignment_lag_ms", float(alignment_lag))
        object.__setattr__(self, "robot_joints", robot_joints)


__all__ = ["ProfilerConfig"]
