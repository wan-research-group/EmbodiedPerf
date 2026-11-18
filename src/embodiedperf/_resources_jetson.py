"""Tegra board telemetry collectors: named power rails and iGPU load.

Jetson-family boards expose power per named rail via hwmon — 3-channel
INA3221 monitors on the module (voltage x current per labeled channel) and,
on the Thor devkit, a 1-channel INA238 on the carrier board whose
``power1_input`` is the true board input power (exposed here under the
NVIDIA-documented name ``VIN``; the kernel driver publishes no label).
Rail labels are explicit fail-closed configuration: summed rail energy
means exactly "these named rails", never "the GPU alone".

iGPU load prefers the sysfs load node (0-1000 permille; Orin and earlier)
and falls back to NVML utilization where no such node exists (Thor's
OpenRM stack). These collectors are composed into ``ResourceMonitor``
whenever rails are configured.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
from typing import Any

from ._resources import ResourceCollectionError


_DEFAULT_HWMON_ROOT = Path("/sys/class/hwmon")
# iGPU discovery follows jetson_stats: scan /sys/class/devfreq for a node
# whose name marks the integrated GPU (17000000.ga10b on JetPack 5 Orin,
# 17000000.gpu on JetPack 6+, gpu-gpc-0 on Thor) and read
# <node>/device/load. The fixed legacy paths cover pre-Orin Tegra. Every
# sysfs source uses the same 0-1000 permille scale.
_DEVFREQ_ROOT = Path("/sys/class/devfreq")
_IGPU_DEVFREQ_KEYS = ("gpu", "gv11b", "gp10b", "ga10b", "gb10b")
_GR3D_LOAD_CANDIDATES: tuple[Path, ...] = (
    Path("/sys/devices/platform/gpu.0/load"),
    Path("/sys/devices/gpu.0/load"),
)
_LABEL_RE = re.compile(r"^in(\d+)_label$")
_INA238_LABEL = "VIN"


def _discover_rails(
    hwmon_root: Path,
) -> tuple[dict[str, tuple[str, tuple[Path, ...]]], set[str]]:
    """Map rail labels to tagged sysfs readers.

    Tags: ``"vi"`` = INA3221 channel read as (bus mV file, mA file);
    ``"uw"`` = INA238 direct microwatt file. "NC" marks a not-connected
    INA3221 channel (both present on the AGX Orin devkit's second monitor)
    and is skipped. Duplicate labels are dropped from the usable map and
    reported so selection can fail closed on ambiguity.
    """

    channels: dict[str, tuple[str, tuple[Path, ...]]] = {}
    duplicates: set[str] = set()
    if not hwmon_root.is_dir():
        return channels, duplicates

    def _claim(label: str, reader: tuple[str, tuple[Path, ...]]) -> None:
        if label in channels:
            duplicates.add(label)
        channels[label] = reader

    for hwmon_path in sorted(hwmon_root.glob("hwmon*")):
        name_path = hwmon_path / "name"
        try:
            chip = name_path.read_text(encoding="ascii").lower()
        except OSError:
            continue
        if "ina3221" in chip:
            for label_path in sorted(hwmon_path.glob("in*_label")):
                match = _LABEL_RE.match(label_path.name)
                if match is None:
                    continue
                index = int(match.group(1))
                voltage_path = hwmon_path / f"in{index}_input"
                current_path = hwmon_path / f"curr{index}_input"
                if not (voltage_path.is_file() and current_path.is_file()):
                    continue
                try:
                    label = label_path.read_text(encoding="ascii").strip()
                except OSError:
                    continue
                if label == "NC":
                    continue
                _claim(label, ("vi", (voltage_path, current_path)))
        elif "ina238" in chip:
            power_path = hwmon_path / "power1_input"
            if power_path.is_file():
                _claim(_INA238_LABEL, ("uw", (power_path,)))
    for label in duplicates:
        del channels[label]
    return channels, duplicates


class _RailCollector:
    def __init__(self, rails: Sequence[str], hwmon_root: Path) -> None:
        available, duplicates = _discover_rails(hwmon_root)
        ambiguous = [rail for rail in rails if rail in duplicates]
        if ambiguous:
            raise ResourceCollectionError(
                f"ambiguous duplicate rail label(s): {sorted(ambiguous)}"
            )
        missing = [rail for rail in rails if rail not in available]
        if missing:
            raise ResourceCollectionError(
                f"power rail label(s) not found: {missing}; "
                f"discovered: {sorted(available)}"
            )
        self._selected = {rail: available[rail] for rail in rails}

    def sample(self) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for rail, (kind, paths) in self._selected.items():
            try:
                if kind == "vi":
                    millivolts = float(paths[0].read_text(encoding="ascii").strip())
                    milliamps = float(paths[1].read_text(encoding="ascii").strip())
                    power_w = millivolts * milliamps / 1_000_000.0
                else:
                    microwatts = float(paths[0].read_text(encoding="ascii").strip())
                    power_w = microwatts / 1_000_000.0
            except (OSError, ValueError) as exc:
                raise ResourceCollectionError(
                    f"power rail {rail!r} became unreadable"
                ) from exc
            if power_w < 0.0:
                raise ResourceCollectionError(
                    f"power rail {rail!r} reported negative power"
                )
            result[rail] = {"power_w": power_w}
        return result


class _Gr3dCollector:
    """Optional GR3D load; presence is decided once at startup and then fixed."""

    def __init__(self, load_path: Path) -> None:
        self._path: Path | None = None
        try:
            value = float(load_path.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            return
        if 0.0 <= value <= 1000.0:
            self._path = load_path

    @property
    def active(self) -> bool:
        return self._path is not None

    def sample(self) -> float | None:
        if self._path is None:
            return None
        try:
            value = float(self._path.read_text(encoding="ascii").strip())
        except (OSError, ValueError) as exc:
            raise ResourceCollectionError("GR3D load became unreadable") from exc
        if not 0.0 <= value <= 1000.0:
            raise ResourceCollectionError("GR3D load reported an invalid value")
        return value / 10.0


class _NvmlLoadCollector:
    """iGPU load via NVML utilization; Thor exposes no sysfs load node.

    Probed once at startup and inert on failure. NVML shutdown is left to
    sampler-child process exit so a probe-established handle never races a
    concurrent NVML user in the same process.
    """

    def __init__(self) -> None:
        self._module: Any | None = None
        self._handle: Any | None = None
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            value = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception:
            return
        if 0.0 <= value <= 100.0:
            self._module = pynvml
            self._handle = handle

    @property
    def active(self) -> bool:
        return self._module is not None

    def sample(self) -> float | None:
        if self._module is None:
            return None
        try:
            value = float(
                self._module.nvmlDeviceGetUtilizationRates(self._handle).gpu
            )
        except Exception as exc:
            raise ResourceCollectionError(
                "iGPU NVML utilization became unreadable"
            ) from exc
        if not 0.0 <= value <= 100.0:
            raise ResourceCollectionError(
                "iGPU NVML utilization reported an invalid value"
            )
        return value


def build_rail_collector(
    rails: Sequence[str], hwmon_root: str | Path | None
) -> _RailCollector:
    root = _DEFAULT_HWMON_ROOT if hwmon_root is None else Path(hwmon_root)
    return _RailCollector(tuple(rails), root)


def _gr3d_candidates() -> tuple[Path, ...]:
    devfreq: list[Path] = []
    try:
        nodes = sorted(_DEVFREQ_ROOT.iterdir())
    except OSError:
        nodes = []
    for node in nodes:
        name = node.name.lower()
        if any(key in name for key in _IGPU_DEVFREQ_KEYS):
            devfreq.append(node / "device" / "load")
    return tuple(devfreq) + _GR3D_LOAD_CANDIDATES


def build_gr3d_collector(
    load_path: str | Path | None,
) -> _Gr3dCollector | _NvmlLoadCollector:
    if load_path is not None:
        return _Gr3dCollector(Path(load_path))
    candidates = _gr3d_candidates()
    collector = _Gr3dCollector(candidates[0])
    for candidate in candidates[1:]:
        if collector.active:
            return collector
        collector = _Gr3dCollector(candidate)
    if collector.active:
        return collector
    nvml = _NvmlLoadCollector()
    return nvml if nvml.active else collector


__all__ = ["build_gr3d_collector", "build_rail_collector"]
