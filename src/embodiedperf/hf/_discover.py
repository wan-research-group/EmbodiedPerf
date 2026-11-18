"""Target-process and telemetry-source discovery for the hf sampler.

Rail discovery mirrors the label semantics of the main profiler's Jetson
collector (`embodiedperf._resources_jetson`): INA3221 channels are matched
via ``in<N>_label`` (``NC`` and duplicate labels dropped) and read as a
voltage x current file pair; INA238 exposes ``power1_input`` microwatts
directly and carries the NVIDIA-documented name ``VIN``. Every source is
optional: what is absent on this host is simply not configured, and the
session metadata records what was found.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

_LABEL_RE = re.compile(r"^in(\d+)_label$")


@dataclass
class RailSpec:
    name: str
    kind: str  # "vi" | "uw"
    files: tuple[str, ...]
    read_cost_us: dict[str, float] = field(default_factory=dict)

    def cli_spec(self) -> str:
        return ":".join([self.name, self.kind, *self.files])


@dataclass
class Sources:
    gr3d: str | None = None
    devfreq: str | None = None
    rails: list[RailSpec] = field(default_factory=list)
    cpufreq: list[tuple[int, str]] = field(default_factory=list)
    thermal: list[tuple[str, str]] = field(default_factory=list)

    def to_meta(self) -> dict:
        return {
            "gr3d": self.gr3d,
            "devfreq": self.devfreq,
            "rails": [
                {
                    "name": r.name,
                    "kind": r.kind,
                    "files": list(r.files),
                    "read_cost_us": r.read_cost_us,
                }
                for r in self.rails
            ],
            "cpufreq_cpus": [cpu for cpu, _ in self.cpufreq],
            "thermal": [name for name, _ in self.thermal],
        }


def find_pids(
    pattern: str,
    *,
    proc_root: str | Path = "/proc",
    include_children: bool = True,
    exclude: tuple[int, ...] = (),
) -> list[int]:
    """PIDs whose cmdline matches ``pattern`` (regex, argv joined by spaces)."""
    proc = Path(proc_root)
    regex = re.compile(pattern)
    excluded = set(exclude) | {os.getpid()}
    matched: set[int] = set()
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in excluded:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        text = cmdline.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        if text and regex.search(text):
            matched.add(pid)
    if matched and include_children:
        matched |= _children_of(matched, proc)
    return sorted(matched)


def _children_of(parents: set[int], proc: Path) -> set[int]:
    children: set[int] = set()
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in parents:
            continue
        try:
            stat = (entry / "stat").read_text(encoding="ascii", errors="replace")
        except OSError:
            continue
        # ppid is field 4; field 2 (comm) may contain spaces, so split after
        # the closing paren.
        rparen = stat.rfind(")")
        fields = stat[rparen + 1 :].split()
        if len(fields) >= 2 and fields[1].isdigit() and int(fields[1]) in parents:
            children.add(pid)
    return children


def _measure_read_cost_us(path: Path, *, rounds: int = 5) -> float:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return float("nan")
    try:
        best = float("inf")
        for _ in range(rounds):
            t0 = time.perf_counter_ns()
            os.pread(fd, 64, 0)
            best = min(best, (time.perf_counter_ns() - t0) / 1000.0)
        return best
    except OSError:
        return float("nan")
    finally:
        os.close(fd)


def _discover_rails(hwmon_root: Path) -> list[RailSpec]:
    rails: list[RailSpec] = []
    seen: dict[str, int] = {}
    duplicates: set[str] = set()
    if not hwmon_root.is_dir():
        return rails
    for hwmon in sorted(hwmon_root.glob("hwmon*")):
        try:
            chip = (hwmon / "name").read_text(encoding="ascii").strip()
        except OSError:
            continue
        if "ina3221" in chip:
            for label_path in sorted(hwmon.glob("in*_label")):
                match = _LABEL_RE.match(label_path.name)
                if match is None:
                    continue
                index = match.group(1)
                voltage = hwmon / f"in{index}_input"
                current = hwmon / f"curr{index}_input"
                try:
                    label = label_path.read_text(encoding="ascii").strip()
                except OSError:
                    continue
                if label == "NC" or not voltage.is_file() or not current.is_file():
                    continue
                rails.append(RailSpec(label, "vi", (str(voltage), str(current))))
                seen[label] = seen.get(label, 0) + 1
        elif "ina238" in chip:
            power = hwmon / "power1_input"
            if power.is_file():
                rails.append(RailSpec("VIN", "uw", (str(power),)))
                seen["VIN"] = seen.get("VIN", 0) + 1
    duplicates = {name for name, count in seen.items() if count > 1}
    rails = [r for r in rails if r.name not in duplicates]
    for rail in rails:
        for f in rail.files:
            rail.read_cost_us[Path(f).name] = _measure_read_cost_us(Path(f))
    return rails


_GR3D_CANDIDATES = (
    "devices/platform/*.gpu/load",
    "devices/gpu.?/load",
)


def discover_sources(*, sys_root: str | Path = "/sys") -> Sources:
    sys_path = Path(sys_root)
    sources = Sources()

    for pattern in _GR3D_CANDIDATES:
        hits = sorted(sys_path.glob(pattern))
        if hits:
            sources.gr3d = str(hits[0])
            break

    devfreq_root = sys_path / "class" / "devfreq"
    if devfreq_root.is_dir():
        for entry in sorted(devfreq_root.iterdir()):
            if "gpu" in entry.name:
                cur = entry / "cur_freq"
                if cur.is_file():
                    sources.devfreq = str(cur)
                    break

    sources.rails = _discover_rails(sys_path / "class" / "hwmon")

    cpu_root = sys_path / "devices" / "system" / "cpu"
    for entry in sorted(cpu_root.glob("cpu[0-9]*")):
        cur = entry / "cpufreq" / "scaling_cur_freq"
        if cur.is_file():
            sources.cpufreq.append((int(entry.name[3:]), str(cur)))
    sources.cpufreq.sort()

    thermal_root = sys_path / "class" / "thermal"
    if thermal_root.is_dir():
        for entry in sorted(thermal_root.glob("thermal_zone*")):
            temp = entry / "temp"
            type_path = entry / "type"
            if temp.is_file() and type_path.is_file():
                try:
                    name = type_path.read_text(encoding="ascii").strip() or entry.name
                except OSError:
                    continue
                sources.thermal.append((name.replace(":", "_"), str(temp)))

    return sources
