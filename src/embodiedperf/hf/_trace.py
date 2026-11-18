"""Reader for hf_sampler trace files.

A trace is one JSON header line followed by packed little-endian records
(layouts documented in ``native/hf_sampler.c``). The reader walks record
boundaries once in Python, groups runs of identically-shaped records, and
parses each run with a packed structured dtype via ``np.frombuffer`` — so
minute-scale 1 kHz traces load in well under a second. A truncated trailing
record (sampler killed mid-write) is tolerated and flagged.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TYPE_FAST = 1
TYPE_SLOW = 2
TYPE_TASKTABLE = 3
FAST_FLAG_CPU = 0x01
FAST_FLAG_TASKS = 0x02
ABSENT_U32 = 0xFFFFFFFF
ABSENT_U64 = 0xFFFFFFFFFFFFFFFF

_FAST_BASE = 14  # type u8, flags u8, t u64, dur u32
_TASK_ENTRY = 22  # slot u16, exec u64, delay u64, nsw u32
_TT_ENTRY = 27  # slot u16, tgid u32, tid u32, kind u8, comm[16]


@dataclass
class TaskInfo:
    slot: int
    tgid: int
    tid: int
    kind: int  # 0 process main thread, 1 thread, 2 sampler-self
    comm: str


@dataclass
class HFTrace:
    header: dict
    path: Path
    truncated: bool
    # fast lane
    fast_t_ns: np.ndarray
    fast_dur_us: np.ndarray
    fast_flags: np.ndarray
    cpu_rows: np.ndarray  # indices into fast_* rows carrying a cpu block
    cpu_run_ns: np.ndarray  # (len(cpu_rows), ncpu)
    cpu_wait_ns: np.ndarray
    gr3d: np.ndarray  # uint32, ABSENT_U32 when unavailable
    task_rec: np.ndarray  # fast-record index per task entry
    task_slot: np.ndarray
    task_exec_ns: np.ndarray
    task_delay_ns: np.ndarray
    task_nswitch: np.ndarray
    # slow lane
    slow_t_ns: np.ndarray
    slow_dur_us: np.ndarray
    rails: dict[str, dict[str, np.ndarray]]  # name -> {"mv","ma"} or {"uw"}
    rss_bytes: np.ndarray  # (nslow, ntargets)
    cpufreq_khz: np.ndarray  # (nslow, ncpufreq)
    thermal_mc: np.ndarray  # (nslow, nthermal)
    devfreq_hz: np.ndarray | None
    # task identity
    tables: list[tuple[int, dict[int, TaskInfo]]] = field(default_factory=list)

    @property
    def slots(self) -> dict[int, TaskInfo]:
        """slot -> latest identity; slots are never reused by the sampler."""
        merged: dict[int, TaskInfo] = {}
        for _, entries in self.tables:
            merged.update(entries)
        return merged

    def task_series(self) -> dict[int, dict[str, np.ndarray]]:
        """Per-slot arrays: t_ns, exec_ns, delay_ns, nswitch (time-ordered)."""
        order = np.lexsort((self.task_rec, self.task_slot))
        slot_sorted = self.task_slot[order]
        boundaries = np.flatnonzero(np.diff(slot_sorted)) + 1
        result: dict[int, dict[str, np.ndarray]] = {}
        for chunk in np.split(order, boundaries):
            if chunk.size == 0:
                continue
            slot = int(self.task_slot[chunk[0]])
            recs = self.task_rec[chunk]
            result[slot] = {
                "t_ns": self.fast_t_ns[recs],
                "exec_ns": self.task_exec_ns[chunk],
                "delay_ns": self.task_delay_ns[chunk],
                "nswitch": self.task_nswitch[chunk],
            }
        return result


def _fast_dtype(ncpu: int, flags: int, ntask: int) -> np.dtype:
    names = ["flags", "t", "dur"]
    formats: list[object] = ["u1", "<u8", "<u4"]
    offsets = [1, 2, 10]
    off = _FAST_BASE
    if flags & FAST_FLAG_CPU:
        names.append("cpu")
        formats.append(("<u8", (ncpu, 2)))
        offsets.append(off)
        off += ncpu * 16
    names.append("gr3d")
    formats.append("<u4")
    offsets.append(off)
    off += 4
    if flags & FAST_FLAG_TASKS:
        off += 2  # ntask u16 (validated during the walk)
        if ntask:
            task_dt = np.dtype(
                {
                    "names": ["slot", "exec", "delay", "nsw"],
                    "formats": ["<u2", "<u8", "<u8", "<u4"],
                    "offsets": [0, 2, 10, 18],
                    "itemsize": _TASK_ENTRY,
                }
            )
            names.append("tasks")
            formats.append((task_dt, (ntask,)))
            offsets.append(off)
            off += ntask * _TASK_ENTRY
    return np.dtype(
        {"names": names, "formats": formats, "offsets": offsets, "itemsize": off}
    )


def _fast_size(ncpu: int, flags: int, ntask: int) -> int:
    size = _FAST_BASE + 4
    if flags & FAST_FLAG_CPU:
        size += ncpu * 16
    if flags & FAST_FLAG_TASKS:
        size += 2 + ntask * _TASK_ENTRY
    return size


def _slow_dtype(header: dict) -> np.dtype:
    names = ["t", "dur"]
    formats: list[object] = ["<u8", "<u4"]
    offsets = [1, 9]
    off = 13
    for i, rail in enumerate(header.get("rails", [])):
        if rail["kind"] == "vi":
            names += [f"rail{i}_mv", f"rail{i}_ma"]
            formats += ["<u4", "<u4"]
            offsets += [off, off + 4]
        else:
            names.append(f"rail{i}_uw")
            formats.append("<u8")
            offsets.append(off)
        off += 8
    ntarget = len(header.get("targets", []))
    if ntarget:
        names.append("rss")
        formats.append(("<u8", (ntarget,)))
        offsets.append(off)
        off += 8 * ntarget
    ncf = len(header.get("cpufreq_cpus", []))
    if ncf:
        names.append("cpufreq")
        formats.append(("<u4", (ncf,)))
        offsets.append(off)
        off += 4 * ncf
    nth = len(header.get("thermal", []))
    if nth:
        names.append("thermal")
        formats.append(("<i4", (nth,)))
        offsets.append(off)
        off += 4 * nth
    if header.get("devfreq"):
        names.append("devfreq")
        formats.append("<u8")
        offsets.append(off)
        off += 8
    return np.dtype(
        {"names": names, "formats": formats, "offsets": offsets, "itemsize": off}
    )


def read_trace(path: str | Path) -> HFTrace:
    path = Path(path)
    blob = path.read_bytes()
    newline = blob.find(b"\n")
    if newline < 0:
        raise ValueError(f"{path}: no header line")
    header = json.loads(blob[:newline].decode("utf-8"))
    if header.get("magic") != "EPHF":
        raise ValueError(f"{path}: not an EPHF trace")
    if header.get("version") != 1:
        raise ValueError(f"{path}: unsupported trace version {header.get('version')}")
    ncpu = int(header["ncpu"])
    data = memoryview(blob)[newline + 1 :]
    n = len(data)
    slow_dt = _slow_dtype(header)
    slow_size = slow_dt.itemsize

    # ---- pass 1: walk record boundaries, group runs of identical shape
    fast_runs: list[tuple[int, int, int, int]] = []  # offset, count, flags, ntask
    slow_runs: list[tuple[int, int]] = []  # offset, count
    tables: list[tuple[int, dict[int, TaskInfo]]] = []
    truncated = False
    off = 0
    u16 = struct.Struct("<H")
    tt_head = struct.Struct("<BQH")
    tt_entry = struct.Struct("<HIIB16s")
    while off < n:
        rtype = data[off]
        if rtype == TYPE_FAST:
            if off + _FAST_BASE + 4 > n:
                truncated = True
                break
            flags = data[off + 1]
            probe = _FAST_BASE + (ncpu * 16 if flags & FAST_FLAG_CPU else 0) + 4
            ntask = 0
            if flags & FAST_FLAG_TASKS:
                if off + probe + 2 > n:
                    truncated = True
                    break
                ntask = u16.unpack_from(data, off + probe)[0]
            size = _fast_size(ncpu, flags, ntask)
            if off + size > n:
                truncated = True
                break
            key = (flags, ntask)
            if fast_runs and fast_runs[-1][2:] == key and fast_runs[-1][0] + fast_runs[-1][1] * size == off:
                fast_runs[-1] = (fast_runs[-1][0], fast_runs[-1][1] + 1, flags, ntask)
            else:
                fast_runs.append((off, 1, flags, ntask))
            off += size
        elif rtype == TYPE_SLOW:
            if off + slow_size > n:
                truncated = True
                break
            if slow_runs and slow_runs[-1][0] + slow_runs[-1][1] * slow_size == off:
                slow_runs[-1] = (slow_runs[-1][0], slow_runs[-1][1] + 1)
            else:
                slow_runs.append((off, 1))
            off += slow_size
        elif rtype == TYPE_TASKTABLE:
            if off + tt_head.size > n:
                truncated = True
                break
            _, t_ns, count = tt_head.unpack_from(data, off)
            size = tt_head.size + count * _TT_ENTRY
            if off + size > n:
                truncated = True
                break
            entries: dict[int, TaskInfo] = {}
            for i in range(count):
                slot, tgid, tid, kind, comm = tt_entry.unpack_from(
                    data, off + tt_head.size + i * _TT_ENTRY
                )
                entries[slot] = TaskInfo(
                    slot, tgid, tid, kind, comm.split(b"\x00")[0].decode("utf-8", "replace")
                )
            tables.append((t_ns, entries))
            off += size
        else:
            raise ValueError(f"{path}: unknown record type {rtype} at offset {off}")

    # ---- pass 2: bulk-parse runs
    fast_parts = []
    for run_off, count, flags, ntask in fast_runs:
        dt = _fast_dtype(ncpu, flags, ntask)
        fast_parts.append(
            (np.frombuffer(data, dtype=dt, count=count, offset=run_off), flags, ntask)
        )

    nfast = sum(len(part) for part, _, _ in fast_parts)
    fast_t = np.empty(nfast, dtype=np.uint64)
    fast_dur = np.empty(nfast, dtype=np.uint32)
    fast_flags_arr = np.empty(nfast, dtype=np.uint8)
    gr3d = np.full(nfast, ABSENT_U32, dtype=np.uint32)
    cpu_rows_list = []
    cpu_run_list = []
    cpu_wait_list = []
    task_cols: dict[str, list[np.ndarray]] = {
        "rec": [], "slot": [], "exec": [], "delay": [], "nsw": []
    }
    row = 0
    for part, flags, ntask in fast_parts:
        count = len(part)
        rows = np.arange(row, row + count)
        fast_t[rows] = part["t"]
        fast_dur[rows] = part["dur"]
        fast_flags_arr[rows] = part["flags"]
        gr3d[rows] = part["gr3d"]
        if flags & FAST_FLAG_CPU:
            cpu_rows_list.append(rows)
            cpu_run_list.append(np.ascontiguousarray(part["cpu"][:, :, 0]))
            cpu_wait_list.append(np.ascontiguousarray(part["cpu"][:, :, 1]))
        if flags & FAST_FLAG_TASKS and ntask:
            tasks = part["tasks"]
            task_cols["rec"].append(np.repeat(rows, ntask))
            task_cols["slot"].append(tasks["slot"].ravel())
            task_cols["exec"].append(tasks["exec"].ravel())
            task_cols["delay"].append(tasks["delay"].ravel())
            task_cols["nsw"].append(tasks["nsw"].ravel())
        row += count

    def _cat(parts: list[np.ndarray], dtype: object) -> np.ndarray:
        if not parts:
            return np.empty(0, dtype=dtype)
        return np.concatenate(parts)

    slow_parts = [
        np.frombuffer(data, dtype=slow_dt, count=count, offset=run_off)
        for run_off, count in slow_runs
    ]
    slow = (
        np.concatenate(slow_parts)
        if slow_parts
        else np.empty(0, dtype=slow_dt)
    )

    rails: dict[str, dict[str, np.ndarray]] = {}
    for i, rail in enumerate(header.get("rails", [])):
        if rail["kind"] == "vi":
            rails[rail["name"]] = {
                "mv": slow[f"rail{i}_mv"],
                "ma": slow[f"rail{i}_ma"],
            }
        else:
            rails[rail["name"]] = {"uw": slow[f"rail{i}_uw"]}

    ntarget = len(header.get("targets", []))
    ncf = len(header.get("cpufreq_cpus", []))
    nth = len(header.get("thermal", []))
    empty2 = lambda cols, dt: np.empty((len(slow), cols), dtype=dt)  # noqa: E731

    return HFTrace(
        header=header,
        path=path,
        truncated=truncated,
        fast_t_ns=fast_t,
        fast_dur_us=fast_dur,
        fast_flags=fast_flags_arr,
        cpu_rows=_cat(cpu_rows_list, np.int64),
        cpu_run_ns=(
            np.concatenate(cpu_run_list)
            if cpu_run_list
            else np.empty((0, ncpu), dtype=np.uint64)
        ),
        cpu_wait_ns=(
            np.concatenate(cpu_wait_list)
            if cpu_wait_list
            else np.empty((0, ncpu), dtype=np.uint64)
        ),
        gr3d=gr3d,
        task_rec=_cat(task_cols["rec"], np.int64),
        task_slot=_cat(task_cols["slot"], np.uint16),
        task_exec_ns=_cat(task_cols["exec"], np.uint64),
        task_delay_ns=_cat(task_cols["delay"], np.uint64),
        task_nswitch=_cat(task_cols["nsw"], np.uint32),
        slow_t_ns=slow["t"].copy() if len(slow) else np.empty(0, dtype=np.uint64),
        slow_dur_us=slow["dur"].copy() if len(slow) else np.empty(0, dtype=np.uint32),
        rails=rails,
        rss_bytes=slow["rss"] if ntarget and len(slow) else empty2(ntarget, np.uint64),
        cpufreq_khz=(
            slow["cpufreq"] if ncf and len(slow) else empty2(ncf, np.uint32)
        ),
        thermal_mc=(
            slow["thermal"] if nth and len(slow) else empty2(nth, np.int32)
        ),
        devfreq_hz=slow["devfreq"] if header.get("devfreq") and len(slow) else None,
        tables=tables,
    )
