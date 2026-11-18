"""Tick-marker shim for workloads profiled by ``embodiedperf.hf``.

A deployment loop imports this module, creates one :class:`TickMarks`, and
calls :meth:`TickMarks.mark` at phase boundaries. Marks go into a
preallocated array (roughly a microsecond per call, no allocation on the
hot path) and are saved as ``<out>.npy`` (``uint64 [n, 3]`` columns
``seq, phase, t_ns``) plus a ``*_phases.json`` sidecar naming the phases.
Timestamps are ``time.perf_counter_ns`` — CLOCK_MONOTONIC on Linux, the
same domain the native sampler records.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np


class TickMarks:
    """Preallocated (seq, phase, t_ns) recorder with explicit save."""

    def __init__(
        self,
        out_path: str | Path,
        phases: Sequence[str],
        *,
        capacity: int = 1_000_000,
    ) -> None:
        if not phases:
            raise ValueError("at least one phase name is required")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._path = Path(out_path)
        self._phases = tuple(str(p) for p in phases)
        self._data = np.empty((capacity, 3), dtype=np.uint64)
        self._n = 0
        self._overflowed = 0
        self._saved = False

    @property
    def phases(self) -> tuple[str, ...]:
        return self._phases

    @property
    def count(self) -> int:
        return self._n

    @property
    def overflowed(self) -> int:
        return self._overflowed

    def phase_id(self, name: str) -> int:
        return self._phases.index(name)

    def mark(self, seq: int, phase: int) -> None:
        """Record one mark; drops (and counts) marks past capacity."""
        n = self._n
        if n >= self._data.shape[0]:
            self._overflowed += 1
            return
        row = self._data[n]
        row[0] = seq
        row[1] = phase
        row[2] = time.perf_counter_ns()
        self._n = n + 1

    def save(self) -> Path:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self._path, self._data[: self._n])
        sidecar = self._sidecar_path()
        sidecar.write_text(
            json.dumps(
                {
                    "phases": list(self._phases),
                    "count": self._n,
                    "overflowed": self._overflowed,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self._saved = True
        return self._path if self._path.suffix == ".npy" else self._path.with_suffix(".npy")

    def _sidecar_path(self) -> Path:
        base = self._path if self._path.suffix == ".npy" else self._path.with_suffix(".npy")
        return base.with_name(base.stem + "_phases.json")

    def __enter__(self) -> "TickMarks":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if not self._saved:
            self.save()


def load_marks(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Load a marks file; returns (uint64 [n,3] array, phase names)."""
    base = Path(path)
    if base.suffix != ".npy":
        base = base.with_suffix(".npy")
    data = np.load(base)
    sidecar = base.with_name(base.stem + "_phases.json")
    phases = json.loads(sidecar.read_text(encoding="utf-8"))["phases"]
    return data, list(phases)
