"""Transport-neutral server-side stage records for synchronous policy requests."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import math
import time
from typing import Any
from uuid import uuid4

from ._compat import DATACLASS_SLOTS
from .config import _json_mapping, _non_empty_text


REMOTE_REQUEST_SCHEMA = "embodiedperf.remote_request.v1"
REMOTE_PROFILE_KEY = "_embodiedperf_profile"
REMOTE_CLOCK = "source_process_perf_counter_unaligned"
_MAX_REMOTE_STAGES = 100_000


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite non-negative number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} must be a finite non-negative number") from exc
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return result


def _integer(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{field} must be a string-keyed mapping")
    return value


def _sequence(value: object, field: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field} must be a sequence")
    return value


def normalize_remote_request(
    value: object,
    *,
    field: str = "remote request",
) -> dict[str, Any]:
    """Validate and normalize one unaligned remote request record."""

    record = _mapping(value, field)
    expected = {
        "schema",
        "source",
        "source_session_id",
        "request_id",
        "clock",
        "duration_ms",
        "stages",
        "metadata",
    }
    if set(record) != expected:
        raise ValueError(f"{field} fields must be {sorted(expected)}")
    if record.get("schema") != REMOTE_REQUEST_SCHEMA:
        raise ValueError(f"{field}.schema must be {REMOTE_REQUEST_SCHEMA!r}")
    if record.get("clock") != REMOTE_CLOCK:
        raise ValueError(f"{field}.clock must be {REMOTE_CLOCK!r}")

    duration_ms = _number(record.get("duration_ms"), f"{field}.duration_ms")
    raw_stages = _sequence(record.get("stages"), f"{field}.stages")
    if len(raw_stages) > _MAX_REMOTE_STAGES:
        raise ValueError(
            f"{field}.stages exceeds the {_MAX_REMOTE_STAGES} record safety limit"
        )
    stages: list[dict[str, Any]] = []
    expected_stage_fields = {
        "name",
        "kind",
        "start_ms",
        "end_ms",
        "duration_ms",
        "depth",
        "status",
    }
    for index, raw_stage in enumerate(raw_stages):
        stage_field = f"{field}.stages[{index}]"
        stage = _mapping(raw_stage, stage_field)
        if set(stage) != expected_stage_fields:
            raise ValueError(
                f"{stage_field} fields must be {sorted(expected_stage_fields)}"
            )
        start_ms = _number(stage.get("start_ms"), f"{stage_field}.start_ms")
        end_ms = _number(stage.get("end_ms"), f"{stage_field}.end_ms")
        stage_duration_ms = _number(
            stage.get("duration_ms"), f"{stage_field}.duration_ms"
        )
        if end_ms < start_ms or end_ms > duration_ms + 1e-6:
            raise ValueError(f"{stage_field} lies outside the remote request")
        if not math.isclose(
            stage_duration_ms,
            end_ms - start_ms,
            rel_tol=1e-9,
            abs_tol=1e-6,
        ):
            raise ValueError(f"{stage_field}.duration_ms does not match its boundaries")
        status = _non_empty_text(stage.get("status"), f"{stage_field}.status")
        if status not in {"ok", "error"}:
            raise ValueError(f"{stage_field}.status must be 'ok' or 'error'")
        stages.append(
            {
                "name": _non_empty_text(stage.get("name"), f"{stage_field}.name"),
                "kind": _non_empty_text(stage.get("kind"), f"{stage_field}.kind"),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": stage_duration_ms,
                "depth": _integer(stage.get("depth"), f"{stage_field}.depth"),
                "status": status,
            }
        )

    return {
        "schema": REMOTE_REQUEST_SCHEMA,
        "source": _non_empty_text(record.get("source"), f"{field}.source"),
        "source_session_id": _non_empty_text(
            record.get("source_session_id"), f"{field}.source_session_id"
        ),
        "request_id": _non_empty_text(record.get("request_id"), f"{field}.request_id"),
        "clock": REMOTE_CLOCK,
        "duration_ms": duration_ms,
        "stages": sorted(stages, key=lambda item: (item["start_ms"], -item["end_ms"])),
        "metadata": _json_mapping(
            _mapping(record.get("metadata"), f"{field}.metadata"),
            f"{field}.metadata",
        ),
    }


@dataclass(**DATACLASS_SLOTS)
class _OpenRemoteStage:
    token: str
    name: str
    kind: str
    start_ns: int
    depth: int


class RemoteStageRecorder:
    """Record stages on a policy server without depending on its transport."""

    def __init__(
        self,
        *,
        source: str,
        enabled: bool = True,
        synchronize: Callable[[], None] | None = None,
    ) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool")
        if synchronize is not None and not callable(synchronize):
            raise TypeError("synchronize must be callable when provided")
        self._source = _non_empty_text(source, "source")
        self._enabled = enabled
        self._synchronize = synchronize
        self._source_session_id = uuid4().hex
        self._request_id: str | None = None
        self._request_start_ns: int | None = None
        self._stack: list[_OpenRemoteStage] = []
        self._stages: list[dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def source_session_id(self) -> str:
        return self._source_session_id

    def begin_request(self) -> None:
        if not self._enabled:
            return
        if self._request_start_ns is not None:
            raise RuntimeError("a remote request is already active")
        self._request_id = uuid4().hex
        self._request_start_ns = time.perf_counter_ns()
        self._stack = []
        self._stages = []

    @contextmanager
    def stage(
        self,
        name: str,
        *,
        kind: str,
        synchronize: bool = False,
    ) -> Iterator[None]:
        if not self._enabled:
            yield
            return
        if not isinstance(synchronize, bool):
            raise TypeError("synchronize must be a bool")
        if self._request_start_ns is None:
            raise RuntimeError("remote stage requires an active request")
        if len(self._stages) + len(self._stack) >= _MAX_REMOTE_STAGES:
            raise RuntimeError(
                f"remote request exceeded the {_MAX_REMOTE_STAGES} stage safety limit"
            )
        if synchronize and self._synchronize is not None:
            self._synchronize()
        stage = _OpenRemoteStage(
            token=uuid4().hex,
            name=_non_empty_text(name, "stage name"),
            kind=_non_empty_text(kind, "stage kind"),
            start_ns=time.perf_counter_ns(),
            depth=len(self._stack),
        )
        self._stack.append(stage)
        status = "ok"
        try:
            yield
        except BaseException:
            status = "error"
            raise
        finally:
            if synchronize and self._synchronize is not None:
                self._synchronize()
            end_ns = time.perf_counter_ns()
            if not self._stack or self._stack[-1].token != stage.token:
                self.abort_request()
                raise RuntimeError(
                    "remote stage contexts must close in last-in-first-out order"
                )
            self._stack.pop()
            request_start_ns = self._request_start_ns
            if request_start_ns is None:
                raise RuntimeError("remote request ended unexpectedly")
            self._stages.append(
                {
                    "name": stage.name,
                    "kind": stage.kind,
                    "start_ms": (stage.start_ns - request_start_ns) / 1_000_000.0,
                    "end_ms": (end_ns - request_start_ns) / 1_000_000.0,
                    "duration_ms": (end_ns - stage.start_ns) / 1_000_000.0,
                    "depth": stage.depth,
                    "status": status,
                }
            )

    def finish_request(
        self,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not self._enabled:
            return None
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping when provided")
        if self._request_start_ns is None or self._request_id is None:
            raise RuntimeError("no remote request is active")
        if self._stack:
            raise RuntimeError(
                "cannot finish a remote request while a stage is still open"
            )
        end_ns = time.perf_counter_ns()
        record = {
            "schema": REMOTE_REQUEST_SCHEMA,
            "source": self._source,
            "source_session_id": self._source_session_id,
            "request_id": self._request_id,
            "clock": REMOTE_CLOCK,
            "duration_ms": (end_ns - self._request_start_ns) / 1_000_000.0,
            "stages": sorted(
                self._stages, key=lambda item: (item["start_ms"], -item["end_ms"])
            ),
            "metadata": dict(metadata) if metadata is not None else {},
        }
        normalized = normalize_remote_request(record)
        self._request_id = None
        self._request_start_ns = None
        self._stack = []
        self._stages = []
        return normalized

    def abort_request(self) -> None:
        self._request_id = None
        self._request_start_ns = None
        self._stack = []
        self._stages = []


__all__ = [
    "REMOTE_CLOCK",
    "REMOTE_PROFILE_KEY",
    "REMOTE_REQUEST_SCHEMA",
    "RemoteStageRecorder",
    "normalize_remote_request",
]
