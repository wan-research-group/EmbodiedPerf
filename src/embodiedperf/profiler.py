"""Small public profiling API; benchmark-specific code only marks real boundaries."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
from uuid import uuid4

from . import _resources
from ._compat import DATACLASS_SLOTS
from ._provenance import collect_system_fingerprint
from ._resources import (
    _PerCpuStatCollector,
    _summarize_robot,
    summarize_percpu,
    summarize_resources,
)
from ._resources_perf import (
    ResourceCollectionError,
    _PerfEventCollector,
    _UncoreImcCollector,
)
from ._sampler import ChildSampler, InProcessSampler, InprocTierMonitor
from .config import ProfilerConfig, _json_mapping, _non_empty_text
from .hardware import window_energy
from .remote import normalize_remote_request


TRACE_SCHEMA_V1 = "embodiedperf.episode.v1"
TRACE_SCHEMA = "embodiedperf.episode.v2"
IDLE_END_SCHEMA = "embodiedperf.idle-end.v1"
SAMPLER_SCHEDULER = "absolute_deadline_bounded_skip_v1"
_MAX_CAUSAL_RECORDS = 100_000


def _make_sampler_backend(config: ProfilerConfig) -> Any:
    """Build the out-of-process sampling backend (patchable test seam)."""

    return ChildSampler(
        {
            "root_pid": os.getpid(),
            "platform": config.platform,
            "gpu_ids": list(config.gpu_ids),
            "rails": list(config.rails),
            "cpu_rapl": config.cpu_rapl,
            "dcgm_profile": config.dcgm_profile,
            "dcgm_interval_s": config.dcgm_interval_s,
            "dcgm_alignment_lag_ms": config.dcgm_alignment_lag_ms,
            "gpu_process_accounting": config.gpu_process_accounting,
            "gpu_energy_counter": config.gpu_energy_counter,
            "interval_s": config.sample_interval_s,
            "max_samples": _resources._MAX_RESOURCE_SAMPLES_PER_EPISODE,
        }
    )


@dataclass(**DATACLASS_SLOTS)
class _OpenStage:
    token: str
    name: str
    kind: str
    start_ns: int
    depth: int
    synchronized: bool


class Episode:
    """One active episode and its benchmark-visible semantic stage markers."""

    def __init__(
        self,
        profiler: "Profiler",
        *,
        name: str,
        metadata: Mapping[str, Any],
    ) -> None:
        self._profiler = profiler
        self._name = _non_empty_text(name, "episode name")
        self._metadata = _json_mapping(metadata, "episode metadata")
        self._ordinal: int | None = None
        self._episode_id = uuid4().hex
        self._start_ns: int | None = None
        self._backend_started = False
        self._tier_started = False
        self._perf_begin: dict[str, Any] | None = None
        self._imc_begin: dict[str, Any] | None = None
        self._stage_stack: list[_OpenStage] = []
        self._stages: list[dict[str, Any]] = []
        self._remote_requests: list[dict[str, Any]] = []
        self._remote_request_ids: set[tuple[str, str]] = set()
        self._remote_stage_count = 0
        self._observations: dict[str, dict[str, Any]] = {}
        self._percpu_begin: tuple[list[float], list[float]] | None = None
        self._executed_count = 0
        self._module_totals: dict[str, list[int]] = {}
        self._finished = False
        self._closed = False
        self._pending_trace: dict[str, Any] | None = None

    def _set_ordinal(self, ordinal: int) -> None:
        if self._ordinal is not None:
            raise RuntimeError("episode ordinal was already assigned")
        self._ordinal = ordinal

    def __enter__(self) -> "Episode":
        if self._start_ns is not None:
            raise RuntimeError("episode context cannot be entered twice")
        self._profiler._activate(self)
        try:
            self._percpu_begin = self._profiler._percpu_snapshot()
            if self._profiler._perf is not None:
                self._perf_begin = self._profiler._perf.sample()
            if self._profiler._imc is not None:
                self._imc_begin = self._profiler._imc.sample()
            start_ns = time.perf_counter_ns()
            self._profiler._backend.begin(start_ns)
            self._backend_started = True
            if self._profiler._tier is not None:
                self._profiler._tier.begin(start_ns)
                self._tier_started = True
        except BaseException:
            if self._backend_started:
                try:
                    self._profiler._backend.abort()
                except Exception:
                    pass
            self._profiler._abandon(self)
            raise
        # Both boundary collectors are armed before the evaluator starts work.
        self._start_ns = time.perf_counter_ns()
        return self

    @contextmanager
    def stage(
        self, name: str, *, kind: str, synchronize: bool = False
    ) -> Iterator[None]:
        """Measure one host-wall semantic interval inside the episode.

        With ``synchronize=True`` the profiler-level synchronize callable is
        invoked before both boundary timestamps, so the interval covers
        device-complete work instead of host dispatch. Synchronizing
        serializes the pipeline it measures; leave it off unless the
        device-complete semantics are wanted.
        """

        if self._start_ns is None or self._finished or self._closed:
            raise RuntimeError("stage requires an active unfinished episode")
        if not isinstance(synchronize, bool):
            raise TypeError("synchronize must be a bool")
        synchronize_call = self._profiler._synchronize
        if synchronize and synchronize_call is None:
            raise RuntimeError(
                "stage synchronize=True requires Profiler(synchronize=...)"
            )
        if synchronize:
            synchronize_call()
        stage = _OpenStage(
            token=uuid4().hex,
            name=_non_empty_text(name, "stage name"),
            kind=_non_empty_text(kind, "stage kind"),
            start_ns=time.perf_counter_ns(),
            depth=len(self._stage_stack),
            synchronized=synchronize,
        )
        self._stage_stack.append(stage)
        status = "ok"
        try:
            yield
        except BaseException:
            status = "error"
            raise
        finally:
            if synchronize:
                synchronize_call()
            end_ns = time.perf_counter_ns()
            if not self._stage_stack or self._stage_stack[-1].token != stage.token:
                self._abort()
                raise RuntimeError(
                    "stage contexts must close in last-in-first-out order"
                )
            self._stage_stack.pop()
            self._stages.append(
                {
                    "name": stage.name,
                    "kind": stage.kind,
                    "start_ms": (stage.start_ns - self._start_ns) / 1_000_000.0,
                    "end_ms": (end_ns - self._start_ns) / 1_000_000.0,
                    "duration_ms": (end_ns - stage.start_ns) / 1_000_000.0,
                    "depth": stage.depth,
                    "status": status,
                    "synchronized": stage.synchronized,
                }
            )

    def attach_remote(self, record: Mapping[str, Any]) -> None:
        """Attach one transport-returned remote request record to this episode."""

        self._require_active("attach_remote")
        if len(self._remote_requests) >= _MAX_CAUSAL_RECORDS:
            raise RuntimeError("episode exceeded the remote-request safety limit")
        normalized = normalize_remote_request(
            record,
            field=f"remote request {len(self._remote_requests)}",
        )
        identity = (
            normalized["source_session_id"],
            normalized["request_id"],
        )
        if identity in self._remote_request_ids:
            raise RuntimeError("remote request was already attached to this episode")
        remote_stage_count = self._remote_stage_count + len(normalized["stages"])
        if remote_stage_count > _MAX_CAUSAL_RECORDS:
            raise RuntimeError("episode exceeded the remote-stage safety limit")
        self._remote_requests.append(normalized)
        self._remote_request_ids.add(identity)
        self._remote_stage_count = remote_stage_count

    def _require_active(self, operation: str) -> None:
        if self._start_ns is None or self._finished or self._closed:
            raise RuntimeError(f"{operation} requires an active unfinished episode")

    def observation(self) -> str:
        """Record that the observation the next generation will consume is available.

        Returns an opaque token; pass it back to :meth:`action_ready` (and
        optionally :meth:`action_executed`) so causal readiness is bound to the
        observation that actually produced the published action.
        """

        self._require_active("observation")
        if len(self._observations) >= _MAX_CAUSAL_RECORDS:
            raise RuntimeError("episode exceeded the causal observation safety limit")
        token = uuid4().hex
        self._observations[token] = {
            "at_ns": time.perf_counter_ns(),
            "ready_ns": None,
            "count": None,
            "executed": [],
        }
        return token

    def action_ready(self, observation: str, *, count: int | None = None) -> None:
        """Mark the atomic publish boundary of the actions generated from ``observation``.

        Only the atomic full-chunk path is supported: readiness is when the
        generated action or chunk is returned for execution. Streaming
        first-executable boundaries are not modeled.
        """

        self._require_active("action_ready")
        record = self._observations.get(observation)
        if record is None:
            raise ValueError("action_ready references an unknown observation token")
        if record["ready_ns"] is not None:
            raise RuntimeError("action_ready was already recorded for this observation")
        if count is not None and (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count <= 0
            or count > _MAX_CAUSAL_RECORDS
        ):
            raise ValueError(
                f"count must be an integer from 1 to {_MAX_CAUSAL_RECORDS} when provided"
            )
        record["ready_ns"] = time.perf_counter_ns()
        record["count"] = count

    def action_executed(self, observation: str, *, index: int | None = None) -> None:
        """Record one executed action from ``observation``'s published output.

        Optional per-delivery diagnostic: each call yields one action-age
        (staleness) sample relative to the source observation.
        """

        self._require_active("action_executed")
        record = self._observations.get(observation)
        if record is None:
            raise ValueError("action_executed references an unknown observation token")
        if record["ready_ns"] is None:
            raise RuntimeError("action_executed requires a prior action_ready")
        if index is not None and (
            isinstance(index, bool) or not isinstance(index, int) or index < 0
        ):
            raise ValueError("index must be a non-negative integer when provided")
        count = record["count"]
        if count is not None:
            if len(record["executed"]) >= count:
                raise RuntimeError("executed actions cannot exceed published count")
            if index is not None and index >= count:
                raise ValueError("executed action index must be below published count")
        if index is not None and any(
            existing_index == index for _, existing_index in record["executed"]
        ):
            raise RuntimeError("executed action index was already recorded")
        if self._executed_count >= _MAX_CAUSAL_RECORDS:
            raise RuntimeError("episode exceeded the executed-action safety limit")
        self._executed_count += 1
        record["executed"].append((time.perf_counter_ns(), index))

    def _normalize_samples(
        self, samples: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        normalized_samples = []
        for sample in samples:
            normalized: dict[str, Any] = {
                "at_ms": (int(sample["timestamp_ns"]) - self._start_ns) / 1_000_000.0,
                "t0_ms": (int(sample["t0_ns"]) - self._start_ns) / 1_000_000.0,
                "cpu": sample["cpu"],
                "gpu": sample["gpu"],
            }
            for key in ("io", "rapl", "jetson", "gpu_processes"):
                if sample.get(key) is not None:
                    normalized[key] = sample[key]
            normalized_samples.append(normalized)
        return normalized_samples

    def _normalize_inproc_samples(
        self, samples: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        normalized_samples = []
        for sample in samples:
            normalized: dict[str, Any] = {
                "at_ms": (int(sample["timestamp_ns"]) - self._start_ns) / 1_000_000.0,
                "t0_ms": (int(sample["t0_ns"]) - self._start_ns) / 1_000_000.0,
            }
            for key in ("gpu_allocator", "robot"):
                if sample.get(key) is not None:
                    normalized[key] = sample[key]
            normalized_samples.append(normalized)
        return normalized_samples

    def finish(
        self,
        *,
        success: bool,
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        """Freeze the episode measurement at the benchmark's real terminal boundary."""

        end_ns = time.perf_counter_ns()
        if not isinstance(success, bool):
            raise TypeError("success must be a bool")
        if (
            self._start_ns is None
            or not self._backend_started
            or self._finished
            or self._closed
        ):
            raise RuntimeError("finish requires an active unfinished episode")
        if self._stage_stack:
            raise RuntimeError("cannot finish an episode while a stage is still open")
        normalized_metrics = _json_mapping(metrics or {}, "episode metrics")
        if self._ordinal is None:
            raise RuntimeError("episode has no assigned ordinal")
        percpu = None
        if self._percpu_begin is not None:
            percpu_end = self._profiler._percpu_snapshot()
            if percpu_end is not None:
                percpu = summarize_percpu(self._percpu_begin, percpu_end)
        perf_end = (
            self._profiler._perf.sample() if self._profiler._perf is not None else None
        )
        imc_end = (
            self._profiler._imc.sample() if self._profiler._imc is not None else None
        )
        samples, dcgm, engine_stats = self._profiler._backend.end(end_ns)
        self._backend_started = False
        tier_samples: list[dict[str, Any]] | None = None
        inproc_stats = None
        if self._tier_started:
            tier_samples, _, tier_stats = self._profiler._tier.end(end_ns)
            self._tier_started = False
            inproc_stats = {
                "target_interval_ms": tier_stats["target_interval_ms"],
                "periodic_sample_count": tier_stats["periodic_sample_count"],
                "skipped_deadlines": tier_stats["skipped_deadlines"],
            }
        boundary: dict[str, Any] = {}
        if self._perf_begin is not None and perf_end is not None:
            boundary["cpu_perf"] = {"begin": self._perf_begin, "end": perf_end}
        if self._imc_begin is not None and imc_end is not None:
            boundary["memory_bandwidth"] = {
                "begin": self._imc_begin,
                "end": imc_end,
            }
        allocator_series = (
            tier_samples if self._profiler._allocator_enabled else None
        )
        robot_series = tier_samples if self._profiler._robot_enabled else None
        resource_summary = summarize_resources(
            samples,
            boundary=boundary or None,
            allocator_samples=allocator_series,
            robot_samples=robot_series,
            engine_stats=engine_stats,
            episode_span_ns=(self._start_ns, end_ns),
            inproc_stats=inproc_stats,
        )
        normalized_dcgm = None
        if dcgm is not None:
            normalized_dcgm = {
                key: dcgm[key]
                for key in (
                    "backend",
                    "target_interval_ms",
                    "scope",
                    "timestamp_semantics",
                    "alignment_lag_ms",
                    "fields",
                )
            }
            normalized_dcgm["samples"] = [
                {
                    "at_ms": (int(sample["timestamp_ns"]) - self._start_ns)
                    / 1_000_000.0,
                    "physical_gpu_id": int(sample["physical_gpu_id"]),
                    **{
                        key: float(value)
                        for key, value in sample.items()
                        if key not in {"timestamp_ns", "physical_gpu_id"}
                    },
                }
                for sample in dcgm["samples"]
            ]
        resources = {
            "window_energy": window_energy(
                samples, self._start_ns, end_ns,
                self._profiler.config.rails, self._profiler.config.gpu_ids,
            ),
            "summary": resource_summary,
            "samples": self._normalize_samples(samples),
        }
        if boundary:
            resources["boundary"] = boundary
        if tier_samples is not None:
            resources["inproc_samples"] = self._normalize_inproc_samples(tier_samples)
        if percpu is not None:
            resources["percpu"] = percpu
        if normalized_dcgm is not None:
            resources["dcgm"] = normalized_dcgm
        trace = {
            "schema": TRACE_SCHEMA,
            "session_id": self._profiler.session_id,
            "episode_id": self._episode_id,
            "ordinal": self._ordinal,
            "name": self._name,
            "success": success,
            "duration_ms": (end_ns - self._start_ns) / 1_000_000.0,
            "run": {
                "benchmark": self._profiler.config.benchmark,
                "model": self._profiler.config.model,
                "physical_gpu_ids": list(self._profiler.config.gpu_ids),
                "platform": self._profiler.config.platform,
                "rails": list(self._profiler.config.rails),
                "sampler": {
                    "target_interval_s": self._profiler.config.sample_interval_s,
                    "scheduler": SAMPLER_SCHEDULER,
                    "backend": "sampler_child_process",
                },
                "robot": (
                    {
                        "joints": list(self._profiler.config.robot_joints),
                        "power_semantics": self._profiler.config.robot_power_semantics,
                    }
                    if self._profiler.config.robot_joints
                    else None
                ),
                "dcgm_profile": (
                    {
                        "backend": "dcgmi_dmon",
                        "target_interval_ms": self._profiler.config.dcgm_interval_s
                        * 1000.0,
                        "alignment_lag_ms": (
                            self._profiler.config.dcgm_alignment_lag_ms
                        ),
                    }
                    if self._profiler.config.dcgm_profile
                    else None
                ),
                "cpu_perf_events": (
                    list(self._profiler.config.cpu_perf_events)
                    if self._profiler.config.cpu_perf_events
                    else None
                ),
                "memory_bandwidth": (
                    True if self._profiler.config.memory_bandwidth else None
                ),
                "gpu_energy_counter": (
                    True if self._profiler.config.gpu_energy_counter else None
                ),
                "gpu_allocator": (
                    True if self._profiler.config.gpu_allocator else None
                ),
                "idle_baseline": self._profiler._idle_baseline,
                "system_fingerprint": self._profiler._system_fingerprint,
                "metadata": self._profiler._run_metadata,
            },
            "metadata": self._metadata,
            "metrics": normalized_metrics,
            "stages": sorted(
                self._stages, key=lambda item: (item["start_ms"], -item["end_ms"])
            ),
            "resources": resources,
        }
        if self._remote_requests:
            trace["remote_requests"] = self._remote_requests
        if self._observations:
            readiness = []
            for record in sorted(
                self._observations.values(), key=lambda item: item["at_ns"]
            ):
                if record["ready_ns"] is None:
                    continue
                observation_at_ms = (record["at_ns"] - self._start_ns) / 1_000_000.0
                ready_at_ms = (record["ready_ns"] - self._start_ns) / 1_000_000.0
                readiness.append(
                    {
                        "observation_at_ms": observation_at_ms,
                        "ready_at_ms": ready_at_ms,
                        "observation_to_action_ready_ms": (
                            record["ready_ns"] - record["at_ns"]
                        )
                        / 1_000_000.0,
                        "count": record["count"],
                        "executed": [
                            {
                                "at_ms": (executed_ns - self._start_ns) / 1_000_000.0,
                                "age_ms": (executed_ns - record["at_ns"]) / 1_000_000.0,
                                "index": index,
                            }
                            for executed_ns, index in record["executed"]
                        ],
                    }
                )
            trace["causal"] = {
                "observations_recorded": len(self._observations),
                "readiness": readiness,
            }
        module_targets = self._profiler._module_target_names()
        if module_targets:
            trace["modules"] = {
                "targets": {
                    name: {
                        "calls": self._module_totals.get(name, [0, 0])[0],
                        "host_ms_total": self._module_totals.get(name, [0, 0])[1]
                        / 1_000_000.0,
                    }
                    for name in module_targets
                }
            }
        self._pending_trace = trace
        self._finished = True

    def _abort(self) -> None:
        if self._closed:
            return
        if self._backend_started and not self._finished:
            try:
                self._profiler._backend.abort()
            except Exception:
                pass
            self._backend_started = False
        if self._tier_started and not self._finished:
            try:
                self._profiler._tier.abort()
            except Exception:
                pass
            self._tier_started = False
        self._closed = True
        self._profiler._abandon(self)

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        if exc_type is not None:
            self._abort()
            return False
        if not self._finished:
            self._abort()
            raise RuntimeError("episode exited without finish(success=...)")
        if self._pending_trace is None:
            self._abort()
            raise RuntimeError("finished episode has no pending trace")
        try:
            self._profiler._complete(self, self._pending_trace)
        finally:
            self._closed = True
        return False


class Profiler:
    """Benchmark-neutral profiler with a deliberately small public surface."""

    def __init__(
        self,
        config: ProfilerConfig,
        *,
        robot_power_source: Any | None = None,
        gpu_allocator_source: Any | None = None,
        synchronize: Any | None = None,
    ) -> None:
        if not isinstance(config, ProfilerConfig):
            raise TypeError("config must be a ProfilerConfig")
        if synchronize is not None and not callable(synchronize):
            raise TypeError("synchronize must be callable when provided")
        if bool(config.robot_joints) != (robot_power_source is not None):
            raise ValueError(
                "robot_power_source and config.robot_joints must be provided together"
            )
        if bool(config.gpu_allocator) != (gpu_allocator_source is not None):
            raise ValueError(
                "gpu_allocator_source and config.gpu_allocator must be "
                "provided together"
            )
        output_dir = Path(config.output_dir)
        if output_dir.exists() and not output_dir.is_dir():
            raise NotADirectoryError(
                f"profiler output path is not a directory: {output_dir}"
            )
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"profiler output directory must be empty: {output_dir}"
            )
        output_dir.mkdir(parents=True, exist_ok=True)

        self.config = config
        self._run_metadata = json.loads(
            json.dumps(config.metadata, allow_nan=False, ensure_ascii=False)
        )
        self.session_id = uuid4().hex
        self.trace_path = output_dir / "traces.jsonl"
        self.trace_path.touch(exist_ok=False)
        self.idle_end_path = output_dir / "idle_end.json"
        self._synchronize = synchronize
        self._perf: _PerfEventCollector | None = None
        self._imc: _UncoreImcCollector | None = None
        self._tier: InProcessSampler | None = None
        self._allocator_enabled = gpu_allocator_source is not None
        self._robot_enabled = robot_power_source is not None
        self._backend = _make_sampler_backend(config)
        try:
            try:
                self._percpu: _PerCpuStatCollector | None = _PerCpuStatCollector()
            except ResourceCollectionError:
                self._percpu = None
            if config.cpu_perf_events:
                self._perf = _PerfEventCollector(config.cpu_perf_events)
            if config.memory_bandwidth:
                self._imc = _UncoreImcCollector()
            if self._allocator_enabled or self._robot_enabled:
                self._tier = InProcessSampler(
                    InprocTierMonitor(
                        allocator_source=gpu_allocator_source,
                        robot_source=robot_power_source,
                        robot_joints=config.robot_joints,
                    ),
                    interval_s=config.sample_interval_s,
                )
            self._system_fingerprint = collect_system_fingerprint(
                tuple(config.gpu_ids), platform=config.platform
            )
        except BaseException:
            self._release_collectors()
            raise
        self._idle_baseline: dict[str, Any] | None = None
        self._module_targets: tuple[str, ...] = ()
        self._active: Episode | None = None
        self._episode_count = 0
        self._closed = False
        self._failed = False
        self._artifacts: dict[str, Any] | None = None
        self._lock = threading.RLock()

    def _release_collectors(self) -> None:
        for closer in (self._perf, self._imc, self._tier, self._backend):
            if closer is not None:
                try:
                    closer.close()
                except Exception:
                    pass

    def _percpu_snapshot(self) -> tuple[list[float], list[float]] | None:
        if self._percpu is None:
            return None
        return self._percpu.snapshot()

    def _measure_idle(self) -> dict[str, Any]:
        """One idle window via the child; robot power is added from the tier."""

        if self._tier is not None and self._robot_enabled:
            self._tier.begin(time.perf_counter_ns())
            try:
                baseline = self._backend.idle(
                    self.config.idle_baseline_s, self.config.sample_interval_s
                )
            except BaseException:
                self._tier.abort()
                raise
            tier_samples, _, _ = self._tier.end(time.perf_counter_ns())
            robot_series = [
                sample for sample in tier_samples if sample.get("robot") is not None
            ]
            if len(robot_series) >= 2:
                baseline["robot_total_power_w"] = _summarize_robot(robot_series)[
                    "average_total_power_w"
                ]
            return baseline
        return self._backend.idle(
            self.config.idle_baseline_s, self.config.sample_interval_s
        )

    def _write_idle_end(self) -> None:
        if self._idle_baseline is None:
            return
        baseline = self._measure_idle()
        payload = (
            json.dumps(
                {"schema": IDLE_END_SCHEMA, "baseline": baseline},
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        staging = self.idle_end_path.with_name(".idle_end.tmp")
        staging.write_text(payload, encoding="utf-8")
        os.replace(staging, self.idle_end_path)

    def episode(
        self,
        name: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Episode:
        with self._lock:
            if self._closed:
                raise RuntimeError("profiler is closed")
            if self._failed:
                raise RuntimeError("profiler is unusable after an output failure")
            if self._active is not None:
                raise RuntimeError("only one episode may be active at a time")
            return Episode(
                self,
                name=name,
                metadata=metadata or {},
            )

    def _activate(self, episode: Episode) -> None:
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("profiler is not available")
            if self._active is not None:
                raise RuntimeError("only one episode may be active at a time")
            if self._idle_baseline is None and self.config.idle_baseline_s > 0.0:
                self._idle_baseline = self._measure_idle()
            episode._set_ordinal(self._episode_count)
            self._active = episode

    def _register_module_targets(self, names: Sequence[str]) -> None:
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("profiler is not available")
            merged = dict.fromkeys((*self._module_targets, *names))
            self._module_targets = tuple(merged)

    def _module_target_names(self) -> tuple[str, ...]:
        return self._module_targets

    def _record_module_call(self, name: str, start_ns: int, end_ns: int) -> bool:
        with self._lock:
            episode = self._active
            if (
                episode is None
                or episode._start_ns is None
                or episode._finished
                or episode._closed
            ):
                return False
            totals = episode._module_totals.setdefault(name, [0, 0])
            totals[0] += 1
            totals[1] += max(0, end_ns - start_ns)
            return True

    def _abandon(self, episode: Episode) -> None:
        with self._lock:
            if self._active is episode:
                self._active = None

    def _complete(self, episode: Episode, trace: Mapping[str, Any]) -> None:
        with self._lock:
            if self._active is not episode:
                raise RuntimeError("episode is not owned by this profiler")
            try:
                self._append_trace(trace)
            except BaseException:
                self._failed = True
                self._active = None
                raise
            self._episode_count += 1
            self._active = None

    def _append_trace(self, trace: Mapping[str, Any]) -> None:
        self._append_jsonl(self.trace_path, trace)

    @staticmethod
    def _append_jsonl(
        path: Path,
        value: Mapping[str, Any],
    ) -> None:
        payload = (
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        mode = "r+b" if path.exists() else "w+b"
        with path.open(mode) as stream:
            stream.seek(0, os.SEEK_END)
            boundary = stream.tell()
            try:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.seek(boundary)
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
                raise

    def finalize(self) -> dict[str, Any]:
        """Finish the run and summarize the recorded episode and request boundaries."""

        with self._lock:
            if self._active is not None:
                raise RuntimeError("cannot finalize while an episode is active")
            if self._failed:
                raise RuntimeError("cannot finalize after an output failure")
            if self._artifacts is not None:
                return dict(self._artifacts)
            if self._closed:
                raise RuntimeError("profiler is closed")
            if self._episode_count <= self.config.cold_start_episodes:
                raise RuntimeError(
                    "no warm episode remains after cold-start exclusion: "
                    f"recorded={self._episode_count}, excluded={self.config.cold_start_episodes}"
                )

            from ._report import build_report

            try:
                self._write_idle_end()
                artifacts = build_report(
                    self.trace_path,
                    output_dir=self.config.output_dir,
                    cold_start_episodes=self.config.cold_start_episodes,
                )
            except BaseException:
                self._failed = True
                self._closed = True
                raise
            finally:
                self._release_collectors()
            self._artifacts = artifacts
            self._closed = True
            return dict(artifacts)

    def close(self) -> None:
        """Release collectors without generating a report."""

        with self._lock:
            if self._active is not None:
                raise RuntimeError("cannot close while an episode is active")
            if not self._closed:
                self._release_collectors()
                self._closed = True

    def __enter__(self) -> "Profiler":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        if exc_type is None:
            self.finalize()
        else:
            self.close()
        return False


__all__ = ["Episode", "Profiler", "TRACE_SCHEMA", "TRACE_SCHEMA_V1"]
