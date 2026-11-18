"""Compact statistics for a single profiling session."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import numpy as np


def percentiles(values):
    if not len(values):
        return {"p50": None, "p99": None}
    p50, p99 = np.percentile(values, [50, 99])
    return {"p50": float(p50), "p99": float(p99)}


def _request_durations(stages):
    # An evaluator and a remote client can both mark the same RPC.
    # Stages are stored in start order with the containing stage first.
    outer_end = float("-inf")
    for stage in stages:
        request = stage["kind"] == "policy_inference" or (
            stage["kind"] == "communication_wait"
            and stage["name"] == "websocket_policy_round_trip"
        )
        if request and stage["status"] == "ok" and stage["start_ms"] >= outer_end:
            yield stage["duration_ms"]
            outer_end = stage["end_ms"]


def build_report(trace_path, *, output_dir, cold_start_episodes=0):
    """Aggregate completed requests and successful task costs after warmup."""
    tasks, energy, requests = [], [], []
    task_ids, repetitions = set(), set()
    known_tasks = True
    total = 0
    scope = None
    modes = set()
    source = {}
    with Path(trace_path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["ordinal"] < cold_start_episodes:
                continue
            total += 1
            metadata = row["metadata"]
            modes.add(metadata.get("mode", "execution"))
            source = row["run"]["metadata"]
            identity = {**source, **metadata}
            task_id = next(
                (
                    identity[key]
                    for key in ("task_id", "task_name", "env_name")
                    if identity.get(key) is not None
                ),
                None,
            )
            if task_id is None:
                known_tasks = False
            else:
                task_ids.add(str(task_id))
            repetitions.add(str(identity.get("repeat_id", 0)))
            requests.extend(_request_durations(row["stages"]))
            if row["success"]:
                tasks.append(row["duration_ms"])
                measured = row["resources"]["window_energy"]
                if measured is not None:
                    scope = measured["scope"]
                    energy.append(measured["joules"])
    if not total:
        raise ValueError("no measured episodes remain after warmup")
    successes, attempts = len(tasks), total
    if "sim_for_real_replay" in modes:
        if len(modes) != 1:
            raise ValueError(
                "use separate profiling sessions for replay and live episodes"
            )
        successes, attempts = (
            source.get("source_successes"),
            source.get("source_attempts"),
        )
        if (successes, attempts) != (None, None) and not (
            type(successes) is int
            and type(attempts) is int
            and 0 <= successes <= attempts
            and attempts > 0
        ):
            raise ValueError(
                "supply the original simulation success and attempt counts together"
            )
    summary = {
        "coverage": {
            "tasks": len(task_ids) if known_tasks else None,
            "repetitions": len(repetitions),
            "cold_episodes": cold_start_episodes,
            "warm_episodes": total,
            "successful_episodes": len(tasks),
            "energy_episodes": len(energy),
            "completed_requests": len(requests),
        },
        "success_rate": successes / attempts if attempts is not None else None,
        "success_population": {
            "successes": successes,
            "attempts": attempts,
            "source": "simulation" if "sim_for_real_replay" in modes else "evaluation",
        },
        "successful_task_mean_ms": mean(tasks) if tasks else None,
        "successful_task_mean_energy_j": mean(energy) if energy else None,
        "energy_scope": scope,
        "request_ms": percentiles(requests),
    }
    path = Path(output_dir) / "report" / "summary.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {
        "data": summary,
        "report": str(path),
        "summary": str(path),
        "traces": str(trace_path),
    }
