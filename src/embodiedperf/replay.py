"""Synchronous policy-only replay of a successful simulation trajectory."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any


@dataclass(frozen=True)
class ReplayStep:
    observation: Any
    action_duration_s: float
    dispatch: bool
    post_action_observation: Any = None


def replay_episode(
    profiler,
    name,
    steps,
    infer,
    *,
    wait_for_output=None,
    after_action=None,
    metadata=None,
):
    """Replay preloaded observations and physical action durations in recorded order.

    infer takes an observation and returns host-visible actions, or a result
    that wait_for_output consumes to completion. A stateful policy can ingest
    recorded post-action observations through after_action(obs). Reset it before entry.
    """
    steps = tuple(steps)
    if not steps or not steps[0].dispatch:
        raise ValueError("a replay starts with the first policy dispatch")
    if any(
        not math.isfinite(s.action_duration_s) or s.action_duration_s < 0 for s in steps
    ):
        raise ValueError("physical action durations must be finite and nonnegative")
    with profiler.episode(
        name, metadata={**(metadata or {}), "mode": "sim_for_real_replay"}
    ) as episode:
        for index, step in enumerate(steps):
            if step.dispatch:
                with episode.stage("policy", kind="policy_inference"):
                    result = infer(step.observation)
                    if wait_for_output is not None:
                        wait_for_output(result)
            with episode.stage("physical_action", kind="action_execution"):
                time.sleep(step.action_duration_s)
            if (
                index + 1 < len(steps)
                and after_action is not None
                and step.post_action_observation is not None
            ):
                after_action(step.post_action_observation)
        episode.finish(success=True)
