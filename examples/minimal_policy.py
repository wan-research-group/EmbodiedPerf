#!/usr/bin/env python3
"""A complete EmbodiedPerf run with a stand-in policy and environment.

    python examples/minimal_policy.py --output run/minimal

No simulator, checkpoint or GPU is needed. To measure a real workload, replace
StandInPolicy and StandInEnvironment with the policy and the evaluator loop.
The three numbered profiler calls stay the same.
"""

from __future__ import annotations

import argparse
import json
import time

from embodiedperf import Profiler, ProfilerConfig
from embodiedperf.hardware import hardware_options


class StandInPolicy:
    """One call takes 40 ms and returns a chunk of eight actions."""

    def infer(self, observation):
        time.sleep(0.040)
        return [observation + k for k in range(8)]


class StandInEnvironment:
    """One action takes 20 ms. An episode ends after 40 actions. Every fourth one fails."""

    def __init__(self):
        self.episodes = 0

    def reset(self):
        self.episodes += 1
        self.steps = 0
        return 0

    def step(self, action):
        time.sleep(0.020)
        self.steps += 1
        return self.steps, self.steps >= 40, self.episodes % 4 != 0


def main():
    parser = argparse.ArgumentParser(description="EmbodiedPerf run with a stand-in policy.")
    parser.add_argument("--output", default="run/minimal", help="output directory, which must be empty")
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--hardware", default="cpu", choices=("cpu", "auto", "h100", "thor", "orin"),
                        help="cpu records timing only; the others add that platform's energy scope")
    args = parser.parse_args()

    policy, env = StandInPolicy(), StandInEnvironment()
    config = ProfilerConfig(output_dir=args.output, benchmark="stand-in", model="stand-in",
                            cold_start_episodes=0, **hardware_options(args.hardware))
    with Profiler(config) as profiler:
        for index in range(args.episodes):
            observation = env.reset()  # reset and warm-up stay outside the episode
            with profiler.episode(f"episode-{index}") as episode:  # 1. episode boundary
                terminal = False
                while not terminal:
                    with episode.stage("policy", kind="policy_inference"):  # 2. one policy call
                        actions = policy.infer(observation)
                    with episode.stage("actions", kind="environment_step"):
                        for action in actions:
                            observation, terminal, success = env.step(action)
                            if terminal:
                                break
                episode.finish(success=success)  # 3. the evaluator's own outcome
        report = profiler.finalize()

    print(json.dumps(report["data"], indent=2))
    print("summary:", report["summary"])
    print("traces: ", report["traces"])


if __name__ == "__main__":
    main()
