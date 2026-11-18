"""Profiling hook for the native RoboTwin evaluator."""

from . import evaluator_profiler


def create_profiler(*, task_name, policy_name, runtime_mode, eval_script, **options):
    identity = {
        "task_name": task_name,
        "policy_name": policy_name,
        "runtime_mode": runtime_mode,
        "eval_script": eval_script,
    }
    return evaluator_profiler("RoboTwin", identity, **options)
