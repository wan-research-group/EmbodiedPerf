"""Profiling hook for the native RoboCasa evaluator."""

from . import evaluator_profiler


def create_profiler(*, env_name, split, policy_name, runtime_mode, eval_script, **options):
    identity = {
        "env_name": env_name,
        "split": split,
        "policy_name": policy_name,
        "runtime_mode": runtime_mode,
        "eval_script": eval_script,
    }
    return evaluator_profiler("RoboCasa", identity, **options)
