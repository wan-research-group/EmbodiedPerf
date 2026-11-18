"""Profiling hook for the native LIBERO evaluator."""

from . import evaluator_profiler


def create_profiler(*, task_suite, policy_name, runtime_mode, eval_script, **options):
    identity = {
        "task_suite": task_suite,
        "policy_name": policy_name,
        "runtime_mode": runtime_mode,
        "eval_script": eval_script,
    }
    return evaluator_profiler("LIBERO", identity, **options)
