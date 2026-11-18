"""Profiling hook for the native SimplerEnv evaluator."""

from . import evaluator_profiler


def create_profiler(*, env_name, policy_setup, policy_name, runtime_mode, eval_script, **options):
    identity = {
        "env_name": env_name,
        "policy_setup": policy_setup,
        "policy_name": policy_name,
        "runtime_mode": runtime_mode,
        "eval_script": eval_script,
    }
    return evaluator_profiler("SimplerEnv", identity, **options)
