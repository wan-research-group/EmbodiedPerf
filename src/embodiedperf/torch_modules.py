"""Opt-in host-wall timing for selected torch ``nn.Module`` forwards.

The timer measures the host-wall interval of each selected module's forward
call through standard forward hooks and attributes it to the active episode.
This is inclusive hook time on the launching host thread: with asynchronous
CUDA execution it reflects launch/dispatch cost, not device compute, and
overlapping targets (a block inside a timed backbone) are each recorded in
full. Fields are therefore named ``host_*`` and never claim device time.

The module is torch-agnostic on purpose: any object exposing
``register_forward_pre_hook`` / ``register_forward_hook`` works, and torch is
never imported here.
"""

from __future__ import annotations

from collections.abc import Mapping
import time
from typing import Any

from .config import _non_empty_text
from .profiler import Profiler


class SelectedModuleTimer:
    """Attach host-wall forward timing for named modules to a profiler.

    Construct the timer once, before the first episode, so every warm episode
    carries the same ``modules`` section; call :meth:`close` (or use the timer
    as a context manager) to remove the hooks. Forward calls that happen while
    no episode is active are not recorded and are counted in
    :attr:`dropped_calls`.
    """

    def __init__(self, profiler: Profiler, targets: Mapping[str, Any]) -> None:
        if not isinstance(profiler, Profiler):
            raise TypeError("profiler must be a Profiler")
        if not isinstance(targets, Mapping) or not targets:
            raise ValueError("targets must be a non-empty name-to-module mapping")
        named: dict[str, Any] = {}
        for name, module in targets.items():
            key = _non_empty_text(name, "module target name")
            if key in named:
                raise ValueError(f"duplicate module target name {key!r}")
            if not (
                callable(getattr(module, "register_forward_pre_hook", None))
                and callable(getattr(module, "register_forward_hook", None))
            ):
                raise TypeError(
                    f"target {key!r} does not expose forward hook registration"
                )
            named[key] = module

        self._profiler = profiler
        self.dropped_calls = 0
        self._handles: list[Any] = []
        self._stacks: dict[str, list[int]] = {name: [] for name in named}
        profiler._register_module_targets(tuple(named))
        try:
            for name, module in named.items():
                self._handles.append(
                    module.register_forward_pre_hook(self._make_pre(name))
                )
                self._handles.append(
                    module.register_forward_hook(self._make_post(name))
                )
        except BaseException:
            self.close()
            raise

    def _make_pre(self, name: str):
        def _pre(_module: Any, _args: Any) -> None:
            self._stacks[name].append(time.perf_counter_ns())

        return _pre

    def _make_post(self, name: str):
        def _post(_module: Any, _args: Any, _output: Any) -> None:
            stack = self._stacks[name]
            if not stack:
                raise RuntimeError(
                    f"forward hook for {name!r} fired without a matching pre hook"
                )
            start_ns = stack.pop()
            if not self._profiler._record_module_call(
                name, start_ns, time.perf_counter_ns()
            ):
                self.dropped_calls += 1

        return _post

    def close(self) -> None:
        """Remove all installed hooks; recorded episode data is kept."""

        handles, self._handles = self._handles, []
        for handle in handles:
            handle.remove()

    def __enter__(self) -> "SelectedModuleTimer":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        self.close()
        return False


__all__ = ["SelectedModuleTimer"]
