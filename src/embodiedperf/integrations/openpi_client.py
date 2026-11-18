"""Client-side profiling proxy for openpi websocket policy clients."""

from __future__ import annotations

from collections.abc import Mapping
import logging
import sys
from typing import Any
from uuid import uuid4

from ..remote import REMOTE_CLOCK, REMOTE_PROFILE_KEY, REMOTE_REQUEST_SCHEMA

logger = logging.getLogger(__name__)

_SERVER_TIMING_KEY = "server_timing"
_SERVER_TIMING_SOURCE = "openpi-websocket-server-timing"


class ProfiledClientPolicy:
    """Wrap one ``infer(obs) -> dict`` policy client without patching its source.

    Designed for ``openpi_client.WebsocketClientPolicy`` — the interface that
    stays stable across openpi generations while eval wrappers churn — but any
    object exposing ``infer`` works. Replace the client instance the evaluator
    already constructed (``wrapper.policy = ProfiledClientPolicy(wrapper.policy)``)
    and bind the active episode per rollout via :attr:`episode`; while unbound
    every call is a pure passthrough.

    While bound, the client-observed round trip is marked as
    ``stage("websocket_policy_round_trip", kind="communication_wait")``.
    Server-side timing piggybacked in the response is harvested onto the
    episode:

    - an ``_embodiedperf_profile`` record from an embodiedperf-instrumented
      server is popped from the response and attached verbatim;
    - the stock upstream ``WebsocketPolicyServer`` ``server_timing`` field is
      converted to a duration-only remote request record and left in place.

    Profiling must never change evaluator behavior: eval wrappers commonly
    swallow ``infer`` exceptions and fall back to a stale action, so any
    failure in stage marking or harvesting is counted in
    :attr:`dropped_records` (warning logged once per failure signature) and
    the inner response is returned unchanged.
    """

    def __init__(self, policy: Any) -> None:
        if not callable(getattr(policy, "infer", None)):
            raise TypeError("policy must expose a callable infer(obs) method")
        self._inner = policy
        self.episode: Any | None = None
        self.dropped_records = 0
        self._session_id = uuid4().hex
        self._warned: set[str] = set()

    def infer(self, obs: Any) -> Any:
        episode = self.episode
        if episode is None:
            return self._inner.infer(obs)
        try:
            stage = episode.stage(
                "websocket_policy_round_trip", kind="communication_wait"
            )
            stage.__enter__()
        except Exception as exc:
            self._drop("stage-open", exc)
            return self._inner.infer(obs)
        try:
            response = self._inner.infer(obs)
        except BaseException:
            try:
                stage.__exit__(*sys.exc_info())
            except Exception as exit_exc:
                self._drop("stage-close", exit_exc)
            raise
        try:
            stage.__exit__(None, None, None)
        except Exception as exc:
            self._drop("stage-close", exc)
        self._harvest(episode, response)
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def _harvest(self, episode: Any, response: Any) -> None:
        if not isinstance(response, dict):
            return
        try:
            if REMOTE_PROFILE_KEY in response:
                episode.attach_remote(response.pop(REMOTE_PROFILE_KEY))
            elif _SERVER_TIMING_KEY in response:
                episode.attach_remote(
                    self._record_from_server_timing(response[_SERVER_TIMING_KEY])
                )
        except Exception as exc:
            self._drop("harvest", exc)

    def _record_from_server_timing(self, timing: Any) -> dict[str, Any]:
        if not isinstance(timing, Mapping):
            raise TypeError("server_timing must be a mapping")
        if isinstance(timing["infer_ms"], bool):
            raise TypeError("server_timing.infer_ms must be a number")
        infer_ms = float(timing["infer_ms"])
        metadata: dict[str, Any] = {"transport": "websocket"}
        prev_total_ms = timing.get("prev_total_ms")
        if isinstance(prev_total_ms, (int, float)) and not isinstance(
            prev_total_ms, bool
        ):
            metadata["prev_total_ms"] = float(prev_total_ms)
        return {
            "schema": REMOTE_REQUEST_SCHEMA,
            "source": _SERVER_TIMING_SOURCE,
            "source_session_id": self._session_id,
            "request_id": uuid4().hex,
            "clock": REMOTE_CLOCK,
            "duration_ms": infer_ms,
            "stages": [
                {
                    "name": "server_infer",
                    "kind": "policy_inference",
                    "start_ms": 0.0,
                    "end_ms": infer_ms,
                    "duration_ms": infer_ms,
                    "depth": 0,
                    "status": "ok",
                }
            ],
            "metadata": metadata,
        }

    def _drop(self, category: str, exc: BaseException) -> None:
        self.dropped_records += 1
        signature = f"{category}:{type(exc).__name__}"
        if signature not in self._warned:
            self._warned.add(signature)
            logger.warning(
                "openpi client profiling %s failed; evaluator unaffected: %s",
                category,
                exc,
            )


__all__ = ["ProfiledClientPolicy"]
