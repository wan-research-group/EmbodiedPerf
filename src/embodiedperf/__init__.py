"""Stable public API for EmbodiedPerf integrations."""

from .config import ProfilerConfig
from .profiler import Episode, Profiler
from .remote import (
    REMOTE_PROFILE_KEY,
    REMOTE_REQUEST_SCHEMA,
    RemoteStageRecorder,
)

__version__ = "0.2.0"

__all__ = [
    "Episode",
    "Profiler",
    "ProfilerConfig",
    "REMOTE_PROFILE_KEY",
    "REMOTE_REQUEST_SCHEMA",
    "RemoteStageRecorder",
    "__version__",
]
