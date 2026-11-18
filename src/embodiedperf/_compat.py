"""Compatibility helpers for the Python 3.8 floor.

The floor exists for robot-side client environments (ROS Noetic, vendor
camera/arm SDK conda envs) that are pinned to old interpreters; the
client-side integrations must be installable there.
"""

import sys

# dataclass(slots=True) requires 3.10; slots stay enabled where available.
DATACLASS_SLOTS = {"slots": True} if sys.version_info >= (3, 10) else {}
