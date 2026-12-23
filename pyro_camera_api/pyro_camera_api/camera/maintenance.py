# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


"""Maintenance deadline, shared by the patrol routes and the autofocus search.

Patrols and autofocus stay stopped and the engine skips inference until this monotonic
deadline. In memory only, so a camera API restart ends it.
"""

from __future__ import annotations

import time

_until = 0.0


def begin(seconds: float) -> None:
    global _until
    _until = time.monotonic() + seconds


def end() -> None:
    global _until
    _until = 0.0


def remaining() -> float:
    """Seconds left in the current maintenance, 0 when none is active."""
    return max(0.0, _until - time.monotonic())
