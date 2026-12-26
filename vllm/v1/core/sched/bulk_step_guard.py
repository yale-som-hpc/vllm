# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step-composition guard: keep bulk work from lengthening steps interactive
streams share.

A step's time grows with the prefill tokens scheduled in it and the number of
decoding sequences, and every interactive stream's token gap is bounded by it.
While interactive work is present in this engine, the guard

* caps the prefill tokens all bulk requests together take in a step
  (`SOM_BULK_STEP_BUDGET`), counting newly admitted prompts and continuing
  chunks alike, and
* stops admitting new bulk requests while the running bulk decodes are at
  `SOM_BULK_STEP_DECODES` (running bulk requests keep decoding).

With no interactive work (none running or waiting, and none for
`SOM_BULK_STEP_HOLD_MS` after the last one was seen) nothing is limited.
Bulk is priority >= `SOM_BULK_PRIORITY_MIN` (default 1, so priority > 0) and
interactive priority <= 0; priorities in between are only ordered, never
capped and never counted as present. The split is the same as the
priority-policy long-prefill budgets; the guard needs the priority policy.
Unset variables leave the scheduler unchanged.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

BUDGET_ENV = "SOM_BULK_STEP_BUDGET"
DECODES_ENV = "SOM_BULK_STEP_DECODES"
HOLD_ENV = "SOM_BULK_STEP_HOLD_MS"
BULK_PRIORITY_MIN_ENV = "SOM_BULK_PRIORITY_MIN"
QUEUE_PRIORITY_MAX_ENV = "SOM_QUEUE_PRIORITY_MAX"
DEFAULT_HOLD_MS = 500.0
DEFAULT_BULK_PRIORITY_MIN = 1


def _read(name: str, cast: Callable[[str], float], minimum: float) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = cast(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum:g}, got {raw!r}")
    return value


def bulk_priority_min_from_env() -> int:
    value = _read(BULK_PRIORITY_MIN_ENV, int, 1)
    return DEFAULT_BULK_PRIORITY_MIN if value is None else int(value)


def queue_priority_max_from_env() -> int | None:
    value = _read(QUEUE_PRIORITY_MAX_ENV, int, 0)
    return None if value is None else int(value)


class BulkStepGuard:
    def __init__(
        self,
        budget: int | None,
        decodes: int | None,
        hold_s: float = DEFAULT_HOLD_MS / 1000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.budget = budget
        self.decodes = decodes
        self.hold_s = hold_s
        self.clock = clock
        self.last_interactive: float | None = None

    @classmethod
    def from_env(cls) -> BulkStepGuard | None:
        budget = _read(BUDGET_ENV, int, 1)
        decodes = _read(DECODES_ENV, int, 1)
        if budget is None and decodes is None:
            return None
        hold_ms = _read(HOLD_ENV, float, 0)
        if hold_ms is None:
            hold_ms = DEFAULT_HOLD_MS
        return cls(
            None if budget is None else int(budget),
            None if decodes is None else int(decodes),
            hold_ms / 1000,
        )

    def active(self, interactive_now: bool) -> bool:
        """Whether the limits apply this step. Call once per step."""
        now = self.clock()
        if interactive_now:
            self.last_interactive = now
            return True
        return self.last_interactive is not None and (
            now - self.last_interactive < self.hold_s
        )
