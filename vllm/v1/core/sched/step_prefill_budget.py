# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step prefill budget: cap the total prefill tokens of a step while a
request decodes.

A step's time grows with the prefill tokens scheduled in it, and the decoding
streams sharing the step wait for all of them. `SOM_STEP_PREFILL_BUDGET` caps
the prefill tokens scheduled across ALL requests, priority 0 included, in any
step with at least one decode. The limits the other budgets set (bulk step
guard, long-prefill budgets) are separate pools of bulk prefill; a bulk chunk
takes from each pool that applies, so the smallest limit binds and the pools
never add.

* Priority-0 prefill takes budget before bulk: bulk chunks scheduled earlier
  in the step leave the budget the priority-0 prompts still need.
* The oldest priority-0 request waiting or still prefilling always gets at
  least one aligned chunk, even past the budget, so a prompt larger than the
  budget still advances. The excess is reported as an overrun.
* Decodes are never limited. With no decode in the step nothing is limited.

With SOM_STEP_PREFILL_CONTENDED=1 the cap applies only while a priority > 0
request is present (see ContendedHold). Unset leaves the scheduler unchanged.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

from vllm.v1.core.sched.bulk_step_guard import DEFAULT_HOLD_MS, HOLD_ENV, _read

BUDGET_ENV = "SOM_STEP_PREFILL_BUDGET"

OVERRUN_OLDEST = "oldest_interactive_progress"
OVERRUN_SPEC_PADDING = "spec_padding"


def step_prefill_budget_from_env() -> int | None:
    raw = os.environ.get(BUDGET_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{BUDGET_ENV} must be an integer, got {raw!r}") from None
    if value < 1:
        raise ValueError(f"{BUDGET_ENV} must be at least 1, got {raw!r}")
    return value


class StepPrefillPool:
    """The prefill tokens left in one step, and what the cap held back."""

    def __init__(
        self,
        budget: int,
        alignment: int,
        interactive_demand: int,
        oldest_id: str | None,
    ) -> None:
        self.left = budget
        self.alignment = max(alignment, 1)
        # Tokens priority-0 prefill still wants; bulk leaves them in the pool.
        self.reserved = min(interactive_demand, budget)
        self.oldest_id = oldest_id
        self.deferred = 0
        self.overrun = 0
        self.overrun_reasons: set[str] = set()

    @property
    def capped(self) -> bool:
        return self.deferred > 0

    def usable(self, remaining: int, start: int, priority: int, request_id: str) -> int:
        """Tokens of a prefill with `remaining` tokens, starting at position
        `start`, that may be scheduled this step.

        A chunk that does not finish the prompt ends on the alignment grid, so
        a partial chunk that cannot reach the next grid point is worth nothing.
        The oldest priority-0 request gets the tokens up to its next grid point
        even with nothing left, so a start off the grid (a prefix-cache hit)
        still ends on it.
        """
        left = self.left - (self.reserved if priority > 0 else 0)
        if remaining <= left:
            usable = remaining
        elif left > 0:
            usable = max((start + left) // self.alignment * self.alignment - start, 0)
        else:
            usable = 0
        if request_id == self.oldest_id:
            to_grid = self.alignment - start % self.alignment
            usable = max(usable, min(remaining, to_grid))
        return usable

    def give_back(self, tokens: int) -> None:
        """Return the prefill tokens of a request preempted in this step."""
        self.left += tokens

    def release_reserve(self) -> None:
        """Stop holding budget back for priority-0 prefill."""
        self.reserved = 0

    def take(self, tokens: int, priority: int, request_id: str) -> None:
        """Record `tokens` of prefill scheduled for a request."""
        before = self.left
        self.left -= tokens
        if priority <= 0:
            self.reserved = max(0, self.reserved - tokens)
        if self.left < 0:
            over = min(tokens, -self.left)
            self.overrun += over
            self.overrun_reasons.add(
                OVERRUN_OLDEST
                if request_id == self.oldest_id and tokens > max(before, 0)
                else OVERRUN_SPEC_PADDING
            )


CONTENDED_ENV = "SOM_STEP_PREFILL_CONTENDED"


class ContendedHold:
    """With SOM_STEP_PREFILL_CONTENDED=1 the step pool applies only while other
    work shares the engine: a priority > 0 request is running or waiting, or
    was `SOM_BULK_STEP_HOLD_MS` ago (the bulk guard's hold). A lone owner's
    work is never capped."""

    def __init__(
        self,
        hold_s: float = DEFAULT_HOLD_MS / 1000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.hold_s = hold_s
        self.clock = clock
        self.last_bulk: float | None = None

    @classmethod
    def from_env(cls) -> ContendedHold | None:
        if os.environ.get(CONTENDED_ENV, "").strip() != "1":
            return None
        hold_ms = _read(HOLD_ENV, float, 0)
        return cls(DEFAULT_HOLD_MS / 1000 if hold_ms is None else hold_ms / 1000)

    def active(self, bulk_now: bool) -> bool:
        """Whether the pool applies this step. Call once per step."""
        now = self.clock()
        if bulk_now:
            self.last_bulk = now
            return True
        return self.last_bulk is not None and now - self.last_bulk < self.hold_s
