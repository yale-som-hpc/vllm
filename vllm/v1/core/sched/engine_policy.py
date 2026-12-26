# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live SOM scheduler knobs: SOM_ENGINE_POLICY_FILE=<path> names a JSON file the
scheduler re-reads between steps, so the knobs change without a restart.

    {"bulk_step_budget": 512, "bulk_step_decodes": null, "step_prefill_budget": 2048}

Keys (all optional): bulk_step_budget, bulk_step_decodes, bulk_step_hold_ms,
step_prefill_budget, step_prefill_contended, bulk_priority_min (the priority at
and above which a request is bulk; default 1), queue_priority_max (priorities at
and above it share one queue order, by arrival; the guard still sees the real
priority; null orders by priority alone). An absent key keeps the current
value; null turns the feature off (null hold_ms restores the default hold, null
bulk_priority_min restores 1). Names and ranges match the SOM_BULK_STEP_*,
SOM_STEP_PREFILL_*, SOM_BULK_PRIORITY_MIN and SOM_QUEUE_PRIORITY_MAX variables,
which supply the startup values. Unset SOM_ENGINE_POLICY_FILE leaves them fixed.

The file is checked with os.stat at most every CHECK_INTERVAL_S and parsed only
when its identity (mtime, inode, size) changes. A file that fails to parse or
validate is rejected whole, logged once, and the last good values stay.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.sched.bulk_step_guard import (
    DEFAULT_BULK_PRIORITY_MIN,
    DEFAULT_HOLD_MS,
)

logger = init_logger(__name__)

POLICY_ENV = "SOM_ENGINE_POLICY_FILE"
CHECK_INTERVAL_S = 0.1


@dataclass(frozen=True)
class SomKnobs:
    bulk_step_budget: int | None = None
    bulk_step_decodes: int | None = None
    bulk_step_hold_ms: float = DEFAULT_HOLD_MS
    step_prefill_budget: int | None = None
    step_prefill_contended: bool = False
    bulk_priority_min: int = DEFAULT_BULK_PRIORITY_MIN
    queue_priority_max: int | None = None

    def as_row(self) -> dict[str, Any]:
        return asdict(self)


def _integer(key: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer or null, got {value!r}")
    if value < minimum:
        raise ValueError(f"{key} must be at least {minimum}, got {value!r}")
    return value


def apply_document(doc: Any, current: SomKnobs) -> SomKnobs:
    """The knobs after applying a parsed policy file; ValueError if invalid."""
    if not isinstance(doc, dict):
        raise ValueError("policy file must be a JSON object")
    changes: dict[str, Any] = {}
    for key, value in doc.items():
        if key in ("bulk_step_budget", "bulk_step_decodes", "step_prefill_budget"):
            changes[key] = None if value is None else _integer(key, value, 1)
        elif key == "bulk_priority_min":
            changes[key] = (
                DEFAULT_BULK_PRIORITY_MIN if value is None else _integer(key, value, 1)
            )
        elif key == "queue_priority_max":
            changes[key] = None if value is None else _integer(key, value, 0)
        elif key == "bulk_step_hold_ms":
            if value is None:
                changes[key] = DEFAULT_HOLD_MS
            elif isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{key} must be a number or null, got {value!r}")
            elif not 0 <= value < float("inf"):
                raise ValueError(f"{key} must be at least 0, got {value!r}")
            else:
                changes[key] = float(value)
        elif key == "step_prefill_contended":
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean or null, got {value!r}")
            changes[key] = bool(value)
        else:
            logger.warning("%s: ignoring unknown key %r", POLICY_ENV, key)
    return replace(current, **changes)


class PolicyFile:
    def __init__(
        self,
        path: str,
        clock: Callable[[], float] = time.monotonic,
        interval_s: float = CHECK_INTERVAL_S,
    ) -> None:
        self.path = path
        self.clock = clock
        self.interval_s = interval_s
        self._checked: float | None = None
        self._seen: tuple[int, int, int] | None = None

    @classmethod
    def from_env(cls) -> PolicyFile | None:
        path = os.environ.get(POLICY_ENV, "").strip()
        return cls(path) if path else None

    def poll(self, force: bool = False) -> tuple[Any, int] | None:
        """(parsed document, mtime_ns) when the file changed since the last
        poll, else None. A file that cannot be read or parsed is logged once and
        reported as unchanged."""
        now = self.clock()
        if (
            not force
            and self._checked is not None
            and now - self._checked < self.interval_s
        ):
            return None
        self._checked = now
        try:
            st = os.stat(self.path)
        except OSError:
            return None
        identity = (st.st_mtime_ns, st.st_ino, st.st_size)
        if identity == self._seen:
            return None
        self._seen = identity
        try:
            with open(self.path, "rb") as f:
                return json.loads(f.read()), st.st_mtime_ns
        except (OSError, ValueError) as e:
            logger.error(
                "%s: cannot read %s, keeping last values: %s", POLICY_ENV, self.path, e
            )
            return None
