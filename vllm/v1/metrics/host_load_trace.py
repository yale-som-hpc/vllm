# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Timing of host-KV restores, for the step log (SOM_STEP_LOG). Logging only.

The offloading connector's scheduler side records what it does for each request
that reads the host tier; `StepLog` drains it into the `step` and `req` rows.
The stages of a restore, in order:

1. re-polling: `get_num_new_matched_tokens` returned None, once per step, because
   a transfer of the request was in flight (`inflight`), a hit chunk was present but
   not readable (`hit_pending`), a hit chunk was being loaded for another request
   (`sibling_loading`), or the backend's lookup had not converged (`retry`);
   `repoll_ns` is the time from the first None to the call that returned a count;
2. the commit: `manager.commit_hits` (a blocking call to the pool owner);
3. the pin: `manager.prepare_load`, when the load is built (another owner call);
4. the transfer: from the step that submitted the load job to the output that
   reported it finished by every worker;
5. finish to first scheduled: from that report to the step that first scheduled
   the request (the step log computes it).

Times are `clock()` ns. Counts and times of several loads of one request add.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

POLL_REASONS = ("inflight", "hit_pending", "sibling_loading", "retry", "other")

STEP_FIELDS = (
    "host_load_blocks",
    "host_load_bytes",
    "host_load_done_blocks",
    "host_loads_inflight",
)
REQUEST_FIELDS = (
    *(f"host_polls_{reason}" for reason in POLL_REASONS),
    "host_repoll_ns",
    "host_commit_calls",
    "host_commit_ns",
    "host_pin_ns",
    "host_loads",
    "host_load_req_blocks",
    "host_load_req_bytes",
    "host_load_sync",
    "host_transfer_ns",
)


@dataclass(slots=True)
class _Request:
    polls: dict[str, int] = field(default_factory=dict)
    poll_start_ns: int | None = None
    repoll_ns: int = 0
    commit_calls: int = 0
    commit_ns: int = 0
    pin_ns: int = 0
    loads: int = 0
    blocks: int = 0
    bytes: int = 0
    sync_loads: int = 0
    transfer_ns: int = 0
    finish_ns: int | None = None  # of the last load


@dataclass(slots=True)
class _Job:
    req_id: str
    blocks: int
    submit_ns: int


class HostLoadTrace:
    def __init__(self, clock: Callable[[], int] = time.monotonic_ns):
        self.clock = clock
        self._requests: dict[str, _Request] = {}
        self._jobs: dict[int, _Job] = {}
        self._blocks = self._bytes = self._done_blocks = 0

    def _request(self, req_id: str) -> _Request:
        state = self._requests.get(req_id)
        if state is None:
            state = self._requests[req_id] = _Request()
        return state

    # Connector scheduler side -------------------------------------------

    def poll(self, req_id: str, reason: str) -> None:
        """`get_num_new_matched_tokens` asked the scheduler to ask again."""
        state = self._request(req_id)
        reason = reason if reason in POLL_REASONS else "other"
        state.polls[reason] = state.polls.get(reason, 0) + 1
        if state.poll_start_ns is None:
            state.poll_start_ns = self.clock()

    def polled_out(self, req_id: str) -> None:
        """The request got a count (a hit or none): its re-polling is over."""
        state = self._requests.get(req_id)
        if state is not None and state.poll_start_ns is not None:
            state.repoll_ns += self.clock() - state.poll_start_ns
            state.poll_start_ns = None

    def commit(self, req_id: str, elapsed_ns: int) -> None:
        state = self._request(req_id)
        state.commit_calls += 1
        state.commit_ns += elapsed_ns

    def pin(self, req_id: str, elapsed_ns: int) -> None:
        self._request(req_id).pin_ns += elapsed_ns

    def submit(
        self, req_id: str, job_id: int, blocks: int, nbytes: int, sync: bool
    ) -> None:
        """A load job was built; its blocks go to the workers with this step."""
        state = self._request(req_id)
        state.loads += 1
        state.blocks += blocks
        state.bytes += nbytes
        state.sync_loads += sync
        self._blocks += blocks
        self._bytes += nbytes
        self._jobs[job_id] = _Job(req_id, blocks, self.clock())

    def finish(self, job_id: int) -> None:
        """Every worker reported the load job finished (or failed)."""
        job = self._jobs.pop(job_id, None)
        if job is None:
            return
        now = self.clock()
        self._done_blocks += job.blocks
        state = self._requests.get(job.req_id)  # gone if the request was taken
        if state is not None:
            state.transfer_ns += now - job.submit_ns
            state.finish_ns = now

    def drop_jobs(self) -> None:
        """A cache reset discarded every in-flight job; no completion will come."""
        self._jobs.clear()

    # Step log side -------------------------------------------------------

    def take_step(self) -> dict[str, int]:
        """Since the previous call: blocks and (estimated, per worker) bytes of
        loads submitted, blocks of loads that finished; loads in flight now."""
        row = dict(
            host_load_blocks=self._blocks,
            host_load_bytes=self._bytes,
            host_load_done_blocks=self._done_blocks,
            host_loads_inflight=len(self._jobs),
        )
        self._blocks = self._bytes = self._done_blocks = 0
        return row

    def take_request(self, req_id: str) -> tuple[dict[str, int], int | None] | None:
        """The request's fields and the clock of its last load's finish, or None
        if it never touched the host tier. Forgets the request."""
        state = self._requests.pop(req_id, None)
        if state is None:
            return None
        if state.poll_start_ns is not None:
            state.repoll_ns += self.clock() - state.poll_start_ns
        fields = {f"host_polls_{r}": state.polls.get(r, 0) for r in POLL_REASONS}
        fields.update(
            host_repoll_ns=state.repoll_ns,
            host_commit_calls=state.commit_calls,
            host_commit_ns=state.commit_ns,
            host_pin_ns=state.pin_ns,
            host_loads=state.loads,
            host_load_req_blocks=state.blocks,
            host_load_req_bytes=state.bytes,
            host_load_sync=state.sync_loads,
            host_transfer_ns=state.transfer_ns,
        )
        return fields, state.finish_ns
