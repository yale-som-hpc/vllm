# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Passive per-step and per-request logging for fitting a step-time model.

Off unless SOM_STEP_LOG=<path> is set; the scheduler then holds no logger and
pays one `is None` check per step. With it, the scheduler appends small tuples
to a deque on the engine thread and a daemon thread encodes and writes them
every half second. Nothing here reads the GPU or waits for it.

Files, all JSON lines of numbers and short strings, never prompts or tokens:

* `<path>`: rows of type `meta` (once), `step`, `req` and `gpu`.
* `<path>.join`: one row per step, `reqs` listing every request in it as
  [request_id, phase, q, h, emitted]. This is the join table for the pilot.

A step is keyed by (rank, epoch, it). `it` counts steps that scheduled tokens.
`start_ns` is when `schedule()` was entered, `ready_ns` when the step's output reached
the scheduler, and `end_ns` when the scheduler finished processing it, so
`end_ns - ready_ns` is scheduler CPU time. With async scheduling the next step's
`start_ns` falls inside the
previous step. In a saturated period fit step time on the gap between consecutive
`ready_ns`, or on the `gpu` rows' `elapsed_ms`, not on `end_ns - start_ns`. Times are
`time.monotonic_ns()` of the engine process; `epoch` is its wall-clock start in ns, so a
restarted engine never repeats a key. Every row goes through one bounded queue;
rows that cannot be queued or encoded are counted in `StepLog.dropped`.

q is the tokens scheduled for a request in the step, h the tokens it had
computed before the step. A request is prefill if it is new to the batch or
still has prompt to compute (the definition in `iteration_workload`), else
decode. The exact prefill pair sum is sum(q*h) + (sum(q*q) + sum(q)) / 2.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request

ENV = "SOM_STEP_LOG"
FLUSH_S = 0.5
MAX_QUEUED = (
    200_000  # rows held while the disk is slow; beyond it rows are dropped and counted
)
MAX_OPEN_STEPS = 4096

# The gateway sends a uuid (uuid4, or uuid5 under SOM_LOOP=shadow) as the request
# id. The chat endpoint prefixes it with "chatcmpl-", appends "_<i>" to each of
# n > 1 choices, and the engine core appends "-<8 hex>".
_GATEWAY_ID = re.compile(
    r"^(?:chatcmpl-)?([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
    r"(?:_(\d+))?(?:-[0-9a-f]{8})?$"
)


def parse_request_id(engine_id: str) -> tuple[str, int | None, bool]:
    """(the id the gateway sent, the n > 1 choice index, whether the id was recognized).
    An unrecognized id is returned as it is, and the row says so."""
    match = _GATEWAY_ID.match(engine_id)
    if match is None:
        return engine_id, None, False
    child = match.group(2)
    return match.group(1), None if child is None else int(child), True


def gateway_request_id(engine_id: str) -> str:
    return parse_request_id(engine_id)[0]


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _encode(row: Any) -> bytes | None:
    """One JSON line, or None if the row cannot be encoded (counted as dropped)."""
    try:
        return json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    except (TypeError, ValueError):
        return None


@dataclass(slots=True)
class _Open:
    """A scheduled step waiting for its output."""

    row: dict[str, Any]
    reqs: list[list[Any]]  # [id, phase, q, h, emitted]
    spec: dict[str, int]  # request id -> scheduled draft positions


@dataclass(slots=True)
class _Req:
    gateway_id: str
    child: int | None
    parsed: bool
    enqueue_ns: int
    first_scheduled_ns: int | None = None
    first_token_ns: int | None = None
    local_tokens: int | None = None
    external_tokens: int | None = None
    prefill_q: int = 0
    replay_tokens: int = 0
    steps: int = 0


@dataclass
class StepLog:
    path: str
    rank: int = 0
    clock: Callable[[], int] = time.monotonic_ns
    epoch: int = field(default_factory=time.time_ns)
    dropped: int = 0

    def __post_init__(self) -> None:
        self.pid = os.getpid()
        self.iteration = 0
        self.preemptions = 0  # since the last scheduled step
        self._rows: deque[Any] = deque()
        self._joins: deque[Any] = deque()
        self._open: dict[int, _Open] = {}
        self._reqs: dict[str, _Req] = {}
        self._wake = threading.Event()
        self._stop = False
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
        self._fd = os.open(self.path, flags, 0o600)
        self._join_fd = os.open(self.path + ".join", flags, 0o600)
        self.put(
            dict(
                type="meta",
                rank=self.rank,
                epoch=self.epoch,
                pid=self.pid,
                wall_ns=time.time_ns(),
                mono_ns=self.clock(),
                clock="monotonic_ns",
                fork_commit=os.environ.get("SOM_FORK_COMMIT"),
            )
        )
        self._thread = threading.Thread(target=self._run, name="step-log", daemon=True)
        self._thread.start()

    @classmethod
    def from_env(cls) -> StepLog | None:
        path = os.environ.get(ENV)
        if not path:
            return None
        return cls(path, rank=int(os.environ.get("SOM_RANK", "0")))

    # Engine thread -------------------------------------------------------

    def put(self, row: Any, join: bool = False) -> None:
        """Queue a row for the writer. One bound covers every kind of row."""
        if len(self._rows) + len(self._joins) >= MAX_QUEUED:
            self.dropped += 1
        else:
            (self._joins if join else self._rows).append(row)

    def on_enqueue(self, request: Request) -> None:
        gateway_id, child, parsed = parse_request_id(request.request_id)
        self._reqs[request.request_id] = _Req(gateway_id, child, parsed, self.clock())

    def on_replay(self, request: Request, tokens: int) -> None:
        """Hit tokens the scheduler recomputes by design (DSV41 prefix replay)."""
        state = self._reqs.get(request.request_id)
        if state is not None:
            state.replay_tokens += tokens

    def on_admit(self, request: Request, local: int, external: int) -> None:
        """Tokens found in the GPU prefix cache and loaded from the host tier."""
        state = self._reqs.get(request.request_id)
        if state is not None:
            state.local_tokens, state.external_tokens = local, external

    def on_preempt(self) -> None:
        self.preemptions += 1

    def on_schedule(
        self,
        start_ns: int,
        scheduler_output: SchedulerOutput,
        new_requests: Iterable[Request],
        running_requests: Iterable[Request],
        free_blocks: int,
        num_running: int,
        num_waiting: int,
        guard_active: bool | None = None,
        bulk_deferred: int = 0,
        bulk_admits_blocked: int = 0,
        prefill_capped: bool = False,
        prefill_deferred_tokens: int = 0,
        prefill_overrun: int = 0,
        prefill_overrun_reason: str | None = None,
    ) -> None:
        """Call after the output is built and before computed tokens advance."""
        tokens = scheduler_output.num_scheduled_tokens
        if not tokens:
            return
        now = self.clock()
        spec = scheduler_output.scheduled_spec_decode_tokens
        reqs: list[list[Any]] = []
        n_prefill = sum_q = sum_qh = sum_q2 = 0
        n_decode = sum_ctx = sum_decode_q = spec_positions = 0
        for requests, is_new in ((new_requests, True), (running_requests, False)):
            for request in requests:
                rid = request.request_id
                q = tokens[rid]
                h = request.num_computed_tokens
                state = self._reqs.get(rid)
                if state is not None:
                    state.steps += 1
                    if state.first_scheduled_ns is None:
                        state.first_scheduled_ns = start_ns
                if is_new or request.is_prefill_chunk:
                    n_prefill += 1
                    sum_q += q
                    sum_qh += q * h
                    sum_q2 += q * q
                    if state is not None:
                        state.prefill_q += q
                    reqs.append([rid, "prefill", q, h, None])
                else:
                    n_decode += 1
                    sum_ctx += h
                    sum_decode_q += q
                    spec_positions += len(spec.get(rid, ()))
                    reqs.append([rid, "decode", q, h, None])
        row = dict(
            type="step",
            rank=self.rank,
            epoch=self.epoch,
            pid=self.pid,
            it=self.iteration,
            start_ns=start_ns,
            sched_ns=now,
            ready_ns=None,
            end_ns=None,
            n_prefill=n_prefill,
            sum_q=sum_q,
            pair_sum=sum_qh + (sum_q2 + sum_q) // 2,
            sum_qh=sum_qh,
            sum_q2=sum_q2,
            n_decode=n_decode,
            sum_decode_ctx=sum_ctx,
            decode_q=sum_decode_q,
            spec_scheduled=spec_positions,
            spec_accepted=None,
            emitted=None,
            free_blocks=free_blocks,
            preemptions=self.preemptions,
            running=num_running,
            waiting=num_waiting,
            guard_active=guard_active,
            bulk_deferred=bulk_deferred,
            bulk_admits_blocked=bulk_admits_blocked,
            prefill_capped=prefill_capped,
            prefill_deferred_tokens=prefill_deferred_tokens,
            prefill_overrun=prefill_overrun,
            prefill_overrun_reason=prefill_overrun_reason,
            host_load_blocks=None,
            host_load_bytes=None,
        )
        self.iteration += 1
        self.preemptions = 0
        if len(self._open) >= MAX_OPEN_STEPS:
            self._open.pop(next(iter(self._open)))
        self._open[id(scheduler_output)] = _Open(
            row, reqs, {rid: len(ids) for rid, ids in spec.items()}
        )

    def on_output(
        self,
        scheduler_output: SchedulerOutput,
        output: ModelRunnerOutput,
        ready_ns: int,
    ) -> None:
        """Call after the step's output was processed; `ready_ns` is the clock when the
        output arrived, before the scheduler processed it."""
        end_ns = self.clock()
        step = self._open.pop(id(scheduler_output), None)
        for record in getattr(output, "iteration_records", ()):
            self.put(
                dict(
                    type="gpu",
                    rank=self.rank,
                    epoch=self.epoch,
                    gpu_it=record.iteration_index,
                    elapsed_ms=_finite(record.elapsed_ms),
                    is_dummy=record.is_dummy,
                    n_ctx_tokens=record.num_ctx_tokens,
                    n_gen_tokens=record.num_generation_tokens,
                    seen_ns=end_ns,
                )
            )
        if step is None:
            return
        sampled = output.sampled_token_ids
        index = {rid: i for i, rid in enumerate(output.req_ids)} if sampled else {}
        emitted = accepted = 0
        for entry in step.reqs:
            rid = entry[0]
            i = index.get(rid)
            count = len(sampled[i]) if i is not None else 0
            entry[4] = count
            emitted += count
            if rid in step.spec and count:
                accepted += max(count - 1, 0)
            state = self._reqs.get(rid)
            if count and state is not None and state.first_token_ns is None:
                state.first_token_ns = end_ns
        step.row["ready_ns"] = ready_ns
        step.row["end_ns"] = end_ns
        step.row["emitted"] = emitted
        step.row["spec_accepted"] = accepted if step.spec else None
        self.put(step.row)
        key = (self.rank, self.epoch, step.row["it"])
        self.put((key, step.reqs), join=True)

    def on_finish(self, request: Request, unfinished: bool = False) -> None:
        """The request's row; at shutdown, running requests get one without a finish."""
        state = self._reqs.pop(request.request_id, None)
        if state is None:
            return
        prompt = request.num_prompt_tokens
        cached = (state.local_tokens or 0) + (state.external_tokens or 0)
        known = state.local_tokens is not None
        self.put(
            dict(
                type="req",
                rank=self.rank,
                epoch=self.epoch,
                request_id=state.gateway_id,
                id_parsed=state.parsed,
                child=state.child,
                engine_request_id=request.request_id,
                enqueue_ns=state.enqueue_ns,
                first_scheduled_ns=state.first_scheduled_ns,
                first_token_ns=state.first_token_ns,
                finish_ns=None if unfinished else self.clock(),
                prompt_tokens=prompt,
                output_tokens=request.num_output_tokens,
                local_tokens=state.local_tokens,
                external_tokens=state.external_tokens,
                # Prompt (and re-prefilled output) tokens computed beyond the first
                # admission's share: preemption recompute and the last-token recompute.
                recomputed_tokens=(
                    max(0, state.prefill_q - (prompt - cached)) if known else None
                ),
                prefill_q=state.prefill_q,
                # Hit tokens replayed by design; recomputed_tokens includes them.
                replay_tokens=state.replay_tokens,
                steps=state.steps,
                preemptions=request.num_preemptions,
                status=request.status.name,
            )
        )

    # Writer thread -------------------------------------------------------

    def _run(self) -> None:
        while not self._stop:
            self._wake.wait(FLUSH_S)
            self.flush()

    def flush(self) -> None:
        """Write what is queued. Never raises: a row that cannot be encoded or
        written is counted in `dropped`, and the rest of the batch goes out."""
        try:
            rows = [self._rows.popleft() for _ in range(len(self._rows))]
            joins = [self._joins.popleft() for _ in range(len(self._joins))]
            self._write(self._fd, rows)
            self._write(
                self._join_fd,
                [
                    dict(rank=key[0], epoch=key[1], it=key[2], reqs=reqs)
                    for key, reqs in joins
                ],
            )
        except Exception:
            self.dropped += 1

    def _write(self, fd: int, rows: list[Any]) -> None:
        lines = [_encode(row) for row in rows]
        self.dropped += sum(line is None for line in lines)
        data = b"".join(line for line in lines if line is not None)
        try:
            while data:
                data = data[os.write(fd, data) :]
        except OSError:
            self.dropped += len(lines)  # a full disk must not fail steps

    def close(self) -> None:
        if self._stop:
            return
        self._stop = True
        self._wake.set()
        self._thread.join(timeout=5)
        self.flush()
        os.close(self._fd)
        os.close(self._join_fd)
