"""Per-request trace of the shared primary tier's hit path (SOM_POOL_TRACE=1, opt-in).

One JSON record per request per rank, printed by the engine's scheduler process as a
`SOM_POOLTRACE {...}` log line when the request finishes; the deployment's job script can
extract these lines into one JSONL file per rank for offline analysis. Off by default: shared_pool.py builds no tracer, so no hook runs.

The tracer only reads what the manager hooks already see (lookup results, commit, load
prepare/complete) and the connector's request objects. It writes nothing back, and a tracer
error disables tracing instead of reaching the engine. Times are milliseconds since the
request reached the manager (on_new_request); `t_arrive_wall` is the wall clock for joining
with client timestamps. Steps are scheduler iterations (on_schedule_end calls).

See SHARED_POOL.md for how to read a record.
"""

import json
import os
import sys
import time
from collections.abc import Callable
from typing import Any

PREFIX = "SOM_POOLTRACE "
MAX_TRAJECTORY = (
    24  # [step, ms, computed] points kept per request, until its first token
)
DRAFT_WINDOW = (
    2048  # prefix_draft_patch.DRAFT_WINDOW: the drafter reads this many tokens
)


def enabled(env: dict[str, str] | None = None) -> bool:
    return (os.environ if env is None else env).get("SOM_POOL_TRACE") == "1"


def lab_rid(rank: int, index: int) -> str:
    """Request id a direct client sends as X-Request-Id under SOM_POOL_TRACE=1."""
    return f"solo-r{rank}-i{index}"


def emit_log(record: dict[str, Any]) -> None:
    print(PREFIX + json.dumps(record, sort_keys=True), flush=True)


def draft_cold_tokens(
    hit_tokens: int, prompt_tokens: int, window: int = DRAFT_WINDOW
) -> int:
    """Tokens of the drafter's window a hit leaves without KV (prefix_draft_patch.py)."""
    return max(0, hit_tokens - max(0, prompt_tokens - window))


class PoolTrace:
    def __init__(
        self,
        rank: int,
        row_bytes: int = 0,
        draft_cold: bool = False,
        emit: Callable[[dict[str, Any]], None] = emit_log,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ):
        self.rank, self.row_bytes, self.draft_cold = rank, row_bytes, draft_cold
        self.emit, self.clock, self.wall = emit, clock, wall
        self.step = 0
        self.live: dict[str, dict[str, Any]] = {}
        self.failed = False

    @classmethod
    def from_env(cls, rank: int, row_bytes: int, env: dict[str, str] | None = None):
        env = os.environ if env is None else env
        if not enabled(env):
            return None
        return cls(rank, row_bytes, env.get("SOM_PREFIX_DRAFT_COLD") == "1")

    # --- plumbing ---

    def _ms(self, rec: dict[str, Any]) -> float:
        return round((self.clock() - rec["t0"]) * 1000, 3)

    def _record(self, req_id: str) -> dict[str, Any] | None:
        return self.live.get(req_id)

    def _guard(self, fn, *args) -> None:
        if self.failed:
            return
        try:
            fn(*args)
        except Exception as error:  # a tracer must never reach the engine
            self.failed = True
            self.live.clear()
            print(f"SOM_POOLTRACE disabled: {error!r}", file=sys.stderr, flush=True)

    # --- hooks (each guarded) ---

    def arrive(self, req_id: str, prompt_tokens: int) -> None:
        self._guard(self._arrive, req_id, prompt_tokens)

    def _arrive(self, req_id, prompt_tokens):
        if req_id in self.live:
            return  # a preempted request is walked again; keep the first arrival
        self.live[req_id] = dict(
            req_id=req_id,
            rank=self.rank,
            prompt_tokens=prompt_tokens,
            t0=self.clock(),
            t_arrive_wall=round(self.wall(), 6),
            step_arrive=self.step,
            lookups=0,
            lookup_polls=0,
            poll_step=-1,
            poll=[0, 0, 0],  # HIT, HIT_PENDING, MISS of the current poll's walk
            last_poll=[0, 0, 0],
            t_first_lookup_ms=None,
            pending_polls=0,
            t_first_pending_ms=None,
            t_all_ready_ms=None,
            hits_peer=0,
            hits_own=0,
            commits=0,
            commit_outcomes={},
            trajectory=[],
            first_token=False,
        )

    def lookup(self, req_id: str, result: str, writer_is_peer: bool | None) -> None:
        self._guard(self._lookup, req_id, result, writer_is_peer)

    def _lookup(self, req_id, result, writer_is_peer):
        rec = self._record(req_id)
        if rec is None:
            return
        now = self._ms(rec)
        if rec["t_first_lookup_ms"] is None:
            rec["t_first_lookup_ms"] = now
        if rec["poll_step"] != self.step:
            self._close_poll(rec)
            rec["poll_step"] = self.step
            rec["lookup_polls"] += 1
            rec["poll_t_ms"] = now
        rec["lookups"] += 1
        index = {"HIT": 0, "HIT_PENDING": 1, "MISS": 2}.get(result)
        if index is not None:
            rec["poll"][index] += 1
        if result == "HIT" and writer_is_peer is not None:
            rec["hits_peer" if writer_is_peer else "hits_own"] += 1

    def _close_poll(self, rec) -> None:
        """Fold the finished walk into the record: a poll with a pending key is one wait."""
        hit, pending, miss = rec["poll"]
        if hit or pending or miss:
            rec["last_poll"] = list(rec["poll"])
            if pending:
                rec["pending_polls"] += 1
                if rec["t_first_pending_ms"] is None:
                    rec["t_first_pending_ms"] = rec.get("poll_t_ms")
            elif hit and rec["t_all_ready_ms"] is None:
                rec["t_all_ready_ms"] = rec.get("poll_t_ms")
        rec["poll"] = [0, 0, 0]

    def commit(
        self,
        req_id: str,
        outcome: str,
        keys: int,
        hit_tokens: int,
        pending_keys: int,
        local_tokens: int | None,
    ) -> None:
        self._guard(
            self._commit, req_id, outcome, keys, hit_tokens, pending_keys, local_tokens
        )

    def _commit(self, req_id, outcome, keys, hit_tokens, pending_keys, local_tokens):
        rec = self._record(req_id)
        if rec is None:
            return
        rec["commits"] += 1
        counts = rec["commit_outcomes"]
        counts[outcome] = counts.get(outcome, 0) + 1
        if outcome == "ok":
            rec["t_commit_ms"] = self._ms(rec)
            rec["commit_keys"] = keys
            rec["host_hit_tokens"] = hit_tokens
            rec["commit_pending_keys"] = pending_keys
            rec["local_hit_tokens"] = local_tokens

    def load_prepared(self, req_id: str, keys: int) -> None:
        self._guard(self._load_prepared, req_id, keys)

    def _load_prepared(self, req_id, keys):
        rec = self._record(req_id)
        if rec is None:
            return
        rec["t_load_prepared_ms"] = self._ms(rec)
        rec["step_load_prepared"] = self.step
        rec["load_keys"] = rec.get("load_keys", 0) + keys
        rec["load_bytes"] = rec["load_keys"] * self.row_bytes

    def load_complete(self, req_id: str, keys: int) -> None:
        self._guard(self._load_complete, req_id, keys)

    def _load_complete(self, req_id, keys):
        rec = self._record(req_id)
        if rec is None:
            return
        rec["t_load_complete_ms"] = self._ms(rec)
        rec["steps_load"] = self.step - rec.get("step_load_prepared", self.step)
        rec["load_keys_done"] = rec.get("load_keys_done", 0) + keys

    def schedule_end(self) -> None:
        self.step += 1

    def observe(self, states: dict[str, tuple[int, int]]) -> None:
        """states: req_id -> (num_computed_tokens, num_output_tokens) for live requests."""
        self._guard(self._observe, states)

    def _observe(self, states):
        for req_id, (computed, outputs) in states.items():
            rec = self._record(req_id)
            if rec is None or rec["first_token"]:
                continue
            ms = self._ms(rec)
            path = rec["trajectory"]
            if len(path) < MAX_TRAJECTORY and (not path or path[-1][2] != computed):
                path.append([self.step - rec["step_arrive"], ms, computed])
            if outputs > 0:
                rec["first_token"] = True
                rec["t_first_token_ms"] = ms
                rec["steps_to_first_token"] = self.step - rec["step_arrive"]
                rec["computed_at_first_token"] = computed

    def finish(self, req_id: str, computed: int | None = None) -> None:
        self._guard(self._finish, req_id, computed)

    def _finish(self, req_id, computed):
        rec = self.live.pop(req_id, None)
        if rec is None:
            return
        self._close_poll(rec)
        hit = rec.get("host_hit_tokens", 0) + (rec.get("local_hit_tokens") or 0)
        prompt = rec["prompt_tokens"]
        rec["hit_tokens_total"] = hit
        # Target tokens the prefill still had to compute; the drafter stores context KV for
        # exactly the tokens the target computes (dflash speculator), so it equals this.
        rec["prefill_target_tokens"] = max(0, prompt - hit)
        rec["prefill_draft_tokens"] = rec["prefill_target_tokens"]
        rec["draft_cold"] = self.draft_cold
        rec["draft_cold_window_tokens"] = (
            draft_cold_tokens(hit, prompt) if self.draft_cold and hit else 0
        )
        rec["steps_total"] = self.step - rec["step_arrive"]
        rec["t_finish_ms"] = self._ms(rec)
        rec["computed_at_finish"] = computed
        for private in ("t0", "poll", "poll_step", "poll_t_ms"):
            rec.pop(private, None)
        self.emit(rec)
