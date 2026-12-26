# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SOM_STEP_PREFILL_BUDGET: one cap on the prefill tokens of any step that has
a decode, priority 0 included."""

import json

import pytest

from vllm.v1.core.sched.output import SchedulerOutput  # noqa: F401
from vllm.v1.outputs import ModelRunnerOutput

from .test_bulk_step_guard import BULK, CHAT, add, total
from .utils import create_requests, create_scheduler


def make(monkeypatch, step=None, bulk=None, **kwargs):
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    for name, value in (
        ("SOM_STEP_PREFILL_BUDGET", step),
        ("SOM_BULK_STEP_BUDGET", bulk),
        ("SOM_BULK_STEP_DECODES", None),
        ("SOM_BULK_STEP_HOLD_MS", None),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, str(value))
    scheduler = create_scheduler(
        max_num_seqs=64,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        scheduling_policy="priority",
        **kwargs,
    )
    last = {}

    def run():
        prefilling = {
            rid
            for rid, r in scheduler.requests.items()
            if r.num_computed_tokens < r.num_prompt_tokens
        }
        output = scheduler.schedule()
        last["prefill"] = {
            rid: n
            for rid, n in output.num_scheduled_tokens.items()
            if rid in prefilling
        }
        ids = list(output.num_scheduled_tokens)
        sampled = [
            [0]
            if scheduler.requests[rid].num_computed_tokens
            >= (scheduler.requests[rid].num_tokens)
            else []
            for rid in ids
        ]
        scheduler.update_from_output(
            output, ModelRunnerOutput(req_ids=ids, sampled_token_ids=sampled)
        )
        return output.num_scheduled_tokens

    run.last = last
    return scheduler, run


def prefill_total(run):
    return sum(run.last["prefill"].values())


def trace(monkeypatch, step):
    scheduler, run = make(monkeypatch, step=step)
    add(scheduler, "chat", 2, 300, CHAT)
    add(scheduler, "bulk", 4, 900, BULK)
    return [run() for _ in range(8)]


def test_unset_is_identical(monkeypatch):
    base = trace(monkeypatch, None)
    assert make(monkeypatch)[0].step_prefill_budget is None
    assert trace(monkeypatch, 100000) == base


@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_bad_values_are_rejected(monkeypatch, value):
    monkeypatch.setenv("SOM_STEP_PREFILL_BUDGET", value)
    with pytest.raises(ValueError, match="SOM_STEP_PREFILL_BUDGET"):
        create_scheduler(scheduling_policy="priority")


def test_budget_must_cover_one_mamba_block(monkeypatch):
    scheduler, _ = make(
        monkeypatch, step=1000, block_size=1216, enable_prefix_caching=True
    )
    scheduler._validate_step_prefill_budget()  # no Mamba split: any budget fits
    scheduler.need_mamba_block_aligned_split = True
    with pytest.raises(ValueError, match="SOM_STEP_PREFILL_BUDGET"):
        scheduler._validate_step_prefill_budget()
    scheduler.step_prefill_budget = 1216
    scheduler._validate_step_prefill_budget()


def test_long_interactive_prompt_is_spread_while_a_decode_runs(monkeypatch):
    scheduler, run = make(monkeypatch, step=1700)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "agent", 1, 6000, CHAT, max_tokens=1)
    chunks = []
    for _ in range(6):
        scheduled = run()
        chunks.append(prefill_total(run))
        assert scheduled["chat0"] == 1  # the decode is never held back
        if "agent0" not in scheduler.requests:
            break
    assert chunks[:4] == [1700, 1700, 1700, 900]
    assert "agent0" not in scheduler.requests


def test_no_cap_without_a_decode(monkeypatch):
    scheduler, run = make(monkeypatch, step=1700)
    add(scheduler, "agent", 1, 6000, CHAT, max_tokens=1)
    assert run()["agent0"] == 6000


def test_bulk_guard_and_step_budget_are_one_pool(monkeypatch):
    scheduler, run = make(monkeypatch, step=1700, bulk=1000)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    add(scheduler, "bulk", 1, 3000, BULK, max_tokens=1)
    run()
    assert total(run.last["prefill"], "bulk") == 1000  # the tighter bulk pool
    add(scheduler, "agent", 1, 3000, CHAT, max_tokens=1)
    run()
    # Priority 0 takes the step's budget before the running bulk chunk.
    assert run.last["prefill"] == {"agent0": 1700}
    run()
    assert run.last["prefill"]["agent0"] == 1300
    assert total(run.last["prefill"], "bulk") == 400  # 1700 less agent0
    for _ in range(4):
        run()
        assert prefill_total(run) <= 1700
        assert total(run.last["prefill"], "bulk") <= 1000


def test_step_budget_binds_when_tighter_than_the_bulk_guard(monkeypatch):
    scheduler, run = make(monkeypatch, step=500, bulk=1000)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "bulk", 1, 3000, BULK, max_tokens=1)
    run()
    assert total(run.last["prefill"], "bulk") == 500


def test_oldest_interactive_prompt_progresses_past_the_budget(monkeypatch, tmp_path):
    path = tmp_path / "s.jsonl"
    monkeypatch.setenv("SOM_STEP_LOG", str(path))
    scheduler, run = make(monkeypatch, step=1700)
    scheduler.prefill_chunk_alignment = 64
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "young", 1, 4000, CHAT, max_tokens=1)
    run()  # young takes the whole budget
    add(scheduler, "old", 1, 3000, CHAT, max_tokens=1)
    scheduler.requests["old0"].arrival_time = (
        scheduler.requests["young0"].arrival_time - 1
    )
    run()
    # young is ahead in the running list and spends the budget; old still gets
    # one aligned chunk.
    assert run.last["prefill"]["young0"] == 1664
    assert run.last["prefill"]["old0"] == 64
    scheduler.step_log.close()
    steps = [
        r for r in map(json.loads, path.read_text().splitlines()) if r["type"] == "step"
    ]
    last = steps[-1]
    assert last["prefill_capped"] is True
    assert last["prefill_deferred_tokens"] > 0
    assert last["prefill_overrun"] == 64 - (1700 - 1664)
    assert last["prefill_overrun_reason"] == "oldest_interactive_progress"
    assert steps[0]["prefill_capped"] is False
    assert steps[0]["prefill_overrun"] == 0


def test_one_token_remainder_is_padded_not_starved(monkeypatch):
    # A full prefix hit leaves 1 token, which a spec-decode scheduler pads to
    # 1 + num_spec. The cap must not clip it below the padding.
    scheduler, run = make(monkeypatch, step=600, enable_prefix_caching=True)
    first, second = create_requests(
        num_requests=2,
        num_tokens=97,
        same_prompt=True,
        max_tokens=1,
        req_ids=["a", "b"],
    )
    first.priority = second.priority = CHAT
    scheduler.add_request(first)
    run()  # no decode: a prefills and finishes
    add(scheduler, "chat", 1, 16, CHAT)
    run()
    scheduler.num_spec_tokens = 8
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.add_request(second)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens["b"] == 9


def mamba_scheduler(monkeypatch, step=1700):
    scheduler, run = make(
        monkeypatch,
        step=step,
        block_size=1216,
        enable_prefix_caching=True,
    )
    # The real Mamba split (block size 1216) decides where chunks may end.
    scheduler.need_mamba_block_aligned_split = True
    assert scheduler.prefill_chunk_alignment == 1
    return scheduler, run


def test_mamba_chunks_end_on_block_boundaries_under_the_cap(monkeypatch):
    scheduler, run = mamba_scheduler(monkeypatch)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "agent", 1, 6000, CHAT, max_tokens=1)
    chunks = []
    while "agent0" in scheduler.requests:
        run()
        chunks.append(run.last["prefill"]["agent0"])
    assert chunks == [1216, 1216, 1216, 1216, 1136]


def test_capped_prompt_that_splits_to_zero_does_not_block_later_requests(
    monkeypatch,
):
    scheduler, run = mamba_scheduler(monkeypatch)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "first", 1, 6000, CHAT, max_tokens=1)
    run()  # first: 1216 and now runs as a prefill
    add(scheduler, "big", 1, 3000, CHAT, max_tokens=1)
    add(scheduler, "small", 1, 200, CHAT, max_tokens=1)
    for request in ("big0", "small0"):
        scheduler.requests[request].arrival_time = (
            scheduler.requests["first0"].arrival_time + 1
        )
    run()
    # first takes 1216, leaving 484: below a block for big, enough for small.
    assert run.last["prefill"]["first0"] == 1216
    assert "big0" not in run.last["prefill"]
    assert run.last["prefill"]["small0"] == 200


def test_oldest_gets_a_whole_block_past_a_small_remainder(monkeypatch, tmp_path):
    path = tmp_path / "s.jsonl"
    monkeypatch.setenv("SOM_STEP_LOG", str(path))
    scheduler, run = mamba_scheduler(monkeypatch)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "young", 1, 6000, CHAT, max_tokens=1)
    run()
    # A prompt of its own: no prefix hit from young's cached blocks.
    old = create_requests(
        num_requests=2, num_tokens=3000, max_tokens=1, req_ids=["x", "old0"]
    )[1]
    old.priority = CHAT
    scheduler.add_request(old)
    old.arrival_time = scheduler.requests["young0"].arrival_time - 1
    run()
    assert run.last["prefill"] == {"young0": 1216, "old0": 1216}
    scheduler.step_log.close()
    last = [
        r for r in map(json.loads, path.read_text().splitlines()) if r["type"] == "step"
    ][-1]
    assert last["prefill_overrun"] == 1216 - (1700 - 1216)
    assert last["prefill_overrun_reason"] == "oldest_interactive_progress"
    while scheduler.requests.keys() - {"chat0"}:
        run()  # everything still finishes


def test_guarantee_ends_on_the_boundary_from_an_unaligned_start():
    from vllm.v1.core.sched.step_prefill_budget import StepPrefillPool

    # A prefix hit left the prompt 64 tokens into a 1216-token block.
    pool = StepPrefillPool(1700, 1216, 3000, "old")
    pool.left = 0
    assert pool.usable(3000, 64, 0, "old") == 1216 - 64
    assert pool.usable(500, 64, 0, "old") == 500  # finishes the prompt
    assert pool.usable(3000, 64, 0, "other") == 0
    pool.left = 1700
    # Partial chunks end on the grid: from 64, 1700 tokens reach 1216 only.
    assert pool.usable(3000, 64, 0, "other") == 1216 - 64
    assert pool.usable(3000, 1216, 0, "other") == 1216


def test_demand_ignores_waiting_requests_that_cannot_run(monkeypatch):
    from vllm.v1.request import RequestStatus

    scheduler, run = make(monkeypatch, step=1700)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "agent", 1, 3000, CHAT, max_tokens=1)
    assert scheduler._interactive_prefill_demand(1700) == (1700, "agent0")
    request = scheduler.requests["agent0"]
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler._interactive_prefill_demand(1700) == (0, None)
    request.status = RequestStatus.WAITING
    scheduler.max_num_active_reqs = len(scheduler.running)
    assert scheduler._interactive_prefill_demand(1700) == (0, None)


def test_parked_interactive_request_does_not_starve_running_bulk(monkeypatch):
    from vllm.v1.request import RequestStatus

    scheduler, run = make(monkeypatch, step=1700)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "bulk", 1, 5000, BULK, max_tokens=1)
    run()
    assert total(run.last["prefill"], "bulk") == 1700
    add(scheduler, "agent", 1, 3000, CHAT, max_tokens=1)
    scheduler.requests["agent0"].status = RequestStatus.WAITING_FOR_REMOTE_KVS
    run()
    assert total(run.last["prefill"], "bulk") == 1700


def test_finishing_decode_does_not_count_as_a_decode(monkeypatch):
    scheduler, run = make(monkeypatch, step=1700)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    scheduler._needs_no_more_steps = lambda request: request.request_id == "chat0"
    add(scheduler, "agent", 1, 6000, CHAT, max_tokens=1)
    assert run()["agent0"] == 6000


def contended(monkeypatch, hold_ms=None):
    monkeypatch.setenv("SOM_STEP_PREFILL_CONTENDED", "1")
    if hold_ms is None:
        monkeypatch.delenv("SOM_BULK_STEP_HOLD_MS", raising=False)
    scheduler, run = make(monkeypatch, step=1700)
    if hold_ms is not None:
        scheduler.step_prefill_contended.hold_s = hold_ms / 1000
    clock = [0.0]
    scheduler.step_prefill_contended.clock = lambda: clock[0]
    return scheduler, run, clock


def test_contended_flag_unset_keeps_the_pool_always_on(monkeypatch):
    monkeypatch.delenv("SOM_STEP_PREFILL_CONTENDED", raising=False)
    assert make(monkeypatch, step=1700)[0].step_prefill_contended is None


def test_lone_interactive_owner_is_never_capped(monkeypatch):
    scheduler, run, _ = contended(monkeypatch)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "agent", 1, 6000, CHAT, max_tokens=1)
    assert run()["agent0"] == 6000


def test_priority_one_request_turns_the_cap_on_and_hold_expires(monkeypatch):
    scheduler, run, clock = contended(monkeypatch, hold_ms=500)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    add(scheduler, "bulk", 1, 20, BULK, max_tokens=1)
    run()
    add(scheduler, "agent", 1, 6000, CHAT, max_tokens=1)
    run()
    assert run.last["prefill"]["agent0"] == 1700  # bulk finished; hold keeps cap
    clock[0] = 0.2
    run()
    assert run.last["prefill"]["agent0"] == 1700
    clock[0] = 1.0  # hold over, no priority > 0 request left
    run()
    assert run.last["prefill"]["agent0"] == 6000 - 3400
    add(scheduler, "agent", 1, 6000, CHAT, max_tokens=1, first=1)
    assert run()["agent1"] == 6000
