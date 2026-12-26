# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SOM_BULK_STEP_BUDGET / SOM_BULK_STEP_DECODES: bulk limits while interactive
work is present."""

from unittest.mock import Mock

import pytest

from tests.v1.kv_connector.unit.utils import create_model_runner_output
from vllm.v1.core.sched.output import SchedulerOutput  # noqa: F401
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler, mock_kv

BULK, CHAT = 1, 0


def make(monkeypatch, budget=None, decodes=None, hold_ms=None, **kwargs):
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    for name, value in (
        ("SOM_BULK_STEP_BUDGET", budget),
        ("SOM_BULK_STEP_DECODES", decodes),
        ("SOM_BULK_STEP_HOLD_MS", hold_ms),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, str(value))
    scheduler = create_scheduler(
        max_num_seqs=64,
        max_model_len=4096,
        max_num_batched_tokens=2048,
        scheduling_policy="priority",
        **kwargs,
    )
    clock = [0.0]
    if scheduler.bulk_guard is not None:
        scheduler.bulk_guard.clock = lambda: clock[0]

    def step():
        prefilling = {
            rid
            for rid, r in scheduler.requests.items()
            if r.priority > 0 and r.num_computed_tokens < r.num_prompt_tokens
        }
        output = scheduler.schedule()
        step.bulk_prefill = sum(
            n for rid, n in output.num_scheduled_tokens.items() if rid in prefilling
        )
        ids = list(output.num_scheduled_tokens)
        sampled = []
        for rid in ids:
            request = scheduler.requests[rid]
            sampled.append(
                [0] if request.num_computed_tokens >= request.num_tokens else []
            )
        scheduler.update_from_output(
            output, ModelRunnerOutput(req_ids=ids, sampled_token_ids=sampled)
        )
        return output.num_scheduled_tokens

    step.bulk_prefill = 0
    return scheduler, step, clock


def add(scheduler, prefix, n, tokens, priority, max_tokens=1000, first=0):
    for request in create_requests(
        num_requests=n,
        num_tokens=tokens,
        max_tokens=max_tokens,
        req_ids=[f"{prefix}{first + i}" for i in range(n)],
    ):
        request.priority = priority
        scheduler.add_request(request)


def total(scheduled, prefix):
    return sum(n for rid, n in scheduled.items() if rid.startswith(prefix))


def schedule_trace(monkeypatch, **env):
    scheduler, step, _ = make(monkeypatch, **env)
    add(scheduler, "chat", 2, 300, CHAT)
    add(scheduler, "bulk", 6, 700, BULK)
    return [step() for _ in range(8)]


def test_off_leaves_the_schedule_identical(monkeypatch):
    base = schedule_trace(monkeypatch)
    assert make(monkeypatch)[0].bulk_guard is None
    # A guard whose limits never bind schedules the same steps.
    loose = schedule_trace(monkeypatch, budget=100000, decodes=100000)
    assert loose == base


def test_ignored_without_the_priority_policy(monkeypatch):
    monkeypatch.setenv("SOM_BULK_STEP_BUDGET", "500")
    scheduler = create_scheduler(max_num_batched_tokens=2048)
    assert scheduler.bulk_guard is None


@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_bad_values_are_rejected(monkeypatch, value):
    monkeypatch.setenv("SOM_BULK_STEP_BUDGET", value)
    with pytest.raises(ValueError, match="SOM_BULK_STEP_BUDGET"):
        create_scheduler(scheduling_policy="priority")


def test_no_limit_without_interactive_work(monkeypatch):
    scheduler, step, _ = make(monkeypatch, budget=500, decodes=1)
    add(scheduler, "bulk", 4, 700, BULK)
    scheduled = step()
    assert total(scheduled, "bulk") == 2048
    assert len(scheduled) == 3


def test_bulk_prefill_per_step_is_capped_while_interactive_runs(monkeypatch):
    scheduler, step, _ = make(monkeypatch, budget=1000)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    step()
    add(scheduler, "bulk", 6, 700, BULK)
    seen = []
    for _ in range(12):
        scheduled = step()
        seen.append(step.bulk_prefill)
        assert scheduled["chat0"] == 1  # interactive decode is never held back
    assert max(seen) <= 1000
    # Bulk still progresses: the cap splits chunks to fit.
    assert seen[0] == 1000
    assert sum(seen) > 3000


def test_continuing_chunks_and_new_prompts_share_the_budget(monkeypatch):
    scheduler, step, _ = make(monkeypatch, budget=900)
    add(scheduler, "chat", 1, 16, CHAT)
    step()
    add(scheduler, "bulk", 3, 700, BULK)
    step()  # bulk0 700 + 200 of bulk1
    assert step.bulk_prefill == 900
    scheduled = step()  # bulk1 continues with 500, then bulk2 gets 400
    assert step.bulk_prefill == 900
    assert scheduled["bulk1"] == 500


def test_interactive_prefill_is_not_limited(monkeypatch):
    scheduler, step, _ = make(monkeypatch, budget=300)
    add(scheduler, "chat", 1, 1500, CHAT)
    add(scheduler, "bulk", 1, 700, BULK)
    scheduled = step()
    assert scheduled["chat0"] == 1500
    assert scheduled["bulk0"] == 300


def test_decode_cap_stops_new_bulk_but_keeps_running_ones(monkeypatch):
    scheduler, step, _ = make(monkeypatch, decodes=2)
    add(scheduler, "bulk", 2, 100, BULK)
    step()  # no interactive work: both admit and start decoding
    add(scheduler, "chat", 1, 100, CHAT)
    add(scheduler, "late", 3, 100, BULK)
    scheduled = step()
    assert scheduled["chat0"] == 100
    assert scheduled["bulk0"] > 0 and scheduled["bulk1"] > 0
    assert total(scheduled, "late") == 0
    assert all(r.request_id.startswith(("bulk", "chat")) for r in scheduler.running)


def test_decode_cap_admits_up_to_the_cap(monkeypatch):
    scheduler, step, _ = make(monkeypatch, decodes=3)
    add(scheduler, "chat", 1, 16, CHAT)
    step()
    add(scheduler, "bulk", 6, 100, BULK)
    step()
    bulk_running = [r for r in scheduler.running if r.priority > 0]
    assert len(bulk_running) == 3


def test_hold_time_keeps_the_guard_after_interactive_finishes(monkeypatch):
    scheduler, step, clock = make(monkeypatch, budget=600, hold_ms=500)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=2)
    while any(r.request_id == "chat0" for r in scheduler.running) or scheduler.waiting:
        step()
        if "chat0" not in scheduler.requests:
            break
    add(scheduler, "bulk", 1, 3000, BULK)
    clock[0] = 0.4
    step()
    assert step.bulk_prefill == 600  # inside the hold
    clock[0] = 0.6
    step()
    assert step.bulk_prefill > 600  # hold expired: work-conserving


def test_no_starvation_once_interactive_work_ends(monkeypatch):
    scheduler, step, clock = make(monkeypatch, budget=300, decodes=1, hold_ms=100)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=3)
    add(scheduler, "bulk", 3, 700, BULK, max_tokens=2)
    for _ in range(200):
        step()
        clock[0] += 0.05
        if not scheduler.requests:
            break
    assert not scheduler.requests


def test_bulk_runs_even_with_a_budget_smaller_than_its_prompt(monkeypatch):
    scheduler, step, _ = make(monkeypatch, budget=128)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=10000)
    add(scheduler, "bulk", 1, 700, BULK, max_tokens=1)
    for _ in range(10):
        step()
    assert "bulk0" not in scheduler.requests  # finished under the cap alone


def test_budget_must_cover_one_prefill_chunk(monkeypatch):
    monkeypatch.setenv("SOM_BULK_STEP_BUDGET", "10")
    scheduler = create_scheduler(scheduling_policy="priority")
    scheduler.prefill_chunk_alignment = 64
    with pytest.raises(ValueError, match="SOM_BULK_STEP_BUDGET"):
        scheduler._validate_prefill_chunk_alignment()


def test_step_log_reports_the_guard(monkeypatch, tmp_path):
    import json

    path = tmp_path / "s.jsonl"
    monkeypatch.setenv("SOM_STEP_LOG", str(path))
    scheduler, step, _ = make(monkeypatch, budget=500)
    add(scheduler, "chat", 1, 16, CHAT)
    add(scheduler, "bulk", 1, 700, BULK)
    step()
    step()
    scheduler.step_log.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    steps = [r for r in rows if r["type"] == "step"]
    assert steps[0]["guard_active"] is True
    assert steps[0]["bulk_deferred"] == 200
    assert steps[1]["bulk_deferred"] == 0 or steps[1]["guard_active"] is True


def test_one_token_remainder_is_padded_not_starved(monkeypatch):
    # A full prefix hit leaves 1 token, which a spec-decode scheduler pads to
    # 1 + num_spec. The cap must not clip it below the padding.
    scheduler, step, _ = make(monkeypatch, budget=600, enable_prefix_caching=True)
    first, second = create_requests(
        num_requests=2,
        num_tokens=97,
        same_prompt=True,
        max_tokens=1,
        req_ids=["a", "b"],
    )
    first.priority = second.priority = BULK
    scheduler.add_request(first)
    step()  # no interactive work: a prefills and finishes
    add(scheduler, "chat", 1, 16, CHAT)
    step()
    scheduler.num_spec_tokens = 8
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.add_request(second)
    scheduled = scheduler.schedule().num_scheduled_tokens
    assert scheduled["b"] == 9


def _kv_scheduler(monkeypatch, decodes):
    scheduler, step, clock = make(
        monkeypatch,
        decodes=decodes,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=True),
    )
    loads = {"bulk1": 32}
    scheduler.connector.get_num_new_matched_tokens = Mock(
        side_effect=lambda request, computed: (
            (loads[request.request_id], True)
            if request.request_id in loads and request.num_computed_tokens == 0
            else (0, False)
        )
    )
    return scheduler, step, loads


def test_decode_cap_does_not_start_a_new_bulk_kv_load(monkeypatch):
    scheduler, step, _ = _kv_scheduler(monkeypatch, decodes=1)
    add(scheduler, "bulk", 1, 100, BULK)
    step()
    add(scheduler, "chat", 1, 16, CHAT)
    add(scheduler, "bulk", 1, 100, BULK, first=1)  # starts an async load
    scheduler.schedule()
    assert scheduler.requests["bulk1"].status == RequestStatus.WAITING
    assert not scheduler._kv_transfer_req_ids


def test_decode_cap_exempts_a_bulk_request_already_holding_kv(monkeypatch):
    scheduler, step, _ = _kv_scheduler(monkeypatch, decodes=1)
    add(scheduler, "bulk", 2, 100, BULK)
    step()  # no interactive work: bulk0 runs, bulk1 starts its load
    assert scheduler.requests["bulk1"].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    add(scheduler, "chat", 1, 16, CHAT)
    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        create_model_runner_output(
            [scheduler.requests[r] for r in output.num_scheduled_tokens],
            finished_recving={"bulk1"},
        ),
    )
    scheduled = step()
    assert "bulk1" in scheduled  # admitted although the decode cap is reached
    assert scheduler.bulk_guard.decodes == 1


def test_decode_cap_counts_prefilling_bulk_requests(monkeypatch):
    scheduler, step, _ = make(monkeypatch, decodes=2, long_prefill_token_threshold=100)
    add(scheduler, "chat", 1, 16, CHAT)
    step()
    add(scheduler, "bulk", 5, 700, BULK)  # none finishes in one step
    step()
    assert len([r for r in scheduler.running if r.priority > 0]) == 2
