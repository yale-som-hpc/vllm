# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SOM_QUEUE_PRIORITY_MAX: priorities at and above it share one queue order
(arrival), while the bulk guard and pools keep reading the real priority."""

import json

import pytest

from vllm.v1.core.sched.engine_policy import SomKnobs, apply_document
from vllm.v1.core.sched.request_queue import PriorityRequestQueue
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from .test_bulk_step_guard import CHAT, add, make, total
from .test_scheduler import (
    create_requests_with_priority,
    create_scheduler_with_priority,
)

MID, OVER = 1, 2


@pytest.fixture(autouse=True)
def _reset_order_cap():
    yield
    Request.queue_priority_max = None


def set_cap(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("SOM_QUEUE_PRIORITY_MAX", raising=False)
    else:
        monkeypatch.setenv("SOM_QUEUE_PRIORITY_MAX", str(value))


def requests(priorities, arrivals, prefix="r"):
    return create_requests_with_priority(
        num_requests=len(priorities),
        priorities=priorities,
        arrival_times=arrivals,
        req_ids=[f"{prefix}{i}" for i in range(len(priorities))],
    )


def drain(queue):
    return [r.request_id for r in queue]


def test_off_orders_by_priority_then_arrival():
    queue = PriorityRequestQueue()
    for r in requests([2, 1, 0, 2, 1], [1.0, 2.0, 3.0, 0.5, 0.1]):
        queue.add_request(r)
    assert drain(queue) == ["r2", "r4", "r1", "r3", "r0"]


def test_cap_shares_one_order_above_it():
    Request.queue_priority_max = 1
    queue = PriorityRequestQueue()
    # over-share r0 arrived before the in-share r1, r2; chat r3 arrived last.
    for r in requests([2, 1, 1, 0], [1.0, 2.0, 3.0, 4.0]):
        queue.add_request(r)
    assert drain(queue) == ["r3", "r0", "r1", "r2"]
    # The dispatched priority is untouched.
    assert [r.priority for r in queue] == [0, 2, 1, 1]


def test_cap_zero_is_pure_arrival_order():
    Request.queue_priority_max = 0
    queue = PriorityRequestQueue()
    for r in requests([2, 0, 1], [1.0, 2.0, 3.0]):
        queue.add_request(r)
    assert drain(queue) == ["r0", "r1", "r2"]


def test_live_change_reorders_an_existing_queue():
    queue = PriorityRequestQueue()
    for r in requests([2, 1, 1], [1.0, 2.0, 3.0]):
        queue.add_request(r)
    assert drain(queue) == ["r1", "r2", "r0"]
    Request.queue_priority_max = 1
    queue.reorder()
    assert drain(queue) == ["r0", "r1", "r2"]
    assert queue.peek_request().request_id == "r0"
    Request.queue_priority_max = None
    queue.reorder()
    assert drain(queue) == ["r1", "r2", "r0"]
    assert queue.pop_request().request_id == "r1"


def first_scheduled(monkeypatch, cap, priorities, arrivals):
    set_cap(monkeypatch, cap)
    scheduler = create_scheduler_with_priority(max_num_seqs=1)
    for r in requests(priorities, arrivals):
        scheduler.add_request(r)
    output = scheduler.schedule()
    return [r.req_id for r in output.scheduled_new_reqs]


def test_scheduler_off_is_unchanged(monkeypatch):
    assert first_scheduled(monkeypatch, None, [2, 1, 1], [1.0, 2.0, 3.0]) == ["r1"]


def test_scheduler_over_share_goes_first_among_earlier_arrival(monkeypatch):
    assert first_scheduled(monkeypatch, 1, [2, 1, 1], [1.0, 2.0, 3.0]) == ["r0"]


def test_scheduler_later_chat_still_goes_first(monkeypatch):
    assert first_scheduled(monkeypatch, 1, [2, 1, 1, 0], [1.0, 2.0, 3.0, 4.0]) == ["r3"]


def test_guard_uses_the_real_priority(monkeypatch):
    monkeypatch.setenv("SOM_BULK_PRIORITY_MIN", "2")
    set_cap(monkeypatch, 1)
    scheduler, step, _ = make(monkeypatch, budget=500)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    step()
    add(scheduler, "over", 2, 700, OVER)
    add(scheduler, "mid", 2, 700, MID)
    over, mid = scheduler.requests["over0"], scheduler.requests["mid0"]
    assert (over.priority, mid.priority) == (OVER, MID)
    assert (over.queue_order, mid.queue_order) == (1, 1)
    assert scheduler._is_bulk(over) and not scheduler._is_bulk(mid)
    # over-share arrived first and heads the shared order, but is the capped one.
    assert scheduler.waiting.peek_request() is over
    scheduled = step()
    assert total(scheduled, "over") <= 500
    assert total(scheduled, "mid") + total(scheduled, "over") > 500


def test_order_spans_bulk_boundary_only_when_cap_is_below_bulk_min(monkeypatch):
    scheduler, _, _ = make(monkeypatch, budget=500)
    for cap, bulk_min, spans in [
        (None, 2, False),
        (2, 2, False),
        (3, 2, False),
        (1, 2, True),
        (0, 1, True),
    ]:
        scheduler.queue_priority_max, scheduler.bulk_priority_min = cap, bulk_min
        assert scheduler._order_spans_bulk_boundary() is spans


def test_cap_zero_still_finds_interactive_behind_bulk(monkeypatch):
    set_cap(monkeypatch, 0)
    scheduler, _, _ = make(monkeypatch, budget=500)
    add(scheduler, "bulk", 1, 100, OVER)
    add(scheduler, "chat", 1, 100, CHAT)
    scheduler.requests["bulk0"].arrival_time = 1.0
    scheduler.requests["chat0"].arrival_time = 2.0
    scheduler.waiting.reorder()
    assert scheduler.waiting.peek_request().request_id == "bulk0"
    assert scheduler._interactive_present()


def preemption_victim(monkeypatch, cap):
    """Two requests fill the cache; the first needs a block. Returns the
    preempted request's id."""
    set_cap(monkeypatch, cap)
    block_size = 16
    scheduler = create_scheduler_with_priority(
        max_num_seqs=3,
        max_num_batched_tokens=200,
        num_blocks=6,
        block_size=block_size,
    )

    def decode(ids, tokens):
        return ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=[[t] for t in tokens],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )

    first, second = create_requests_with_priority(
        num_requests=2,
        priorities=[OVER, MID],
        arrival_times=[1.0, 2.0],
        num_tokens=2 * block_size,
        req_ids=["over", "mid"],
    )
    scheduler.add_request(first)
    output = scheduler.schedule()
    scheduler.update_from_output(output, decode(["over"], [100]))
    scheduler.add_request(second)
    output = scheduler.schedule()
    assert len(scheduler.running) == 2
    scheduler.update_from_output(output, decode(["over", "mid"], [101, 100]))
    scheduler.schedule()
    preempted = [
        rid
        for rid, r in scheduler.requests.items()
        if r.status == RequestStatus.PREEMPTED
    ]
    assert len(preempted) == 1
    return preempted[0]


def test_preemption_off_takes_the_highest_priority_value(monkeypatch):
    assert preemption_victim(monkeypatch, None) == "over"


def test_preemption_follows_the_effective_order(monkeypatch):
    # Both share order 1, so the later arrival (mid) is the one that queues last.
    assert preemption_victim(monkeypatch, 1) == "mid"


def test_policy_key():
    base = SomKnobs()
    assert base.queue_priority_max is None
    assert apply_document({"queue_priority_max": 1}, base).queue_priority_max == 1
    assert apply_document({"queue_priority_max": 0}, base).queue_priority_max == 0
    assert (
        apply_document(
            {"queue_priority_max": None}, SomKnobs(queue_priority_max=1)
        ).queue_priority_max
        is None
    )
    assert apply_document({}, SomKnobs(queue_priority_max=1)).queue_priority_max == 1
    for bad in (-1, 1.5, "1", True):
        with pytest.raises(ValueError, match="queue_priority_max"):
            apply_document({"queue_priority_max": bad}, base)


@pytest.mark.parametrize("value", ["abc", "-1", "1.5"])
def test_bad_env_is_rejected(monkeypatch, value):
    monkeypatch.setenv("SOM_QUEUE_PRIORITY_MAX", value)
    with pytest.raises(ValueError, match="SOM_QUEUE_PRIORITY_MAX"):
        make(monkeypatch)


def test_live_policy_file_reorders_the_waiting_queue(monkeypatch, tmp_path):
    path = tmp_path / "policy.json"
    monkeypatch.setenv("SOM_ENGINE_POLICY_FILE", str(path))
    scheduler, step, _ = make(monkeypatch, budget=1000)
    scheduler.policy_file.interval_s = 0
    add(scheduler, "over", 1, 16, OVER)
    add(scheduler, "mid", 1, 16, MID)
    scheduler.requests["over0"].arrival_time = 1.0
    scheduler.requests["mid0"].arrival_time = 2.0
    scheduler.waiting.reorder()
    assert scheduler.waiting.peek_request().request_id == "mid0"
    path.write_text(json.dumps({"queue_priority_max": 1}))
    scheduler._poll_engine_policy()
    assert scheduler.queue_priority_max == 1
    assert scheduler.som_knobs.queue_priority_max == 1
    assert scheduler.waiting.peek_request().request_id == "over0"
    path.write_text(json.dumps({"queue_priority_max": None}))
    scheduler._poll_engine_policy()
    assert Request.queue_priority_max is None
    assert scheduler.waiting.peek_request().request_id == "mid0"
