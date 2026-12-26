# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SOM_START_EVENTS: one RequestStarted event per request, at its first compute."""

import msgspec
import pytest

from vllm.distributed.kv_events import KVEventBatch, RequestStarted
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

UUIDS = [f"0b3f5a52-7a54-4d35-9d2c-2f1f7c1d9a{i:02x}" for i in range(4)]


class Recorder:
    def __init__(self):
        self.batches = []

    def publish(self, batch):
        self.batches.append(batch)

    def take_events(self):
        return None

    def shutdown(self):
        pass

    @property
    def starts(self):
        return [
            e for b in self.batches for e in b.events if isinstance(e, RequestStarted)
        ]


def _scheduler(monkeypatch, on=True, **kwargs):
    if on:
        monkeypatch.setenv("SOM_START_EVENTS", "1")
    else:
        monkeypatch.delenv("SOM_START_EVENTS", raising=False)
    scheduler = create_scheduler(**kwargs)
    recorder = Recorder()
    scheduler.kv_event_publisher = recorder
    # The test config has no KV event publisher; the gate is read at construction.
    scheduler.start_events = on
    return scheduler, recorder


def _step(scheduler, ids_tokens=None):
    output = scheduler.schedule()
    ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=[
                [7]
                if scheduler.requests[i].num_computed_tokens
                >= scheduler.requests[i].num_prompt_tokens
                else []
                for i in ids
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    return output


def test_one_event_per_request_at_its_first_compute(monkeypatch):
    scheduler, recorder = _scheduler(
        monkeypatch, long_prefill_token_threshold=16, max_num_batched_tokens=64
    )
    requests = create_requests(
        2, num_tokens=48, req_ids=[f"chatcmpl-{u}-1a2b3c4d" for u in UUIDS[:2]]
    )
    for r in requests:
        scheduler.add_request(r)
    for _ in range(12):
        if not scheduler.has_requests():
            break
        _step(scheduler)
    ids = [e.request_id for e in recorder.starts]
    assert sorted(ids) == sorted(
        UUIDS[:2]
    )  # the gateway id, once each, over many chunks
    seqs = [e.seq for e in recorder.starts]
    assert seqs == sorted(seqs) and len(set(seqs)) == 2
    assert len({e.epoch for e in recorder.starts}) == 1
    assert all(e.scheduled_ns > 0 for e in recorder.starts)


def test_event_is_published_by_schedule_not_by_its_output(monkeypatch):
    scheduler, recorder = _scheduler(monkeypatch)
    scheduler.add_request(create_requests(1, req_ids=[UUIDS[0]])[0])
    scheduler.schedule()
    assert [e.request_id for e in recorder.starts] == [UUIDS[0]]


def test_a_request_that_cannot_start_is_not_announced(monkeypatch):
    scheduler, recorder = _scheduler(monkeypatch, max_num_seqs=1)
    first, second = create_requests(2, req_ids=UUIDS[:2])
    scheduler.add_request(first)
    scheduler.add_request(second)
    scheduler.schedule()
    assert [e.request_id for e in recorder.starts] == [UUIDS[0]]


def test_preemption_and_resume_do_not_announce_again(monkeypatch):
    scheduler, recorder = _scheduler(
        monkeypatch, max_num_seqs=3, max_num_batched_tokens=200, num_blocks=6
    )
    preempted = []
    original = scheduler._preempt_request
    scheduler._preempt_request = lambda *a, **k: (
        preempted.append(a[0].request_id),
        original(*a, **k),
    )
    for r in create_requests(2, num_tokens=32, max_tokens=40, req_ids=UUIDS[:2]):
        scheduler.add_request(r)
    for _ in range(60):
        if not scheduler.has_requests():
            break
        _step(scheduler)
    assert (
        preempted
    )  # the cache is too small for both, so one was preempted and resumed
    assert sorted(e.request_id for e in recorder.starts) == sorted(UUIDS[:2])


def test_off_means_no_events(monkeypatch):
    scheduler, recorder = _scheduler(monkeypatch, on=False)
    scheduler.add_request(create_requests(1, req_ids=[UUIDS[0]])[0])
    _step(scheduler)
    assert recorder.batches == []
    assert not scheduler.start_events


def test_env_without_kv_events_is_ignored(monkeypatch):
    monkeypatch.setenv("SOM_START_EVENTS", "1")
    scheduler = create_scheduler()
    assert not scheduler.enable_kv_cache_events and not scheduler.start_events


def test_a_failing_publisher_does_not_break_scheduling(monkeypatch):
    scheduler, recorder = _scheduler(monkeypatch)

    def boom(batch):
        raise RuntimeError("closed")

    recorder.publish = boom
    scheduler.add_request(create_requests(1, req_ids=[UUIDS[0]])[0])
    assert scheduler.schedule().total_num_scheduled_tokens > 0


def test_wire_format_round_trips():
    event = RequestStarted(rank=1, epoch=5, seq=2, request_id=UUIDS[0], scheduled_ns=9)
    body = msgspec.msgpack.encode(
        KVEventBatch(ts=1.0, events=[event], data_parallel_rank=1)
    )
    assert RequestStarted.__name__.encode() in body
    decoded = msgspec.msgpack.Decoder(KVEventBatch).decode(body)
    assert decoded.events == [event]
