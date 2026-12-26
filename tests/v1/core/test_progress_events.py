# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SOM_PROGRESS_EVENTS: cumulative RequestProgress snapshots from the scheduler."""

import msgspec
import pytest

from vllm.distributed.kv_events import KVEventBatch, RequestProgress, StepCostSummary
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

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
    def progress(self):
        return [
            e for b in self.batches for e in b.events if isinstance(e, RequestProgress)
        ]

    def last(self, request_id):
        return [e for e in self.progress if e.request_id == request_id][-1]


def _scheduler(monkeypatch, on=True, every=1, **kwargs):
    monkeypatch.setenv("SOM_PROGRESS_EVERY", str(every))
    if on:
        monkeypatch.setenv("SOM_PROGRESS_EVENTS", "1")
    else:
        monkeypatch.delenv("SOM_PROGRESS_EVENTS", raising=False)
    scheduler = create_scheduler(**kwargs)
    recorder = Recorder()
    scheduler.kv_event_publisher = recorder
    # The test config has no KV event publisher; the gate is read at construction.
    scheduler.progress = scheduler._new_progress_tracker() if on else None
    return scheduler, recorder


def _step(scheduler):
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


def test_chunked_prefill_then_decode_counters_and_terminal(monkeypatch):
    scheduler, recorder = _scheduler(
        monkeypatch, long_prefill_token_threshold=16, max_num_batched_tokens=64
    )
    scheduler.add_request(
        create_requests(1, num_tokens=48, max_tokens=4, req_ids=[UUIDS[0]])[0]
    )
    chunks = []
    while scheduler.has_requests():
        out = _step(scheduler)
        chunks.append(out.num_scheduled_tokens.get(UUIDS[0]))
    final = recorder.last(UUIDS[0])
    assert final.terminal and final.reason == "finished"
    prefill = [q for q in chunks if q and q > 1]
    assert final.prefill_q == 48 == sum(prefill)
    h = 0
    pairs = 0
    for q in prefill:
        pairs += q * h + q * (q + 1) // 2
        h += q
    assert final.prefill_pairs == pairs
    # The first token comes with the last prefill chunk; the other 3 are decode steps.
    assert final.emitted == 4
    assert final.decode_steps == 3
    assert final.decode_w == pytest.approx(3.0)  # alone in the batch: 1/sqrt(1) each


def test_decode_weight_uses_each_steps_batch_size(monkeypatch):
    scheduler, recorder = _scheduler(monkeypatch)
    for r in create_requests(2, num_tokens=8, max_tokens=3, req_ids=UUIDS[:2]):
        scheduler.add_request(r)
    while scheduler.has_requests():
        _step(scheduler)
    for rid in UUIDS[:2]:
        final = recorder.last(rid)
        assert final.terminal and final.emitted == 3 and final.decode_steps == 2
        assert final.decode_w == pytest.approx(2 / 2**0.5)  # two decoders per step


def test_preemption_replays_prefill(monkeypatch):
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
    for _ in range(80):
        if not scheduler.has_requests():
            break
        _step(scheduler)
    assert preempted
    for rid in set(preempted):
        # Replay executes the prompt (and earlier outputs) again.
        assert recorder.last(rid).prefill_q > 32


def test_abort_emits_a_terminal_snapshot(monkeypatch):
    scheduler, recorder = _scheduler(monkeypatch, every=1000)
    scheduler.add_request(
        create_requests(1, num_tokens=8, max_tokens=50, req_ids=[UUIDS[0]])[0]
    )
    for _ in range(3):
        _step(scheduler)
    assert recorder.progress == []  # not due yet
    scheduler.finish_requests(UUIDS[0], RequestStatus.FINISHED_ABORTED)
    (final,) = recorder.progress
    assert final.terminal and final.reason == "aborted"
    assert final.prefill_q == 8 and final.decode_steps == 2


def test_snapshots_are_cumulative_with_rising_seq(monkeypatch):
    scheduler, recorder = _scheduler(monkeypatch, every=2)
    scheduler.add_request(
        create_requests(1, num_tokens=8, max_tokens=12, req_ids=[UUIDS[0]])[0]
    )
    while scheduler.has_requests():
        _step(scheduler)
    events = recorder.progress
    assert len(events) > 2 and events[-1].terminal
    assert [e.seq for e in events] == sorted({e.seq for e in events})
    assert len({e.epoch for e in events}) == 1
    steps = [e.decode_steps for e in events]
    assert steps == sorted(steps)


def test_off_means_no_events(monkeypatch):
    scheduler, recorder = _scheduler(monkeypatch, on=False)
    scheduler.add_request(create_requests(1, req_ids=[UUIDS[0]])[0])
    while scheduler.has_requests():
        _step(scheduler)
    assert recorder.batches == []
    assert scheduler.progress is None


def test_env_without_kv_events_is_ignored(monkeypatch):
    monkeypatch.setenv("SOM_PROGRESS_EVENTS", "1")
    assert create_scheduler().progress is None


def test_a_failing_publisher_does_not_break_scheduling(monkeypatch):
    scheduler, recorder = _scheduler(monkeypatch)

    def boom(batch):
        raise RuntimeError("closed")

    recorder.publish = boom
    scheduler.add_request(
        create_requests(1, num_tokens=8, max_tokens=2, req_ids=[UUIDS[0]])[0]
    )
    while scheduler.has_requests():
        _step(scheduler)


def test_wire_format_round_trips():
    events = [
        RequestProgress(
            rank=1,
            epoch=5,
            seq=2,
            request_id=UUIDS[0],
            decode_steps=3,
            decode_w=1.5,
            prefill_q=10,
            prefill_pairs=55,
            emitted=4,
            terminal=True,
            reason="finished",
        ),
        StepCostSummary(
            rank=1,
            epoch=5,
            seq=3,
            n_steps=9,
            elapsed_ms=None,
            prefill_steps=1,
            sum_ln_k=0.0,
            prefill_tokens=10,
            pairs=55,
            sqrt_n_decode=3.0,
            window_s=1.0,
        ),
    ]
    body = msgspec.msgpack.encode(
        KVEventBatch(ts=1.0, events=events, data_parallel_rank=1)
    )
    assert msgspec.msgpack.Decoder(KVEventBatch).decode(body).events == events
