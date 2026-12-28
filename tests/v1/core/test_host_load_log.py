# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SOM_STEP_LOG host-KV restore timings: the trace, and the step and req rows it fills."""

import json
from types import SimpleNamespace

import pytest

from vllm.v1.metrics.host_load_trace import (
    POLL_REASONS,
    REQUEST_FIELDS,
    STEP_FIELDS,
    HostLoadTrace,
)
from vllm.v1.metrics.step_log import StepLog

pytestmark = pytest.mark.cpu_test


class Clock:
    def __init__(self) -> None:
        self.now = 1_000

    def __call__(self) -> int:
        return self.now


def test_polls_are_counted_by_reason_and_repolling_ends_at_the_count():
    clock = Clock()
    trace = HostLoadTrace(clock)
    trace.poll("r", "inflight")
    clock.now += 300
    trace.poll("r", "hit_pending")
    trace.poll("r", "hit_pending")
    trace.poll("r", "sibling_loading")
    trace.poll("r", "not a reason")
    clock.now += 700
    trace.polled_out("r")
    clock.now += 5_000  # after the commit: not re-polling
    trace.polled_out("r")
    fields, finish_ns = trace.take_request("r")
    assert finish_ns is None
    assert fields["host_polls_inflight"] == 1
    assert fields["host_polls_hit_pending"] == 2
    assert fields["host_polls_sibling_loading"] == 1
    assert fields["host_polls_retry"] == 0
    assert fields["host_polls_other"] == 1
    assert fields["host_repoll_ns"] == 1_000
    assert set(fields) == set(REQUEST_FIELDS)
    assert trace.take_request("r") is None  # forgotten


def test_a_load_is_timed_from_its_submit_to_its_finish_and_counted_in_steps():
    clock = Clock()
    trace = HostLoadTrace(clock)
    trace.commit("r", 40)
    trace.commit("r", 60)
    trace.pin("r", 25)
    trace.submit("r", job_id=7, blocks=6, nbytes=6_000, sync=False)
    trace.submit("q", job_id=8, blocks=2, nbytes=2_000, sync=True)
    assert trace.take_step() == dict(
        host_load_blocks=8,
        host_load_bytes=8_000,
        host_load_done_blocks=0,
        host_loads_inflight=2,
    )
    clock.now += 9_000
    trace.finish(7)
    trace.finish(7)  # a repeat report changes nothing
    assert trace.take_step() == dict(
        host_load_blocks=0,
        host_load_bytes=0,
        host_load_done_blocks=6,
        host_loads_inflight=1,
    )
    fields, finish_ns = trace.take_request("r")
    assert finish_ns == 10_000
    assert fields["host_commit_calls"] == 2 and fields["host_commit_ns"] == 100
    assert fields["host_pin_ns"] == 25
    assert fields["host_loads"] == 1 and fields["host_load_req_blocks"] == 6
    assert fields["host_load_req_bytes"] == 6_000 and fields["host_load_sync"] == 0
    assert fields["host_transfer_ns"] == 9_000
    trace.drop_jobs()  # a cache reset: nothing more will be reported
    assert trace.take_step()["host_loads_inflight"] == 0
    trace.finish(8)  # a late report for a dropped job is ignored
    assert trace.take_step()["host_load_done_blocks"] == 0


def test_a_request_taken_before_its_load_finishes_is_not_recreated():
    trace = HostLoadTrace(Clock())
    trace.submit("r", job_id=1, blocks=1, nbytes=10, sync=False)
    trace.take_request("r")
    trace.finish(1)
    assert trace.take_request("r") is None
    assert trace.take_step()["host_load_done_blocks"] == 1


def _log(tmp_path, clock, trace):
    log = StepLog(str(tmp_path / "s.jsonl"), clock=clock)
    log.host_load = trace
    return log


def _request(rid: str, prompt: int = 100):
    return SimpleNamespace(
        request_id=rid,
        num_prompt_tokens=prompt,
        num_output_tokens=1,
        num_computed_tokens=0,
        is_prefill_chunk=True,
        num_preemptions=0,
        status=SimpleNamespace(name="FINISHED_STOPPED"),
    )


def _schedule(log, clock, requests):
    output = SimpleNamespace(
        num_scheduled_tokens={r.request_id: 10 for r in requests},
        scheduled_spec_decode_tokens={},
        iteration_details=None,
    )
    log.on_schedule(clock(), output, requests, [], 5, len(requests), 0)
    # The step row is written when its output is processed.
    done = SimpleNamespace(sampled_token_ids=[], req_ids=[], iteration_records=())
    log.on_output(output, done, clock())


def _rows(log, tmp_path, kind):
    log.flush()
    lines = (tmp_path / "s.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["type"] == kind]


def test_step_rows_carry_the_loads_submitted_and_finished_since_the_last_row(tmp_path):
    clock = Clock()
    trace = HostLoadTrace(clock)
    log = _log(tmp_path, clock, trace)
    request = _request("r")
    log.on_enqueue(request)
    trace.submit("r", 1, blocks=4, nbytes=4_096, sync=False)
    _schedule(log, clock, [request])
    trace.finish(1)
    _schedule(log, clock, [request])
    _schedule(log, clock, [request])
    first, second, third = _rows(log, tmp_path, "step")
    assert [first[f] for f in STEP_FIELDS] == [4, 4_096, 0, 1]
    assert [second[f] for f in STEP_FIELDS] == [0, 0, 4, 0]
    assert [third[f] for f in STEP_FIELDS] == [0, 0, 0, 0]
    log.close()


def test_step_and_req_rows_without_a_trace_keep_the_columns_empty(tmp_path):
    clock = Clock()
    log = _log(tmp_path, clock, None)
    request = _request("r")
    log.on_enqueue(request)
    _schedule(log, clock, [request])
    log.on_finish(request)
    (step,) = _rows(log, tmp_path, "step")
    (row,) = _rows(log, tmp_path, "req")
    assert all(step[f] is None for f in STEP_FIELDS)
    assert all(row[f] is None for f in REQUEST_FIELDS)
    assert row["host_finish_to_first_sched_ns"] is None
    log.close()


def test_req_row_has_each_stage_of_the_restore(tmp_path):
    clock = Clock()
    trace = HostLoadTrace(clock)
    log = _log(tmp_path, clock, trace)
    request = _request("r")
    log.on_enqueue(request)
    trace.poll("r", "hit_pending")
    trace.poll("r", "inflight")
    clock.now += 2_000
    trace.polled_out("r")
    trace.commit("r", 150)
    trace.pin("r", 30)
    trace.submit("r", 1, blocks=3, nbytes=3_000, sync=False)
    clock.now += 8_000
    trace.finish(1)
    clock.now += 500
    _schedule(log, clock, [request])  # first scheduled 500 ns after the finish
    log.on_finish(request)
    (row,) = _rows(log, tmp_path, "req")
    assert row["host_polls_hit_pending"] == 1 and row["host_polls_inflight"] == 1
    assert row["host_repoll_ns"] == 2_000
    assert row["host_commit_calls"] == 1 and row["host_commit_ns"] == 150
    assert row["host_pin_ns"] == 30
    assert row["host_loads"] == 1 and row["host_load_req_blocks"] == 3
    assert row["host_transfer_ns"] == 8_000
    assert row["host_finish_to_first_sched_ns"] == 500
    assert {f"host_polls_{r}" for r in POLL_REASONS} <= set(row)
    log.close()


def test_a_sync_load_finishing_after_the_first_step_has_no_finish_to_sched(tmp_path):
    clock = Clock()
    trace = HostLoadTrace(clock)
    log = _log(tmp_path, clock, trace)
    request = _request("r")
    log.on_enqueue(request)
    trace.submit("r", 1, blocks=2, nbytes=2_000, sync=True)
    _schedule(log, clock, [request])
    clock.now += 1_000
    trace.finish(1)  # reported with the step's output, after it was scheduled
    log.on_finish(request)
    (row,) = _rows(log, tmp_path, "req")
    assert row["host_load_sync"] == 1 and row["host_transfer_ns"] == 1_000
    assert row["host_finish_to_first_sched_ns"] is None
    log.close()
