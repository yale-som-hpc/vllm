# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SOM_STEP_LOG: one row per scheduled step, a join table, and one row per request."""

import json
import time

import pytest

from vllm.v1.metrics import step_log as step_log_module
from vllm.v1.metrics.step_log import parse_request_id
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

UUID = "0b3f5a52-7a54-4d35-9d2c-2f1f7c1d9a10"


def _output(scheduler, scheduler_output) -> ModelRunnerOutput:
    """A token per request with its whole prompt computed, none for a partial chunk."""
    req_ids = list(scheduler_output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[
            [7] if r.num_computed_tokens >= r.num_prompt_tokens else []
            for r in (scheduler.requests[i] for i in req_ids)
        ],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _run(scheduler, requests, steps: int = 200) -> int:
    for request in requests:
        scheduler.add_request(request)
    done = 0
    for _ in range(steps):
        if not scheduler.has_requests():
            break
        output = scheduler.schedule()
        scheduler.update_from_output(output, _output(scheduler, output))
        done += 1
    return done


def _read(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_gateway_request_id():
    assert parse_request_id(f"chatcmpl-{UUID}-1a2b3c4d") == (UUID, None, True)
    assert parse_request_id(UUID) == (UUID, None, True)
    assert parse_request_id("other-id") == ("other-id", None, False)


def test_unusual_request_ids():
    assert parse_request_id(f"chatcmpl-{UUID}_2-1a2b3c4d") == (UUID, 2, True)
    assert parse_request_id("not-a-uuid") == ("not-a-uuid", None, False)


def test_a_bad_row_is_dropped_alone_and_the_queue_is_bounded(monkeypatch, tmp_path):
    monkeypatch.setenv("SOM_STEP_LOG", str(tmp_path / "s.jsonl"))
    log = create_scheduler().step_log
    log.put(dict(type="x", v=float("nan")))
    log.put(dict(type="x", v=object()))
    log.put(dict(type="ok", v=1))
    log.flush()
    assert log.dropped == 2
    assert [r["type"] for r in _read(tmp_path / "s.jsonl")] == ["meta", "ok"]
    monkeypatch.setattr(step_log_module, "MAX_QUEUED", 3)
    for i in range(5):
        log.put((i,), join=bool(i % 2))
    assert len(log._rows) + len(log._joins) == 3 and log.dropped == 4
    log.close()


def test_shutdown_flushes_and_writes_rows_for_running_requests(monkeypatch, tmp_path):
    path = tmp_path / "s.jsonl"
    monkeypatch.setenv("SOM_STEP_LOG", str(path))
    scheduler = create_scheduler(max_num_batched_tokens=64, max_num_seqs=4)
    requests = create_requests(num_requests=1, num_tokens=100, max_tokens=50)
    _run(scheduler, requests, steps=3)
    scheduler.shutdown()
    rows = _read(path)
    (req,) = [r for r in rows if r["type"] == "req"]
    assert req["finish_ns"] is None and req["status"] == "RUNNING"
    assert all(
        r["ready_ns"] is not None and r["start_ns"] <= r["ready_ns"] <= r["end_ns"]
        for r in rows
        if r["type"] == "step"
    )


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("SOM_STEP_LOG", raising=False)
    assert create_scheduler().step_log is None


def test_rows_and_join(monkeypatch, tmp_path):
    path = tmp_path / "steps.jsonl"
    monkeypatch.setenv("SOM_STEP_LOG", str(path))
    monkeypatch.setenv("SOM_RANK", "1")
    scheduler = create_scheduler(max_num_batched_tokens=64, max_num_seqs=4)
    ids = [f"chatcmpl-{UUID}-aaaaaaaa", "plain"]
    requests = create_requests(
        num_requests=2, num_tokens=100, max_tokens=3, req_ids=ids
    )
    assert _run(scheduler, requests) > 3
    scheduler.step_log.close()

    rows = _read(path)
    steps = [row for row in rows if row["type"] == "step"]
    assert rows[0]["type"] == "meta" and rows[0]["rank"] == 1
    keys = {(row["rank"], row["epoch"], row["it"]) for row in steps}
    assert len(keys) == len(steps)
    # Step 0: the first request takes the whole 64-token budget, a prefill from h=0.
    first = steps[0]
    assert (first["n_prefill"], first["sum_q"], first["sum_qh"]) == (1, 64, 0)
    assert first["pair_sum"] == (64 * 64 + 64) // 2
    # Step 1: the first request's second chunk (h=64) and the second's first (h=0).
    n = requests[0].num_prompt_tokens
    q_a, q_b = n - 64, 64 - (n - 64)
    second = steps[1]
    assert second["n_prefill"] == 2
    assert second["sum_q"] == q_a + q_b
    assert second["sum_qh"] == q_a * 64
    assert second["sum_q2"] == q_a * q_a + q_b * q_b
    assert second["pair_sum"] == q_a * 64 + (q_a * q_a + q_b * q_b + q_a + q_b) // 2
    assert all(row["end_ns"] >= row["start_ns"] for row in steps)
    assert all(row["emitted"] <= row["n_prefill"] + row["decode_q"] for row in steps)
    # Every request: enqueued, scheduled, first token and finish in order.
    reqs = {row["request_id"]: row for row in rows if row["type"] == "req"}
    assert set(reqs) == {UUID, "plain"}
    for row in reqs.values():
        assert row["prompt_tokens"] == n and row["output_tokens"] == 3
        assert (
            row["enqueue_ns"]
            <= row["first_scheduled_ns"]
            <= row["first_token_ns"]
            <= row["finish_ns"]
        )
        assert row["local_tokens"] == 0 and row["external_tokens"] == 0
        assert row["recomputed_tokens"] == 0 and row["preemptions"] == 0
    # The join table has every scheduled request of every step.
    joins = _read(tmp_path / "steps.jsonl.join")
    assert len(joins) == len(steps)
    by_key = {(j["rank"], j["epoch"], j["it"]): j["reqs"] for j in joins}
    assert keys == set(by_key)
    for row in steps:
        entries = by_key[(row["rank"], row["epoch"], row["it"])]
        assert row["sum_q"] + row["decode_q"] == sum(e[2] for e in entries)
        assert row["emitted"] == sum(e[4] for e in entries)
        assert row["n_prefill"] == sum(e[1] == "prefill" for e in entries)


def test_overhead(monkeypatch, tmp_path, capsys):
    """Per-step cost of the log on 16 decodes, against the same loop without it."""

    def per_step(logged: bool) -> float:
        if logged:
            monkeypatch.setenv("SOM_STEP_LOG", str(tmp_path / "bench.jsonl"))
        else:
            monkeypatch.delenv("SOM_STEP_LOG", raising=False)
        scheduler = create_scheduler(max_num_seqs=16, num_blocks=20000)
        requests = create_requests(num_requests=16, num_tokens=200, max_tokens=2000)
        for request in requests:
            scheduler.add_request(request)
        for _ in range(20):  # prefill and warm up
            output = scheduler.schedule()
            scheduler.update_from_output(output, _output(scheduler, output))
        count, start = 1000, time.perf_counter()
        for _ in range(count):
            output = scheduler.schedule()
            scheduler.update_from_output(output, _output(scheduler, output))
        elapsed = (time.perf_counter() - start) / count
        if logged:
            scheduler.step_log.close()
        return elapsed

    per_step(False)
    base = min(per_step(False) for _ in range(3))
    logged = min(per_step(True) for _ in range(3))
    with capsys.disabled():
        print(
            f"\nstep log overhead: {(logged - base) * 1e6:.1f} us/step "
            f"(base {base * 1e6:.1f} us, logged {logged * 1e6:.1f} us, 16 decodes)"
        )
    assert logged - base < 500e-6
