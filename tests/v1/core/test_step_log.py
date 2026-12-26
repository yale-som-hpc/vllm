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


def _gpu_record(output, n: int, **kwargs):
    """The worker's timing record for a scheduled step."""
    from vllm.v1.metrics.stats import SchedulerIterationDetails

    return SchedulerIterationDetails(
        iteration_index=n,
        num_ctx_requests=0,
        num_ctx_tokens=0,
        num_generation_requests=0,
        num_generation_tokens=0,
        elapsed_ms=1.5,
        step_key=output.iteration_details.step_key,
        submit_ns=10 + n,
        padded_tokens=128,
        padded_reqs=4,
        num_reqs=2,
        cg_mode="PIECEWISE",
        cg_bucket=128,
        spec_k=3,
        skip_drafts=False,
        **kwargs,
    )


def test_gpu_rows_join_to_their_step_by_key_when_drained_late(monkeypatch, tmp_path):
    path = tmp_path / "s.jsonl"
    monkeypatch.setenv("SOM_STEP_LOG", str(path))
    monkeypatch.setenv("SOM_GPU_STEP_TIMING", "1")
    monkeypatch.setenv("SOM_RANK", "1")
    scheduler = create_scheduler(max_num_batched_tokens=64, max_num_seqs=4)
    for request in create_requests(num_requests=1, num_tokens=200, max_tokens=50):
        scheduler.add_request(request)
    outputs = [scheduler.schedule() for _ in range(4)]  # scheduled ahead of outputs
    keys = [o.iteration_details.step_key for o in outputs]
    assert len(set(keys)) == 4
    assert [k[2] for k in keys] == [0, 1, 2, 3] and {k[:2] for k in keys} == {
        (1, scheduler.step_log.epoch)
    }

    # Step 2's output carries the timings of steps 0 and 1; step 3's carries step 2's.
    records = {0: [], 1: [], 2: [0, 1], 3: [2]}
    for n, output in enumerate(outputs):
        runner_output = _output(scheduler, output)
        runner_output.iteration_records = [
            _gpu_record(outputs[i], i, timer_pending=1, timer_untimed=2)
            for i in records[n]
        ]
        scheduler.update_from_output(output, runner_output)
    scheduler.step_log.on_gpu_records(
        [_gpu_record(outputs[3], 3, timer_dropped=1)], seen_ns=5
    )
    scheduler.step_log.close()

    rows = _read(path)
    steps = {r["it"]: r for r in rows if r["type"] == "step"}
    gpu = [r for r in rows if r["type"] == "gpu"]
    assert [(r["rank"], r["epoch"], r["it"]) for r in gpu] == [
        (1, scheduler.step_log.epoch, i) for i in (0, 1, 2, 3)
    ]
    # Row 0 and 1 rode step 2's output (ready after step 2 was scheduled), never
    # their own: the key, not the position, says which step they time.
    assert gpu[0]["gpu_it"] == 0 and gpu[1]["gpu_it"] == 1
    assert gpu[0]["seen_ns"] == gpu[1]["seen_ns"] == steps[2]["end_ns"]
    assert all(r["it"] in steps for r in gpu)
    assert gpu[2]["padded_tokens"] == 128 and gpu[2]["cg_mode"] == "PIECEWISE"
    assert gpu[2]["submit_ns"] == 12 and gpu[2]["spec_k"] == 3
    summary = next(r for r in rows if r["type"] == "gpu_summary")
    assert summary["steps"] == 4 and summary["steps_with_gpu_row"] == 4
    assert summary["steps_without_gpu_row"] == 0
    assert summary["timer"]["dropped"] == 1


def test_steps_without_a_gpu_row_are_counted_and_dummies_kept_apart(
    monkeypatch, tmp_path
):
    path = tmp_path / "s.jsonl"
    monkeypatch.setenv("SOM_STEP_LOG", str(path))
    monkeypatch.setenv("SOM_GPU_STEP_TIMING", "1")
    scheduler = create_scheduler(max_num_batched_tokens=64, max_num_seqs=4)
    for request in create_requests(num_requests=1, num_tokens=200, max_tokens=50):
        scheduler.add_request(request)
    outputs = [scheduler.schedule() for _ in range(3)]
    scheduler.step_log.on_gpu_records([_gpu_record(outputs[1], 1)])
    dummy = _gpu_record(outputs[0], 7, timer_pending=2, timer_dummy=1)
    dummy.is_dummy, dummy.step_key = True, None
    unkeyed = _gpu_record(outputs[0], 8)
    unkeyed.step_key = None
    scheduler.step_log.on_gpu_records([dummy, unkeyed])
    scheduler.step_log.close()
    (summary,) = [r for r in _read(path) if r["type"] == "gpu_summary"]
    assert summary["steps"] == 3 and summary["steps_with_gpu_row"] == 1
    assert summary["steps_without_gpu_row"] == 2
    assert (summary["gpu_rows"], summary["gpu_dummy_rows"]) == (3, 1)
    assert summary["gpu_unkeyed_rows"] == 1
    assert summary["timer"]["pending"] == 0 and summary["timer"]["dummy"] == 0


def test_gpu_timing_off_changes_nothing(monkeypatch, tmp_path):
    path = tmp_path / "s.jsonl"
    monkeypatch.setenv("SOM_STEP_LOG", str(path))
    monkeypatch.delenv("SOM_GPU_STEP_TIMING", raising=False)
    scheduler = create_scheduler(max_num_batched_tokens=64, max_num_seqs=4)
    for request in create_requests(num_requests=1, num_tokens=100, max_tokens=3):
        scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.iteration_details is None
    scheduler.step_log.on_gpu_records(
        [
            _gpu_record_without_key(),
        ]
    )
    scheduler.step_log.close()
    rows = _read(path)
    (gpu,) = [r for r in rows if r["type"] == "gpu"]
    assert set(gpu) == {
        "type", "rank", "epoch", "gpu_it", "elapsed_ms", "is_dummy",
        "n_ctx_tokens", "n_gen_tokens", "seen_ns",
    }  # fmt: skip
    assert not any(r["type"] in ("gpu_summary", "bypass") for r in rows)
    assert rows[0]["gpu_step_timing"] is False


def _gpu_record_without_key():
    from vllm.v1.metrics.stats import SchedulerIterationDetails

    return SchedulerIterationDetails(
        iteration_index=0,
        num_ctx_requests=0,
        num_ctx_tokens=1,
        num_generation_requests=0,
        num_generation_tokens=2,
        elapsed_ms=1.0,
    )


# Bypass accounting ---------------------------------------------------------

BULK_ID = "0b3f5a52-7a54-4d35-9d2c-2f1f7c1d9a11"
SHORT_ID = "0b3f5a52-7a54-4d35-9d2c-2f1f7c1d9a12"
SHORT2_ID = "0b3f5a52-7a54-4d35-9d2c-2f1f7c1d9a13"


def _bypass_scheduler(monkeypatch, tmp_path, **kwargs):
    monkeypatch.setenv("SOM_STEP_LOG", str(tmp_path / "s.jsonl"))
    monkeypatch.setenv("SOM_BYPASS_DETAIL", "1")
    monkeypatch.setenv("SOM_RANK", "1")
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    return create_scheduler(**kwargs)


def _steps_and_bypasses(scheduler, tmp_path):
    scheduler.step_log.close()
    rows = _read(tmp_path / "s.jsonl")
    return (
        [r for r in rows if r["type"] == "step"],
        [r for r in rows if r["type"] == "bypass"],
    )


def test_kv_blocked_head_is_counted_as_bypassed(monkeypatch, tmp_path):
    # 19 usable blocks: the long request cannot allocate its first chunk, the
    # short one needs 7 blocks.
    scheduler = _bypass_scheduler(
        monkeypatch,
        tmp_path,
        max_num_seqs=8,
        max_model_len=4096,
        max_num_batched_tokens=2048,
        long_prefill_budget=600,
        long_prefill_skip_blocked=True,
        num_blocks=20,
    )
    long_req, short_req = (
        create_requests(num_requests=1, num_tokens=n, max_tokens=5, req_ids=[rid])[0]
        for n, rid in ((3000, BULK_ID), (100, SHORT_ID))
    )
    scheduler.add_request(long_req)
    scheduler.add_request(short_req)
    output = scheduler.schedule()
    assert list(output.num_scheduled_tokens) == [SHORT_ID]
    scheduler.update_from_output(output, _output(scheduler, output))
    steps, bypasses = _steps_and_bypasses(scheduler, tmp_path)
    (step,) = steps
    assert {k: v for k, v in step.items() if k.startswith("bypass_")} == dict(
        bypass_bulk_cap=0,
        bypass_prefill_budget=0,
        bypass_kv=1,
        bypass_priority=0,
        bypass_other=0,
    )
    (detail,) = bypasses
    assert detail == dict(
        type="bypass",
        rank=1,
        epoch=scheduler.step_log.epoch,
        it=step["it"],
        request_id=BULK_ID,
        ahead_request_id=SHORT_ID,
        queue="waiting",
        reason="kv",
    )


def test_in_order_starts_in_one_step_are_not_a_bypass(monkeypatch, tmp_path):
    scheduler = _bypass_scheduler(monkeypatch, tmp_path, max_num_seqs=8)
    for rid in (BULK_ID, SHORT_ID, SHORT2_ID):
        scheduler.add_request(
            create_requests(num_requests=1, num_tokens=50, max_tokens=5, req_ids=[rid])[
                0
            ]
        )
    output = scheduler.schedule()
    assert list(output.num_scheduled_tokens) == [BULK_ID, SHORT_ID, SHORT2_ID]
    scheduler.update_from_output(output, _output(scheduler, output))
    steps, bypasses = _steps_and_bypasses(scheduler, tmp_path)
    assert bypasses == []
    assert all(
        steps[0][f"bypass_{r}"] == 0
        for r in ("bulk_cap", "prefill_budget", "kv", "priority", "other")
    )


def test_a_skipped_head_with_nothing_started_after_it_is_not_a_bypass(
    monkeypatch, tmp_path
):
    scheduler = _bypass_scheduler(
        monkeypatch,
        tmp_path,
        max_num_seqs=8,
        max_model_len=4096,
        max_num_batched_tokens=2048,
        long_prefill_budget=600,
        long_prefill_skip_blocked=True,
        num_blocks=20,
    )
    scheduler.add_request(
        create_requests(
            num_requests=1, num_tokens=3000, max_tokens=5, req_ids=[BULK_ID]
        )[0]
    )
    scheduler.add_request(
        create_requests(
            num_requests=1, num_tokens=3000, max_tokens=5, req_ids=[SHORT_ID]
        )[0]
    )
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {}
    assert not scheduler.step_log._open


def test_a_bulk_guard_skip_is_counted_as_bulk_cap(monkeypatch, tmp_path):
    from vllm.v1.request import Request

    from .test_bulk_step_guard import BULK, CHAT, add, make

    monkeypatch.setenv("SOM_STEP_LOG", str(tmp_path / "s.jsonl"))
    monkeypatch.setenv("SOM_QUEUE_PRIORITY_MAX", "0")  # arrival order across classes
    try:
        scheduler, step, _ = make(monkeypatch, budget=100)
        add(scheduler, "chat", 1, 50, CHAT)
        step()  # an interactive request is present, so the guard is active
        # bulk0 takes the whole bulk budget; bulk1 is skipped at the head by the
        # guard and chat1, behind it in arrival order, starts.
        add(scheduler, "bulk", 2, 500, BULK)
        add(scheduler, "chat", 1, 50, CHAT, first=1)
        scheduled = step()
        assert set(scheduled) == {"chat0", "bulk0", "chat1"}
    finally:
        Request.queue_priority_max = None
    scheduler.step_log.close()
    rows = _read(tmp_path / "s.jsonl")
    steps = [r for r in rows if r["type"] == "step"]
    assert steps[-1]["bypass_bulk_cap"] == 1
    assert sum(steps[-1][f"bypass_{r}"] for r in ("kv", "priority", "other")) == 0


def test_every_reason_has_its_own_step_column(monkeypatch, tmp_path):
    scheduler = _bypass_scheduler(monkeypatch, tmp_path, max_num_seqs=8)
    requests = create_requests(
        num_requests=8,
        num_tokens=20,
        max_tokens=5,
        req_ids=[f"{BULK_ID[:-1]}{i}" for i in range(8)],
    )
    for request in requests[:1]:
        scheduler.add_request(request)
    output = scheduler.schedule()
    # The scheduler's own bypasses, replaced by a synthetic set.
    skipped, ahead = requests[1:7], requests[7]
    reasons = ["bulk_cap", "prefill_budget", "kv", "priority", "other", "kv"]
    scheduler.step_log._open.clear()
    scheduler.step_log.iteration -= 1
    scheduler.step_log.on_schedule(
        0,
        output,
        [requests[0]],
        [],
        0,
        1,
        6,
        bypasses=[(r, why, "waiting", ahead) for r, why in zip(skipped, reasons)],
    )
    scheduler.update_from_output(output, _output(scheduler, output))
    steps, bypasses = _steps_and_bypasses(scheduler, tmp_path)
    (step,) = steps
    assert [step[f"bypass_{r}"] for r in step_log_module.BYPASS_REASONS] == [
        1,
        1,
        2,
        1,
        1,
    ]
    assert [b["reason"] for b in bypasses] == reasons
    assert {b["ahead_request_id"] for b in bypasses} == {ahead.request_id}
