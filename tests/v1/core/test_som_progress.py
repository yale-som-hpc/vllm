# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ProgressTracker: cumulative raw counters, cadence, terminal snapshots, summaries."""

import math

import pytest

from vllm.v1.core.sched.som_progress import ProgressTracker

pytestmark = pytest.mark.cpu_test


def _tracker(**kwargs):
    kwargs.setdefault("rank", 0)
    kwargs.setdefault("epoch", 7)
    return ProgressTracker(**kwargs)


def test_chunked_prefill_counts_tokens_and_pairs():
    t = _tracker()
    chunks = ((40, 0), (40, 40), (20, 80))  # (q, h): h is the context before the chunk
    for q, h in chunks:
        t.on_step(None, [("a", q, h)], [])
    r = t.terminal("a", "finished")
    assert r["prefill_q"] == 100
    assert r["prefill_pairs"] == sum(q * h + q * (q + 1) // 2 for q, h in chunks)
    assert (r["decode_steps"], r["decode_w"], r["emitted"]) == (0, 0.0, 0)


def test_decode_weight_follows_the_batch_size_of_each_step():
    t = _tracker()
    t.on_step(None, [], ["a"])
    t.on_step(None, [], ["a", "b", "c", "d"])
    t.on_step(None, [("e", 5, 0)], ["a", "b"])
    a = t.terminal("a", "finished")
    b = t.terminal("b", "finished")
    assert a["decode_steps"] == 3 and b["decode_steps"] == 2
    assert a["decode_w"] == pytest.approx(1 + 0.5 + 1 / math.sqrt(2))
    assert b["decode_w"] == pytest.approx(0.5 + 1 / math.sqrt(2))


def test_prefill_step_is_not_a_decode_step():
    t = _tracker()
    t.on_step(None, [("a", 8, 0)], [])
    t.on_emitted("a", 1)  # first token on the last prefill step
    t.on_step(None, [], ["a"])
    r = t.terminal("a", "finished")
    assert (r["decode_steps"], r["emitted"], r["prefill_q"]) == (1, 1, 8)


def test_replay_after_preemption_adds_prefill_again():
    t = _tracker()
    t.on_step(None, [("a", 10, 0)], [])
    t.on_step(None, [], ["a"])
    t.on_step(None, [("a", 11, 0)], [])  # preempted: the context is computed again
    r = t.terminal("a", "finished")
    assert r["prefill_q"] == 21 and r["decode_steps"] == 1


def test_snapshots_are_cumulative_and_at_most_every_k_steps():
    t = _tracker(every=4)
    sent = []
    for step in range(1, 13):
        t.on_step(None, [], ["a"])
        sent += [(step, r) for r in t.drain()]
    assert [s for s, _ in sent] == [4, 8, 12]
    assert [r["decode_steps"] for _, r in sent] == [4, 8, 12]
    assert [r["seq"] for _, r in sent] == [1, 2, 3]
    assert not any(r["terminal"] for _, r in sent)


def test_unchanged_request_is_not_resent():
    t = _tracker(every=2)
    t.on_step(None, [], ["a"])
    t.on_step(None, [], ["a"])
    assert len(t.drain()) == 1
    t.on_step(None, [], ["b"])
    t.on_step(None, [], ["b"])
    assert [r["request_id"] for r in t.drain()] == ["b"]


def test_terminal_is_always_emitted_and_forgets_the_request():
    t = _tracker(every=1000)
    t.on_step(None, [], ["a"])
    assert t.drain() == []
    r = t.terminal("a", "aborted")
    assert r["terminal"] and r["reason"] == "aborted" and r["decode_steps"] == 1
    z = t.terminal("never", "aborted")  # an attempt that never ran: zeros
    assert z["terminal"] and z["decode_steps"] == z["prefill_q"] == 0
    assert z["seq"] == r["seq"] + 1


def test_gateway_id_is_applied():
    t = _tracker(gateway_id=lambda engine_id: engine_id.split("|")[0])
    t.on_step(None, [], ["gw1|x"])
    assert t.terminal("gw1|x", "finished")["request_id"] == "gw1"


def test_summary_carries_features_elapsed_config_and_missing_counts():
    now = [0.0]
    t = _tracker(timed=True, summary_interval_s=5, clock=lambda: now[0])
    t.on_step(10, [("a", 100, 50)], ["b", "c", "d", "e"])
    t.on_step(11, [], ["b"])
    t.on_step(12, [], ["b"])  # its time never arrives
    t.on_elapsed(10, 20.0, "PIECEWISE", 8)
    t.on_elapsed(11, 6.0, "FULL", 8)
    assert t.drain() == []  # window not due
    now[0] = 6.0
    (s,) = t.drain()
    assert s["kind"] == "summary"
    assert s["n_steps"] == 2 and s["n_scheduled"] == 3
    assert s["elapsed_ms"] == pytest.approx(26.0)
    assert s["prefill_steps"] == 1 and s["sum_ln_k"] == 0.0
    assert s["prefill_tokens"] == 100 and s["pairs"] == 100 * 50 + 100 * 101 // 2
    assert s["sqrt_n_decode"] == pytest.approx(2.0 + 1.0)
    assert (s["it_first"], s["it_last"]) == (10, 11)
    assert s["config"] == "FULL/8:1;PIECEWISE/8:1"
    assert s["rank"] == 0 and s["epoch"] == 7
    assert t.drain() == []  # window reset


def test_summary_without_gpu_timing_has_no_elapsed():
    now = [0.0]
    t = _tracker(timed=False, summary_interval_s=1, clock=lambda: now[0])
    t.drain()
    t.on_step(None, [("a", 8, 0), ("b", 8, 0)], ["c"])
    t.on_elapsed(0, 5.0)  # ignored: nothing was announced
    now[0] = 2.0
    (s,) = t.drain()
    assert s["elapsed_ms"] is None and s["n_steps"] == 1
    assert s["sum_ln_k"] == pytest.approx(math.log(2))


def test_open_steps_are_bounded_and_evictions_counted_missing():
    now = [0.0]
    t = _tracker(
        timed=True, max_open_steps=3, summary_interval_s=1, clock=lambda: now[0]
    )
    t.drain()
    for i in range(10):
        t.on_step(i, [], ["a"])
    t.on_elapsed(0, 1.0)  # evicted
    t.on_elapsed(9, 1.0)
    now[0] = 2.0
    (s,) = t.drain()
    assert s["n_steps"] == 1 and s["missing"] == 7
