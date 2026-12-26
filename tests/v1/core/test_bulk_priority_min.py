# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SOM_BULK_PRIORITY_MIN: priorities from 1 up to the minimum are ordered but
neither trigger nor suffer the bulk step guard and the contended step pool."""

import json

import pytest

from vllm.v1.core.sched.engine_policy import SomKnobs, apply_document

from .test_bulk_step_guard import CHAT, add, make, total
from .test_step_prefill_budget import make as make_pool

MID = 1  # in-share throughput tier when the minimum is 2
OVER = 2


def guard(monkeypatch, bulk_min, **kwargs):
    monkeypatch.setenv("SOM_BULK_PRIORITY_MIN", str(bulk_min))
    return make(monkeypatch, **kwargs)


def test_default_is_one_and_matches_today(monkeypatch):
    monkeypatch.delenv("SOM_BULK_PRIORITY_MIN", raising=False)
    scheduler, step, _ = make(monkeypatch, budget=1000)
    assert scheduler.bulk_priority_min == 1
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    step()
    add(scheduler, "mid", 6, 700, MID)
    step()
    assert step.bulk_prefill == 1000


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_bad_env_is_rejected(monkeypatch, value):
    monkeypatch.setenv("SOM_BULK_PRIORITY_MIN", value)
    with pytest.raises(ValueError, match="SOM_BULK_PRIORITY_MIN"):
        make(monkeypatch)


def test_mid_priority_alone_is_never_capped(monkeypatch):
    scheduler, step, _ = guard(monkeypatch, 2, budget=500, decodes=1)
    add(scheduler, "mid", 4, 700, MID)
    scheduled = step()
    assert total(scheduled, "mid") == 2048
    assert len(scheduled) == 3


def test_mid_priority_does_not_trigger_the_guard_for_bulk(monkeypatch):
    scheduler, step, _ = guard(monkeypatch, 2, budget=500)
    add(scheduler, "mid", 1, 16, MID, max_tokens=1000)
    step()
    add(scheduler, "over", 2, 700, OVER)
    step()
    assert step.bulk_prefill == 1400  # nothing at priority 0: no cap


def test_priority_zero_with_over_share_behaves_like_zero_with_one(monkeypatch):
    scheduler, step, _ = guard(monkeypatch, 2, budget=1000)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    step()
    add(scheduler, "over", 6, 700, OVER)
    seen = []
    for _ in range(6):
        scheduled = step()
        seen.append(step.bulk_prefill)
        assert scheduled["chat0"] == 1
    assert max(seen) <= 1000 and seen[0] == 1000


def test_mid_priority_is_not_capped_while_chat_runs(monkeypatch):
    scheduler, step, _ = guard(monkeypatch, 2, budget=500)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    step()
    add(scheduler, "mid", 2, 700, MID)
    scheduled = step()
    assert total(scheduled, "mid") == 1400


def test_decode_cap_counts_only_over_share(monkeypatch):
    scheduler, step, _ = guard(monkeypatch, 2, decodes=1)
    add(scheduler, "mid", 3, 100, MID)
    add(scheduler, "chat", 1, 100, CHAT)
    step()
    add(scheduler, "over", 3, 100, OVER)
    step()
    over_running = [r for r in scheduler.running if r.priority >= 2]
    assert len(over_running) <= 1
    assert sum(1 for r in scheduler.running if r.priority == MID) == 3


def test_mid_priority_waits_behind_priority_zero(monkeypatch):
    monkeypatch.setenv("SOM_BULK_PRIORITY_MIN", "2")
    scheduler, step, _ = make(monkeypatch)
    add(scheduler, "mid", 1, 1500, MID)
    add(scheduler, "chat", 1, 1500, CHAT)
    scheduled = step()
    assert scheduled["chat0"] == 1500
    assert scheduled["mid0"] == 548


def test_contended_pool_ignores_mid_priority(monkeypatch):
    monkeypatch.setenv("SOM_STEP_PREFILL_CONTENDED", "1")
    monkeypatch.setenv("SOM_BULK_PRIORITY_MIN", "2")
    scheduler, run = make_pool(monkeypatch, step=1700)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    add(scheduler, "mid", 1, 20, MID, max_tokens=1000)
    run()
    add(scheduler, "agent", 1, 6000, CHAT, max_tokens=1)
    assert run()["agent0"] == 6000  # no bulk present: lone pool stays off
    add(scheduler, "over", 1, 20, OVER, max_tokens=1000)
    run()
    add(scheduler, "agent", 1, 6000, CHAT, max_tokens=1, first=1)
    run()
    assert run.last["prefill"]["agent1"] == 1700


def test_live_policy_key():
    base = SomKnobs()
    assert base.bulk_priority_min == 1
    assert apply_document({"bulk_priority_min": 2}, base).bulk_priority_min == 2
    assert (
        apply_document(
            {"bulk_priority_min": None}, SomKnobs(bulk_priority_min=3)
        ).bulk_priority_min
        == 1
    )
    for bad in (0, -1, 1.5, "2", True):
        with pytest.raises(ValueError, match="bulk_priority_min"):
            apply_document({"bulk_priority_min": bad}, base)


def test_live_policy_file_changes_the_threshold(monkeypatch, tmp_path):
    path = tmp_path / "policy.json"
    monkeypatch.setenv("SOM_ENGINE_POLICY_FILE", str(path))
    scheduler, step, _ = make(monkeypatch, budget=1000)
    scheduler.policy_file.interval_s = 0
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    step()
    path.write_text(json.dumps({"bulk_priority_min": 2}))
    add(scheduler, "mid", 2, 700, MID)
    step()
    assert scheduler.bulk_priority_min == 2
    assert scheduler.som_knobs.bulk_priority_min == 2
    assert step.bulk_prefill == 1400
