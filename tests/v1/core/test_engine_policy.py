# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SOM_ENGINE_POLICY_FILE: the SOM scheduler knobs change between steps."""

import json
import os
from types import SimpleNamespace

import pytest

from vllm.v1.core.sched import engine_policy
from vllm.v1.core.sched.engine_policy import PolicyFile, SomKnobs, apply_document

from .test_bulk_step_guard import BULK, CHAT, add
from .test_step_prefill_budget import make, prefill_total


def write(path, doc):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        f.write(doc if isinstance(doc, str) else json.dumps(doc))
    os.replace(tmp, path)


@pytest.fixture
def policy(monkeypatch, tmp_path):
    path = str(tmp_path / "engine_policy.json")
    monkeypatch.setenv("SOM_ENGINE_POLICY_FILE", path)
    return path


def live(monkeypatch, **kwargs):
    scheduler, run = make(monkeypatch, **kwargs)
    scheduler.policy_file.interval_s = 0  # check the file on every step
    return scheduler, run


def test_unset_has_no_policy_file(monkeypatch):
    monkeypatch.delenv("SOM_ENGINE_POLICY_FILE", raising=False)
    scheduler, _ = make(monkeypatch, step=1000)
    assert scheduler.policy_file is None


def test_absent_or_unchanged_file_is_not_reparsed(monkeypatch, policy, tmp_path):
    reads = []
    real = json.loads
    monkeypatch.setattr(
        engine_policy,
        "json",
        SimpleNamespace(loads=lambda b: reads.append(1) or real(b)),
    )
    scheduler, run = live(monkeypatch, step=1000)
    run()  # file absent
    assert reads == []
    write(policy, {"step_prefill_budget": 900})
    run()
    run()
    run()
    assert reads == [1]
    assert scheduler.step_prefill_budget == 900


def test_poll_is_rate_limited(tmp_path):
    clock = [0.0]
    path = str(tmp_path / "p.json")
    file = PolicyFile(path, clock=lambda: clock[0])
    assert file.poll() is None
    write(path, {"step_prefill_budget": 5})
    assert file.poll() is None  # 0 s later: not checked yet
    clock[0] = 0.11
    assert file.poll() is not None


def test_changed_budget_applies_to_the_next_step(monkeypatch, policy):
    scheduler, run = live(monkeypatch, step=1700)
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "bulk", 4, 6000, BULK)
    run()
    assert prefill_total(run) == 1700
    write(policy, {"step_prefill_budget": 1000})
    run()
    assert prefill_total(run) == 1000


def test_startup_file_overrides_env(monkeypatch, policy):
    write(policy, {"step_prefill_budget": 800})
    scheduler, _ = live(monkeypatch, step=1700)
    assert scheduler.step_prefill_budget == 800


def test_guard_is_created_and_removed_live(monkeypatch, policy):
    scheduler, run = live(monkeypatch)
    assert scheduler.bulk_guard is None
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    add(scheduler, "bulk", 4, 6000, BULK)
    run()
    assert prefill_total(run) > 4000
    write(policy, {"bulk_step_budget": 500})
    run()
    assert scheduler.bulk_guard.budget == 500
    assert prefill_total(run) == 500
    write(policy, {"bulk_step_budget": None})
    run()
    assert scheduler.bulk_guard is None
    assert prefill_total(run) > 4000


def test_null_removes_the_step_pool(monkeypatch, policy):
    scheduler, run = live(monkeypatch, step=1000)
    write(policy, {"step_prefill_budget": None, "step_prefill_contended": True})
    run()
    assert scheduler.step_prefill_budget is None
    assert scheduler.step_prefill_contended is None


def test_contended_toggles_live(monkeypatch, policy):
    scheduler, run = live(monkeypatch, step=1000)
    assert scheduler.step_prefill_contended is None
    write(policy, {"step_prefill_contended": True, "bulk_step_hold_ms": 250})
    run()
    assert scheduler.step_prefill_contended.hold_s == 0.25
    write(policy, {"step_prefill_contended": False})
    run()
    assert scheduler.step_prefill_contended is None


@pytest.mark.parametrize(
    "doc",
    [
        "{not json",
        "[1]",
        {"step_prefill_budget": 0},
        {"step_prefill_budget": "10"},
        {"bulk_step_budget": True},
        {"bulk_step_hold_ms": -1},
        {"step_prefill_contended": "yes"},
        {"bulk_step_budget": 700, "step_prefill_budget": -3},  # all-or-nothing
    ],
)
def test_invalid_file_keeps_last_good(monkeypatch, policy, doc):
    scheduler, run = live(monkeypatch, step=1000)
    write(policy, {"step_prefill_budget": 900})
    run()
    write(policy, doc)
    run()
    assert scheduler.step_prefill_budget == 900
    assert scheduler.bulk_guard is None
    write(policy, {"step_prefill_budget": 800})  # a later good file applies
    run()
    assert scheduler.step_prefill_budget == 800


def test_budget_below_the_alignment_is_rejected(monkeypatch, policy):
    scheduler, run = live(
        monkeypatch, step=2000, block_size=1216, enable_prefix_caching=True
    )
    scheduler.need_mamba_block_aligned_split = True
    write(policy, {"step_prefill_budget": 1000})
    run()
    assert scheduler.step_prefill_budget == 2000
    write(policy, {"step_prefill_budget": 1216})
    run()
    assert scheduler.step_prefill_budget == 1216


def test_knobs_change_only_between_steps(monkeypatch, policy):
    scheduler, run = live(monkeypatch, step=1000)
    seen = []
    real = scheduler._poll_engine_policy

    def spy(*args, **kwargs):
        seen.append(scheduler.current_step)
        real(*args, **kwargs)

    scheduler._poll_engine_policy = spy
    add(scheduler, "chat", 1, 16, CHAT, max_tokens=1000)
    run()
    write(policy, {"step_prefill_budget": 900})
    run()
    run()
    # Polled exactly once per schedule(), before any scheduling decision.
    assert seen == [1, 2, 3]
    assert scheduler.som_knobs.step_prefill_budget == 900


def test_applied_values_are_logged(monkeypatch, policy, tmp_path):
    path = tmp_path / "s.jsonl"
    monkeypatch.setenv("SOM_STEP_LOG", str(path))
    scheduler, run = live(monkeypatch, step=1000)
    run()
    write(policy, {"step_prefill_budget": 900})
    run()
    mtime = os.stat(policy).st_mtime_ns
    scheduler.step_log.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    policies = [r for r in rows if r["type"] == "policy"]
    assert [r["step_prefill_budget"] for r in policies] == [1000, 900]
    assert policies[-1]["file_mtime_ns"] == mtime
    assert policies[-1]["bulk_step_budget"] is None


def test_apply_document_keeps_absent_keys():
    current = SomKnobs(bulk_step_budget=500, step_prefill_budget=900)
    assert apply_document({}, current) == current
    assert apply_document({"bulk_step_budget": None}, current).bulk_step_budget is None
    assert apply_document({"bulk_step_hold_ms": None}, current).bulk_step_hold_ms == 500
