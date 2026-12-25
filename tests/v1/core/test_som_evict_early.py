# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request "evict early" hint (vllm_xargs som_evict_early=1).

A hinted request's freed blocks go to the middle eviction tier: after uncached
free blocks, before normally freed cached blocks. They stay prefix-cache hits
until actually evicted.
"""

from types import SimpleNamespace

import pytest

import vllm.v1.core.kv_cache_manager as kv_cache_manager
from vllm.sampling_params import SamplingParams
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.som_cohort import Cohort, Deferred, Disabled
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def _request(rid: str, hint: bool, reused=()) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=rid, evict_early=hint, reused_block_ids=set(reused)
    )


class _Harness:
    """Just enough manager/coordinator to drive policy.release()."""

    def __init__(self):
        self.block_pool = BlockPool(
            num_gpu_blocks=16, enable_caching=True, hash_block_size=16
        )
        self.owned: dict[str, list[KVCacheBlock]] = {}
        self.coordinator = SimpleNamespace(free=self._free)

    def allocate(self, rid: str, n: int, tag: str) -> list[KVCacheBlock]:
        blocks = self.block_pool.get_new_blocks(n)
        for i, block in enumerate(blocks):
            block.set_block_hash(
                make_block_hash_with_group_id(BlockHash(f"{tag}{i}".encode()), 0)
            )
            self.block_pool.cached_block_hash_to_block.insert(
                block.block_hash, block
            )
        self.owned[rid] = blocks
        return blocks

    def _free(self, request):
        # Tail-first, like the real coordinator.
        self.block_pool.free_blocks(reversed(self.owned[request.request_id]))

    def get_blocks(self, rid):
        return SimpleNamespace(blocks=(self.owned[rid],))

    def free_order(self) -> list[int]:
        queue = self.block_pool.free_block_queue
        return [b.block_id for b in queue.get_all_free_blocks()]


def _policies():
    return [Disabled(), Cohort(budget=1 << 20, minimum=65536)]


@pytest.mark.parametrize("policy", _policies(), ids=["disabled", "cohort"])
def test_hinted_blocks_evict_before_unhinted(policy):
    h = _Harness()
    plain = h.allocate("plain", 3, "p")
    hinted = h.allocate("hinted", 3, "h")

    # The unhinted request is freed first, so by plain LRU it evicts first.
    policy.release(h, _request("plain", False))
    policy.release(h, _request("hinted", True))

    ids = h.free_order()
    plain_ids = [b.block_id for b in reversed(plain)]
    hinted_ids = [b.block_id for b in reversed(hinted)]
    assert ids[-3:] == plain_ids
    assert ids[-6:-3] == hinted_ids
    # Hinted blocks are still prefix-cache hits until evicted.
    for block in hinted + plain:
        assert h.block_pool.cached_block_hash_to_block.get_one_block(
            block.block_hash
        ) is block
        assert block.block_hash is not None

    # Evict: the hinted blocks are handed out (and lose their hash) first.
    # (Uncached free blocks come before them, so drain those too.)
    n_uncached = len(ids) - 6
    got = h.block_pool.get_new_blocks(n_uncached + 3)
    # (The pool may reorder a batch by block id, so compare as sets.)
    assert {b.block_id for b in got} >= set(hinted_ids)
    assert not {b.block_id for b in got} & set(plain_ids)
    for block in hinted:
        assert block.block_hash is None
    for block in plain:
        assert block.block_hash is not None


@pytest.mark.parametrize("policy", _policies(), ids=["disabled", "cohort"])
def test_unhinted_release_is_unchanged(policy):
    h = _Harness()
    first = h.allocate("a", 2, "a")
    second = h.allocate("b", 2, "b")
    policy.release(h, _request("a", False))
    policy.release(h, _request("b", False))
    assert h.free_order()[-4:] == [
        b.block_id for b in (*reversed(first), *reversed(second))
    ]


def test_shared_block_still_referenced_is_not_demoted():
    h = _Harness()
    blocks = h.allocate("hinted", 2, "h")
    h.block_pool.touch([blocks[0]])  # another request holds the head block
    Disabled().release(h, _request("hinted", True))
    assert blocks[0].ref_cnt == 1
    assert blocks[0].block_id not in h.free_order()
    assert blocks[1].block_id in h.free_order()


def test_deferred_free_keeps_hint(monkeypatch):
    for policy in _policies():
        h2 = _Harness()
        blocks = h2.allocate("hinted", 3, "h")
        other = h2.allocate("plain", 2, "p")
        monkeypatch.setattr(kv_cache_manager, "policy", policy)
        manager = SimpleNamespace(
            block_pool=h2.block_pool,
            coordinator=SimpleNamespace(
                pop_blocks_for_free=lambda r, h2=h2: list(
                    reversed(h2.owned[r.request_id])
                )
            ),
        )
        manager.free_blocks = lambda b, m=manager: KVCacheManager.free_blocks(m, b)
        popped_plain = KVCacheManager.pop_blocks_for_free(
            manager, _request("plain", False)
        )
        popped_hinted = KVCacheManager.pop_blocks_for_free(
            manager, _request("hinted", True)
        )
        assert not isinstance(popped_plain, Deferred)
        assert isinstance(popped_hinted, Deferred)
        KVCacheManager.free_blocks(manager, popped_plain)
        KVCacheManager.free_blocks(manager, popped_hinted)
        ids = h2.free_order()
        assert ids[-2:] == [b.block_id for b in reversed(other)]
        assert ids[-5:-2] == [b.block_id for b in reversed(blocks)]


def test_cached_head_survives_demote_pop_append_demote():
    blocks = [KVCacheBlock(block_id=i) for i in range(10)]
    queue = FreeKVCacheBlockQueue(blocks[:1])  # [0] uncached
    queue.append_n(blocks[1:4])  # [0 | 1 2 3], cached head = 1

    queue.remove(blocks[2])
    queue.insert_before_cached([blocks[2]])  # demote 2
    assert [b.block_id for b in queue.get_all_free_blocks()] == [0, 2, 1, 3]

    # Pop past the head: 0, 2, 1 leave; head must move to 3.
    assert [b.block_id for b in queue.popleft_n(3)] == [0, 2, 1]
    queue.insert_before_cached([blocks[4]])
    assert [b.block_id for b in queue.get_all_free_blocks()] == [4, 3]

    queue.append(blocks[5])  # [4 3 5]
    queue.remove(blocks[5])
    queue.append(blocks[6])
    queue.insert_before_cached([blocks[7]])  # demote after append
    assert [b.block_id for b in queue.get_all_free_blocks()] == [4, 7, 3, 6]

    # Drain completely: head resets, later demote goes to the tail.
    queue.popleft_n(queue.num_free_blocks)
    queue.insert_before_cached([blocks[8]])
    queue.append(blocks[9])
    assert [b.block_id for b in queue.get_all_free_blocks()] == [8, 9]


@pytest.mark.parametrize(
    "extra_args, expected",
    [
        (None, False),
        ({}, False),
        ({"som_evict_early": 1}, True),
        ({"som_evict_early": 0}, False),
        ({"som_evict_early": "1"}, False),
    ],
)
def test_request_reads_hint(extra_args, expected):
    params = SamplingParams(max_tokens=4, extra_args=extra_args)
    request = Request(
        request_id="r",
        prompt_token_ids=[1, 2, 3],
        sampling_params=params,
        pooling_params=None,
    )
    assert request.evict_early is expected


def _prefix_hit_scenario(h):
    """'other' computed a prefix and freed it normally; 'hinted' reuses it and
    computes two more blocks of its own."""
    prefix = h.allocate("other", 3, "x")
    h.block_pool.free_blocks(reversed(prefix))
    h.block_pool.touch(prefix)  # prefix-cache hit by the hinted request
    own = h.allocate("hinted", 2, "own")
    h.owned["hinted"] = prefix + own
    return prefix, own


@pytest.mark.parametrize("policy", _policies(), ids=["disabled", "cohort"])
def test_hinted_request_demotes_only_blocks_it_computed(policy):
    h = _Harness()
    prefix, own = _prefix_hit_scenario(h)
    reused = {b.block_id for b in prefix}
    policy.release(h, _request("hinted", True, reused))

    ids = h.free_order()
    own_ids = [b.block_id for b in reversed(own)]
    prefix_ids = [b.block_id for b in reversed(prefix)]
    # Own blocks sit in the middle tier; the shared prefix keeps normal LRU
    # position at the tail, behind them.
    assert ids[-5:] == own_ids + prefix_ids

    n_uncached = len(ids) - 5
    got = {b.block_id for b in h.block_pool.get_new_blocks(n_uncached + 2)}
    assert set(own_ids) <= got
    assert not got & set(prefix_ids)
    assert all(b.block_hash is not None for b in prefix)


def test_deferred_free_skips_reused_blocks(monkeypatch):
    for policy in _policies():
        h = _Harness()
        prefix, own = _prefix_hit_scenario(h)
        monkeypatch.setattr(kv_cache_manager, "policy", policy)
        manager = SimpleNamespace(
            block_pool=h.block_pool,
            coordinator=SimpleNamespace(
                pop_blocks_for_free=lambda r: list(reversed(h.owned[r.request_id]))
            ),
        )
        request = _request("hinted", True, {b.block_id for b in prefix})
        popped = KVCacheManager.pop_blocks_for_free(manager, request)
        assert isinstance(popped, Deferred)
        KVCacheManager.free_blocks(manager, popped)
        ids = h.free_order()
        assert ids[-5:] == [b.block_id for b in (*reversed(own), *reversed(prefix))]


def test_hinted_release_does_not_log_but_cohort_release_does(capsys):
    h = _Harness()
    h.allocate("hinted", 2, "h")
    Cohort(budget=1 << 20, minimum=65536).release(h, _request("hinted", True))
    assert "SOM_COHORT" not in capsys.readouterr().out

    cohort = Cohort(budget=1 << 20, minimum=65536)
    cohort.pending["c"] = True
    h.allocate("c", 2, "c")
    cohort.release(h, _request("c", False))
    assert "SOM_COHORT" in capsys.readouterr().out
