"""One scheduler process per TP1 replica. Hints change priority only."""

from collections import Counter, OrderedDict, defaultdict
import json
import os
from time import monotonic


class Cohort:
    """Budget the GPU-preferred working set. Leave space for transient loads."""

    def __init__(self, budget, minimum=65536, expiry=600, store_all=False):
        if not minimum <= budget <= 5_000_000:
            raise ValueError("invalid cohort token budget")
        # With one node-wide host tier either rank may serve a returning session, so a
        # block the cohort keeps "HBM only" is invisible to the peer: store everything.
        self.store_all = store_all
        self.budget = budget
        self.minimum = minimum
        self.expiry = expiry
        self.resident = OrderedDict()
        self.pending = OrderedDict()
        self.counts = Counter()
        self.used = 0

    def decide(self, request, stride, now):
        length = request.num_prompt_tokens
        if length < self.minimum:
            return False
        hashes = request.block_hashes
        index = max(0, self.minimum // stride - 1)
        if index >= len(hashes):
            return True
        # Cumulative worker hash already incorporates the namespace salt.
        # This is only a locality estimate, never a substitute for KV lookup.
        key = hashes[index]
        while self.resident:
            _, last = next(iter(self.resident.values()))
            if now - last <= self.expiry:
                break
            self.used -= self.resident.popitem(last=False)[1][0]
        before, _ = self.resident.pop(key, (0, now))
        self.used -= before
        cost = max(before, length)
        if self.used + cost > self.budget:
            self.counts["overflow"] += 1
            return True
        self.resident[key] = (cost, now)
        self.used += cost
        self.counts["return" if before else "admit"] += 1
        return False

    def register(self, request, stride):
        self.pending[request.request_id] = self.decide(request, stride, monotonic())
        if len(self.pending) > 4096:
            self.pending.popitem(last=False)

    def offer(self, rid, keys, trigger):
        if (
            self.store_all
            or trigger.value == "on_preemption"
            or self.pending.get(rid, True)
        ):
            return keys
        self.counts["bypass_keys"] += len(keys)
        return ()

    def release(self, manager, request):
        # Only release via upstream's normal lifetime machinery. Save object
        # references (never the KV payload) to reorder after dropping our refs.
        cohort = self.pending.get(request.request_id, False)
        hinted = evicts_early(request)
        if not (cohort or hinted):
            manager.coordinator.free(request)
            return
        # A hinted request demotes only blocks it computed, never prefix-cache
        # hits that other conversations may still want.
        skip = request.reused_block_ids if hinted and not cohort else ()
        blocks = _computed_blocks(manager, request, skip)
        manager.coordinator.free(request)
        self.demote(manager, blocks, quiet=not cohort)

    def protected(self, block):
        return False

    def demote(self, manager, blocks, quiet=False):
        quiet = quiet or getattr(blocks, "quiet", False)
        reused = getattr(blocks, "reused", ())
        pools = defaultdict(dict)
        for block in blocks:
            if block.is_null or block.ref_cnt or block.block_hash is None:
                continue
            if block.block_id in reused:
                continue
            if self.protected(block):
                self.counts["preserved"] += 1
                continue
            pool = block.pool() if block.pool is not None else manager.block_pool
            if pool is not None:
                pools[pool][block.block_id] = block
        for pool, unique in pools.items():
            pool.deprioritize_blocks(unique.values())
            self.counts["reordered"] += len(unique)
        if not quiet:
            print(
                "SOM_COHORT " + json.dumps(dict(self.counts, tokens=self.used)),
                flush=True,
            )


class BranchCohort(Cohort):
    """Track actual cumulative hash extents, not one maximum per conversation."""

    def decide(self, request, stride, now):
        length = request.num_prompt_tokens
        if length < self.minimum:
            return False
        # Ignore incomplete trailing blocks and any already generated tokens.
        n = length // stride
        if not n or len(request.block_hashes) < n:
            self.counts["incomplete"] += 1
            return True
        while self.resident:
            cost, last = next(iter(self.resident.values()))
            if now - last <= self.expiry:
                break
            self.resident.popitem(last=False)
            self.used -= cost

        keys = request.block_hashes[:n]
        existing = sum(key in self.resident for key in keys)
        overflow = self.used + (n - existing) * stride > self.budget
        for key in keys:
            if key not in self.resident:
                if overflow:
                    continue
                self.used += stride
            self.resident[key] = (stride, now)
            self.resident.move_to_end(key)
        self.counts["shared_tokens"] += existing * stride
        self.counts["overflow" if overflow else "return" if existing else "admit"] += 1
        return overflow

    def protected(self, block):
        from vllm.v1.core.kv_cache_utils import get_block_hash

        return get_block_hash(block.block_hash) in self.resident


def evicts_early(request):
    """Per-request hint (vllm_xargs som_evict_early=1)."""
    return getattr(request, "evict_early", False) is True


class Deferred(list):
    """Keep priority with a deferred release, even after request retirement.

    `reused` holds ids of blocks the request took from the prefix cache; a
    hinted request never demotes those. `quiet` suppresses cohort logging for
    a release that was only hinted.
    """

    def __init__(self, blocks=(), reused=frozenset(), quiet=False):
        super().__init__(blocks)
        self.reused = reused
        self.quiet = quiet


def _computed_blocks(manager, request, skip):
    groups = manager.get_blocks(request.request_id).blocks
    return [
        b
        for group in groups
        for b in reversed(group)
        if not b.is_null and b.block_id not in skip
    ]


class Disabled:
    """SOM_COHORT unset or 0: exactly upstream's behaviour at every hook.

    Fork guard: with SOM_COHORT unset or 0 this class is installed; unset keeps upstream behaviour.
    """

    pending: dict = {}

    def register(self, request, stride):
        pass

    def offer(self, rid, keys, trigger):
        return keys

    def release(self, manager, request):
        if not evicts_early(request):
            manager.coordinator.free(request)
            return
        blocks = _computed_blocks(manager, request, request.reused_block_ids)
        manager.coordinator.free(request)
        self.demote(manager, blocks)

    def demote(self, manager, blocks):
        reused = getattr(blocks, "reused", ())
        pools = defaultdict(dict)
        for block in blocks:
            if block.is_null or block.ref_cnt or block.block_hash is None:
                continue
            if block.block_id in reused:
                continue
            pool = block.pool() if block.pool is not None else manager.block_pool
            if pool is not None:
                pools[pool][block.block_id] = block
        for pool, unique in pools.items():
            pool.deprioritize_blocks(unique.values())


policy_type = BranchCohort if os.getenv("SOM_BRANCH_COHORT") == "1" else Cohort
if os.environ.get("SOM_COHORT", "0") in ("", "0"):
    policy = Disabled()
else:
    policy = policy_type(
        int(os.environ["SOM_COHORT"]),
        store_all=os.getenv("SOM_SHARED_PRIMARY") == "1",
    )
