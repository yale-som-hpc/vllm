"""Node-wide primary CPU tier for vLLM 9cd47f570 (SOM_SHARED_PRIMARY=1).

Both engines' CPUOffloadingManagers allocate, look up, lease, pin and evict slots of one
region through the index owner (pool_owner.py), so the region is the only host copy and
its capacity is one pool. Everything else in the stock manager is unchanged: request
accounting, retention leases, store admission, event reporting.

Which stock hook maps to which owner call:

  _allocate_chunks       alloc        slot WRITING, invisible to every lookup
  _complete_store        publish      only after the connector's finished-store signal
                                      (the GPU->host copy's event is done)
  policy.get / lookup    lookup       HIT only for a READY slot, whoever wrote it
  commit_hits            lease        pins the committed keys until the plan is consumed
                                      or released, so the peer cannot evict them between
                                      the lookup and prepare_load
  prepare_load           pin+unpin    the load pin replaces the lease, in one batch
  complete_load          unpin        the load pin goes when the last load of a key ends
  policy.evict           evict        whole prefix chunks, LRU, kept RESERVED for this rank
  _remove_chunk          abort/retire

Every lease has an owner-side release: commit_hits (a repeat or empty call replaces the
plan), prepare_load, on_schedule_end (plans not in live_plan_req_ids), on_request_finished,
reset_cache and shutdown here; the scheduler's connection closing there.

A slot is addressed by its number, but every call that takes one also names the key and
its generation, and the owner refuses a slot that no longer holds that write.
"""

import json
from collections import Counter
from time import monotonic

from vllm.v1.kv_offload.cpu.som_pool.pool_owner import (
    MISSING,
    PIN_REFUSED,
    READY,
    STATES,
    PoolClient,
)
from vllm.v1.kv_offload.cpu.som_pool.pool_trace import PoolTrace
from vllm.v1.kv_offload.base import LookupResult, OffloadingEvent
from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus
from vllm.v1.kv_offload.cpu.retention import RetentionLeases
from vllm.v1.metrics.cache_hit_source import CacheHitSource

REPORT_SECONDS = 0.5
UNATTRIBUTED_OWNER = [0, 0, 0]  # tenant, class, conversation tag


def request_owner(req_context) -> list[int]:
    """[tenant, class, conversation tag] or [tenant, class, conversation tag, chain state] the
    gateway sent in kv_transfer_params["som_cache"]; the state is an index into pool_owner.STATES
    and an owner without it (three elements) names no state.

    The gateway maps its salted tenant id to a small integer and never sends the id itself.
    A request without a well-formed tag (a client of the engine that is not the gateway, an
    older gateway) belongs to the shared unattributed tenant 0.
    """
    params = getattr(req_context, "kv_transfer_params", None)
    tag = params.get("som_cache") if isinstance(params, dict) else None
    if (
        isinstance(tag, list)
        and len(tag) in (3, 4)
        and all(type(v) is int and v >= 0 for v in tag)
        and all(v < len(STATES) for v in tag[3:])
    ):
        return list(tag)
    return list(UNATTRIBUTED_OWNER)


def request_skips_store(req_context) -> bool:
    """The gateway sent kv_transfer_params["som_no_offload"] = 1: this request's blocks are not
    stored in the host pool (it still reads what the pool holds). Only the gateway sets it."""
    params = getattr(req_context, "kv_transfer_params", None)
    flag = params.get("som_no_offload") if isinstance(params, dict) else None
    return type(flag) is int and flag == 1


class SharedPoolPolicy(CachePolicy):
    """The stock CachePolicy contract over the index owner.

    chunks is this rank's view: a ChunkStatus per key it wrote, pinned, leased or looked
    up. Chunks nobody here holds are re-read from the owner on get(), because the peer
    can evict them at any time; reads inside one scheduler phase share `cache`, which is
    dropped whenever this rank changes the pool or a step ends. A stale answer is safe:
    the owner re-checks at commit_hits and prepare_load.
    """

    def __init__(self, client: PoolClient, groups: int = 1):
        super().__init__(client.info["slots"])
        self.client = client
        self.groups = groups
        self.chunks: dict[bytes, ChunkStatus] = {}
        self.gens: dict[bytes, int] = {}
        self.pending: set[bytes] = set()  # our WRITING slots
        self.published: set[bytes] = set()  # READY, the manager has not marked them yet
        self.pinned: set[bytes] = set()  # we hold a load pin
        self.leased: Counter[bytes] = Counter()  # commit leases, one per request
        self.unpins: list[int] = []  # load pins released, not yet sent
        self.cache: dict[bytes, tuple[int, int, int, int]] = {}
        self.writers: dict[bytes, int] = {}  # rank that wrote each looked-up block
        self.touching = False
        # Who is storing right now (set around one prepare_store): the owner records it on
        # the slots it allocates and uses it to pick whom to evict.
        self.owner: list[int] = list(UNATTRIBUTED_OWNER)
        self.positions: dict[bytes, int] = {}

    def held(self, key: bytes) -> bool:
        return (
            key in self.pending
            or key in self.published
            or key in self.pinned
            or self.leased[key] > 0
        )

    def peek(self, key: bytes) -> ChunkStatus | None:
        return self.chunks.get(key)

    def call(self, *ops):
        self.cache.clear()
        return self.client.call(*ops)

    def prefetch(self, keys) -> None:
        """Look up every key we do not hold in one batch, without touching the LRU."""
        missing = [
            k for k in dict.fromkeys(keys) if not self.held(k) and k not in self.cache
        ]
        if missing:
            (found,) = self.client.call(["lookup_many", missing])
            self.cache.update(zip(missing, map(tuple, found)))

    def get(self, key: bytes) -> ChunkStatus | None:
        chunk = self.chunks.get(key)
        if chunk is not None and self.held(key):
            return chunk  # Nobody can move a slot we write, pin or lease.
        found = self.cache.get(key)
        if found is None:
            (found,) = self.client.call(["lookup", key, self.touching])
            found = self.cache[key] = tuple(found)
        return self.adopt(key, found)

    def adopt(self, key: bytes, found) -> ChunkStatus | None:
        phase, slot, gen, writer = found
        self.writers[key] = writer
        if phase == MISSING:
            self.chunks.pop(key, None)
            self.gens.pop(key, None)
            return None
        chunk = self.chunks.get(key)
        if chunk is None:
            chunk = self.chunks[key] = ChunkStatus(slot)
        chunk.chunk_id = slot
        self.gens[key] = gen
        if phase != READY:
            chunk.ref_cnt = -1  # The peer is still writing it.
        elif not chunk.is_ready:
            chunk.ref_cnt = 0
            chunk.ready_time = chunk.last_demand_time = monotonic()
        return chunk

    def insert(self, key: bytes, chunk: ChunkStatus, req_context) -> None:
        assert chunk.ref_cnt == -1
        self.chunks[key] = chunk
        self.pending.add(key)

    def publish(self, keys) -> None:
        """Make our finished writes visible. keys are in the order they join the LRU."""
        items = [
            [self.chunks[key].chunk_id, key, self.gens[key]]
            for key in keys
            if key in self.pending
        ]
        if items:
            self.call(["publish", items])
        for _, key, _ in items:
            self.pending.discard(key)
            self.published.add(key)

    def remove(self, key: bytes) -> None:
        chunk = self.chunks.pop(key)
        slot, gen = chunk.chunk_id, self.gens.pop(key, -1)
        if key in self.pending:
            self.pending.discard(key)
            self.call(["abort", slot, key, gen])
            return
        ops = []
        if key in self.pinned:
            self.pinned.discard(key)
            ops.append(["unpin", [slot]])
        self.published.discard(key)
        ops.append(["retire", slot, key, gen])
        self.call(*ops)

    def quarantine(self, key: bytes) -> None:
        chunk = self.chunks.pop(key)
        self.pending.discard(key)
        self.call(["quarantine", chunk.chunk_id, key, self.gens.pop(key, -1)])

    def evict(self, n: int, protected: set[bytes]):
        (taken,) = self.call(["evict", n, list(protected), self.owner])
        if taken is None:
            return None
        evicted = []
        for key, slot in taken:
            chunk = self.chunks.pop(key, None) or ChunkStatus(slot)
            self.gens.pop(key, None)
            chunk.chunk_id, chunk.ref_cnt = slot, 0
            evicted.append((key, chunk))
        return evicted

    def mark_non_evictable(self, key: bytes) -> None:
        if key in self.pinned:
            return  # prepare_load pinned the batch already
        chunk = self.chunks[key]
        slot, gen = self.call(["pin", key, chunk.chunk_id, self.gens.get(key, -1)])[0]
        if slot < 0:
            raise RuntimeError(
                "shared pool: a looked-up block was evicted before its pin"
            )
        chunk.chunk_id, self.gens[key] = slot, gen
        self.pinned.add(key)

    def mark_evictable(self, key: bytes) -> None:
        if key in self.published:
            self.published.discard(key)
        elif key in self.pinned:
            self.pinned.discard(key)
            self.unpins.append(self.chunks[key].chunk_id)

    def flush_unpins(self) -> None:
        if self.unpins:
            slots, self.unpins = self.unpins, []
            self.call(["unpin", slots])

    def on_request_finished(
        self, key_groups, insertion_only_keys, reused_keys, req_context
    ):
        keys = [key for group in key_groups for key in group]
        positions = [req_context.get_offload_key_position(key) for key in keys]
        if None not in positions:
            keys = [key for _, key in sorted(zip(positions, keys), key=lambda p: p[0])]
        # Later positions first, so a request's head is the last to be evicted.
        self.call(["touch", keys[::-1], request_owner(req_context)])
        if len(self.chunks) > 2 * self.cache_capacity + 1024:
            self.chunks = {k: c for k, c in self.chunks.items() if self.held(k)}
            self.gens = {k: g for k, g in self.gens.items() if k in self.chunks}

    def clear(self) -> None:
        self.call(["reset", True])
        for state in (self.chunks, self.gens, self.pending, self.published):
            state.clear()
        self.pinned.clear()
        self.leased.clear()
        self.unpins.clear()


class ShortAlloc(RuntimeError):
    """The owner could not give every slot asked for (a peer took the free ones)."""


class SharedPoolManager(CPUOffloadingManager):
    def __init__(
        self, client: PoolClient, groups: int = 1, parent=None, trace=None, **kwargs
    ):
        super().__init__(**kwargs)
        # SOM_POOL_TRACE=1: per-request hit-path records (see pool_trace.py). None is off.
        self._trace: PoolTrace | None = (
            trace
            if trace is not None
            else PoolTrace.from_env(client.rank, client.info.get("width", 0))
        )
        self._parent = parent  # the connector scheduler, read only for trace snapshots
        if kwargs["num_chunks"] != client.info["slots"]:
            raise ValueError(
                "shared pool: manager and owner disagree on the slot count"
            )
        self._client = client
        self._reserved: list[
            int
        ] = []  # slots our last eviction took, for our next store
        self._policy = SharedPoolPolicy(client, groups)
        self._retention = RetentionLeases(self._policy)
        # req_id -> {key: slot}: the commit pins this request holds on READY keys.
        self._leases: dict[str, dict[bytes, int]] = {}
        self.stats: Counter[str] = Counter()  # lookups and commits, reported per rank
        # req_id -> [prompt tokens, group of the latest MISS or -1, committed a hit]
        self._walks: dict[str, list] = {}
        self._last_report = 0.0
        self.report()

    # The base class keeps these as private counters; here the owner holds them, and
    # every reply carries them.

    @property
    def _num_evictable_cache_chunks(self) -> int:
        return self._client.evictable_slots

    @_num_evictable_cache_chunks.setter
    def _num_evictable_cache_chunks(self, value: int) -> None:
        return

    @property
    def _num_allocated_chunks(self) -> int:
        return self._num_chunks - self._client.free_slots - len(self._reserved)

    @_num_allocated_chunks.setter
    def _num_allocated_chunks(self, value: int) -> None:
        return

    def _get_num_free_chunks(self) -> int:
        return self._client.free_slots + len(self._reserved)

    def _allocate_chunks(self, keys):
        take = self._reserved[
            len(self._reserved) - min(len(keys), len(self._reserved)) :
        ]
        leftover = self._reserved[: len(self._reserved) - len(take)]
        self._reserved.clear()
        policy = self._policy
        positions = [policy.positions.get(key, -1) for key in keys]
        ops = [["alloc", list(keys), take, [], policy.owner, positions]]
        if leftover:
            ops.append(["release", leftover])
        slots, gens, evicted = policy.call(*ops)[0]
        for key in evicted:  # whole chunks the owner had to evict to find room
            policy.chunks.pop(key, None)
            policy.gens.pop(key, None)
            self._retention.on_chunk_evicted(key)
        self._add_removed_event(evicted)
        if len(slots) != len(keys):
            self._policy.call(
                *[["abort", s, k, g] for s, k, g in zip(slots, keys, gens)]
            )
            raise ShortAlloc(
                "shared pool exhausted: every free slot is pinned or being written"
            )
        policy.gens.update(zip(keys, gens))
        return [ChunkStatus(slot) for slot in slots]

    def _free_chunk(self, key, chunk) -> None:
        # Only eviction frees through here: the slot is ours until we store into it.
        self._retention.on_chunk_evicted(key)
        self._reserved.append(chunk.chunk_id)

    def _remove_chunk(self, key, chunk) -> None:
        if chunk.is_ready:
            self._chunk_stats.observe_histogram(
                CPUOffloadingMetrics.CPU_CHUNK_LIFETIME,
                monotonic() - chunk.ready_time,
                labelvalues=("invalidation",),
            )
        self._policy.remove(key)
        self._retention.on_chunk_evicted(key)

    def _release_reserved(self) -> None:
        if self._reserved:
            slots, self._reserved = self._reserved, []
            self._policy.call(["release", slots])

    def _prepare_store(self, keys, req_context, **kwargs):
        self._release_reserved()
        if request_skips_store(req_context):
            return None
        keys = list(keys)
        policy = self._policy
        policy.prefetch(keys)
        policy.owner = request_owner(req_context)
        position = getattr(req_context, "get_offload_key_position", None)
        policy.positions = {} if position is None else {k: position(k) for k in keys}
        policy.positions = {k: p for k, p in policy.positions.items() if p is not None}
        try:
            return super()._prepare_store(keys, req_context, **kwargs)
        except ShortAlloc:
            # A peer took the room this rank counted on: skip the store, as for a failed eviction.
            return None
        finally:
            policy.cache.clear()
            policy.owner = list(UNATTRIBUTED_OWNER)
            policy.positions = {}

    def _complete_store(self, keys, req_context, success=True):
        if success:
            keys = list(keys)
            positions = [req_context.get_offload_key_position(key) for key in keys]
            if None not in positions:
                keys = [k for _, k in sorted(zip(positions, keys), key=lambda p: -p[0])]
            self._policy.publish(keys)
        return super()._complete_store(keys, req_context, success)

    def lookup(self, key, req_context, *, record_sync=True, count=True):
        self._policy.touching = True
        try:
            result = super().lookup(key, req_context, record_sync=record_sync)
        finally:
            self._policy.touching = False
        if count:
            self._count_lookup(key, result, req_context)
            if self._trace is not None:
                peer = self._policy.writers.get(key)
                self._trace.lookup(
                    req_context.req_id,
                    result.name,
                    None if peer is None else peer != self._client.rank,
                )
        return result

    def _trace_commit(self, req_id, outcome, keys, hit, pending) -> None:
        if self._trace is not None:
            local = self._local_hit_tokens(req_id) if outcome == "ok" else None
            self._trace.commit(req_id, outcome, keys, hit, pending, local)

    def _local_hit_tokens(self, req_id: str) -> int | None:
        """GPU prefix-cache tokens the connector recorded for this request (trace only)."""
        status = getattr(self._parent, "_req_status", {}).get(req_id)
        return getattr(status, "num_locally_computed_tokens", None)

    def _live_request_states(self) -> dict[str, tuple[int, int]]:
        states = {}
        for req_id, status in getattr(self._parent, "_req_status", {}).items():
            req = getattr(status, "req", None)
            if (
                req is not None
                and self._trace is not None
                and req_id in self._trace.live
            ):
                states[req_id] = (req.num_computed_tokens, req.num_output_tokens)
        return states

    def _count_lookup(self, key, result, req_context=None) -> None:
        """Per-rank telemetry: what the scheduler's walk found, by KV group."""
        stats, group = self.stats, int.from_bytes(key[-4:], "big")
        stats["lookups"] += 1
        stats[f"{result.name.lower()}_g{group}"] += 1
        if req_context is not None:
            walk = self._walks.setdefault(
                req_context.req_id, [req_context.num_prompt_tokens or 0, -1, False]
            )
            if result is LookupResult.MISS:
                walk[1] = group  # the group that ended the walk
        if result is LookupResult.HIT:
            writer = self._policy.writers.get(key)
            stats["hit_own" if writer == self._client.rank else "hit_peer"] += 1

    # --- commit leases ---

    def _release_leases(self, req_ids) -> None:
        """Unpin whatever these requests' plans hold, in one batch."""
        slots = []
        for req_id in req_ids:
            for key, slot in self._leases.pop(req_id, {}).items():
                slots.append(slot)
                self._policy.leased[key] -= 1
                if self._policy.leased[key] <= 0:
                    del self._policy.leased[key]
        if slots:
            self._policy.call(["unlease", slots])

    def commit_hits(self, keys, req_context):
        keys = list(dict.fromkeys(keys))
        req_id = req_context.req_id
        stats = self.stats
        stats["commits"] += 1
        stats["commit_keys"] += len(keys)
        present = 0
        for key in keys:
            if self.lookup(key, req_context, count=False) is LookupResult.MISS:
                group = int.from_bytes(key[-4:], "big")
                stats[f"commit_refused_missing_g{group}"] += 1
                break
            present += 1
        if not keys:
            stats["commit_released"] += 1  # an empty call only drops the old plan
            self._release_leases([req_id])
            self._trace_commit(req_id, "empty", 0, 0, 0)
            return None
        if present < len(keys):
            # present/commit_keys over refused calls is the partial-hit rate.
            stats["commit_refused"] += 1
            stats["commit_refused_present_keys"] += present
            self._release_leases([req_id])
            self._trace_commit(req_id, "refused_partial", len(keys), 0, 0)
            return None
        # A repeat call replaces the plan: drop the old leases and take the new ones
        # in one batch, so a key common to both is never unpinned in between.
        old = self._leases.pop(req_id, {})
        for key in old:
            self._policy.leased[key] -= 1
        ops = [["unlease", list(old.values())]] if old else []
        ops.append(["lease_many", keys, request_owner(req_context)])
        found = self._policy.call(*ops)[-1]
        taken = {
            key: slot for key, (phase, slot, *_) in zip(keys, found) if phase == READY
        }
        if any(phase == MISSING for phase, *_ in found):
            # Refused by the lease cap (the owner leased nothing) or evicted by the peer
            # since the lookup (what was leased is released again).
            capped = any(writer == PIN_REFUSED for *_, writer in found)
            stats["commit_refused_pin_cap" if capped else "commit_refused_evicted"] += 1
            if taken:
                self._policy.call(["unlease", list(taken.values())])
            self._trace_commit(
                req_id,
                "refused_pin_cap" if capped else "refused_evicted",
                len(keys),
                0,
                0,
            )
            return None
        stats["commit_ok"] += 1
        stats["commit_pending_keys"] += len(keys) - len(taken)
        # Hit length against prompt length: a hit far below the prompt is a gap.
        hit = max(
            filter(None, map(req_context.get_offload_key_position, keys)), default=0
        )
        stats["commit_hit_tokens"] += hit
        self._trace_commit(req_id, "ok", len(keys), hit, len(keys) - len(taken))
        stats["commit_prompt_tokens"] += req_context.num_prompt_tokens or 0
        if req_id in self._walks:
            self._walks[req_id][2] = True
        for key, entry in zip(keys, found):
            if key in taken:
                self._policy.leased[key] += 1
                self._policy.adopt(key, entry)
        # Only READY keys are pinned. A key still being written is pinned by the
        # repeat call the connector makes once it reads.
        self._leases[req_id] = taken
        return dict.fromkeys(keys, CacheHitSource.HOST)

    def prepare_load(self, keys, req_context):
        keys = list(dict.fromkeys(keys))
        policy = self._policy
        lease = self._leases.get(req_context.req_id, {})
        ops = []
        need = []
        for key in keys:
            chunk = policy.get(key)
            if chunk is not None and chunk.ref_cnt == 0 and key not in policy.pinned:
                need.append(key)
                ops.append(["pin", key, chunk.chunk_id, policy.gens.get(key, -1)])
        used = [key for key in keys if key in lease]
        if used:
            # After the pins: a slot is never unpinned before its load pin is held.
            ops.append(["unlease", [lease[key] for key in used]])
        if ops:
            results = policy.call(*ops)
            for key, (slot, gen) in zip(need, results):
                if slot < 0:
                    raise RuntimeError(
                        "shared pool: a looked-up block was evicted before its pin"
                    )
                policy.chunks[key].chunk_id, policy.gens[key] = slot, gen
                policy.pinned.add(key)
        for key in used:
            del lease[key]
            policy.leased[key] -= 1
            if policy.leased[key] <= 0:
                del policy.leased[key]
        if not lease:
            self._leases.pop(req_context.req_id, None)
        spec = super().prepare_load(keys, req_context)
        if self._trace is not None:
            self._trace.load_prepared(req_context.req_id, len(keys))
        return spec

    def complete_load(self, keys, req_context) -> None:
        super().complete_load(keys, req_context)
        self._policy.flush_unpins()
        if self._trace is not None:
            self._trace.load_complete(req_context.req_id, len(keys))

    def on_new_request(self, req_context):
        if self._trace is not None:
            self._trace.arrive(req_context.req_id, req_context.num_prompt_tokens or 0)
        return super().on_new_request(req_context)

    def on_request_finished(self, req_context) -> None:
        if self._trace is not None:
            self._trace.finish(
                req_context.req_id, getattr(req_context, "num_computed_tokens", None)
            )
        self._release_leases([req_context.req_id])
        walk = self._walks.pop(req_context.req_id, None)
        if walk is not None and not walk[2]:
            # Looked up but never committed a hit: a complete miss, and the group
            # whose MISS ended the walk (-1: only deferred or too short to load).
            self.stats["req_nohit"] += 1
            self.stats[f"req_nohit_gate_g{walk[1]}"] += 1
            self.stats["req_nohit_prompt_tokens"] += walk[0]
        elif walk is not None:
            self.stats["req_hit"] += 1
        super().on_request_finished(req_context)

    def on_schedule_end(self, context):
        live = set(context.live_plan_req_ids)
        self._release_leases([r for r in self._leases if r not in live])
        self._policy.cache.clear()
        if self._trace is not None:
            self._trace.schedule_end()
        return super().on_schedule_end(context)

    def is_evictable(self, key) -> bool | None:
        chunk = self._policy.peek(key)
        return None if chunk is None else chunk.ref_cnt == 0

    def quarantine_store(self, keys) -> None:
        held = []
        for key in keys:
            chunk = self._policy.get(key)
            if chunk is None or chunk.is_ready:
                continue
            self._policy.quarantine(key)
            self._retention.on_chunk_evicted(key)
            self._num_write_pending_chunks -= 1
            self._quarantined_chunk_ids.add(chunk.chunk_id)
            held.append(key)
        if held and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=held, medium=self.medium, removed=True, metadata_only=True
                )
            )

    def reset_cache(self) -> None:
        self._reserved.clear()  # the owner's reset releases them
        self._leases.clear()
        self._walks.clear()
        super().reset_cache()

    def on_step_end(self, context):
        result = super().on_step_end(context)
        if self._trace is not None:
            self._trace.observe(self._live_request_states())
        self._policy.flush_unpins()
        self._policy.cache.clear()
        if monotonic() - self._last_report > REPORT_SECONDS:
            self.report()
        return result

    def report(self) -> None:
        self._last_report = monotonic()
        (snapshot,) = self._client.call(["counts"])
        print(
            "SOM_SPILL "
            + json.dumps(
                dict(
                    snapshot,
                    pool=1,
                    rank=self._client.rank,
                    leases=sum(len(v) for v in self._leases.values()),
                    rpc_calls=self._client.calls,
                    rpc_slow_calls=self._client.slow_calls,
                    rpc_slow_recent=self._client.slow_recent,
                    rpc_latency=self._client.take_latency(),
                    **{f"lk_{k}": v for k, v in self.stats.items()},
                ),
                sort_keys=True,
            ),
            flush=True,
        )

    def shutdown(self) -> None:
        """Release what this rank holds; its READY blocks stay for the peer.

        Unpublished writes are left to the owner, which quarantines them until this
        rank's worker is gone: the copy into them may still be running.
        """
        self._leases.clear()
        self._reserved.clear()
        self._client.call(["release_pins"])
        self.report()
        self._client.close()
