"""Index owner of the node-wide primary KV tier (SOM_SHARED_PRIMARY=1).

One process, started by the deployment's job script before the engines, owns the block index of the
shared region: key -> slot, a global LRU, per-rank pins, the free list. Both engines'
schedulers talk to it over a Unix socket, one batched request per scheduler step phase.
Nothing else mutates the index, so a dying engine cannot leave it half-updated, and
the owner can see who holds what:

  * every pin (a commit lease or a load pin) is counted per rank; when a rank's
    connection closes its pins are dropped;
  * a WRITING slot of a dead rank may still receive a DMA from that rank's worker, so it
    is quarantined until every worker pid registered for the rank is gone;
  * slots carry a generation that changes on every allocation, and every call that names
    a slot names its key and generation.

Workers never talk to the index: they map the region and copy. The owner also serves a
read-only residency snapshot and a change stream (see "Change stream" below), and lets the
gateway attach as a lease holder (role "holder", pseudo-rank HOLDER): it may only
`lease_many` and `unlease`, so it can keep the blocks of a queued or tool-calling conversation
from being evicted under the same lease cap as the engines' commit leases, and its leases die
with its connection.

Ownership and fairness (CACHE_AWARE.md, phase 1): every slot records the tenant (a small
integer the gateway derives from its salted tenant id; 0 is the shared "unattributed"
tenant), the class (interactive, bulk, batch), and the conversation tag and end-token
position of the block. Eviction picks its victim with `pick_tenant` and `order_chunks`
(pure functions below): batch over its cap first, then the tenant furthest above its
share, then the oldest chunk. Slot states and the pin rules are unchanged.

Frames are a 4-byte big-endian length and a msgpack body. A request is a list of ops
[name, *args]; the reply is [results, free_slots, evictable_slots]. A result is the
op's value, or {"err": text}. The owner is not restartable: its index is its only copy,
so a second `serve` on the same directory refuses and a client never reconnects.
"""

import ctypes
import json
import mmap
import os
import platform
import selectors
import signal
import socket
import stat
import struct
import sys
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import msgspec

FREE, WRITING, READY, DEAD, RESERVED, QUARANTINED = range(6)
MISSING = -1
KEY_MAX = 64
FRAME = struct.Struct(">I")
MAX_FRAME = 1 << 28
TICK_S = 0.5
OBSERVER = -1
HOLDER = (
    2  # the gateway, holding leases for queued requests: its pins are not an engine's
)

# Fair sharing. Capacity C is the slot count; the floor of an active tenant is C / max(N_active, 4).
UNATTRIBUTED = 0
INTERACTIVE, BULK, BATCH = range(3)
CLASS_NAMES = ("interactive", "bulk", "batch")
ACTIVE_WINDOW_S = float(os.environ.get("SOM_POOL_ACTIVE_WINDOW_S", "300"))
MIN_SHARE_TENANTS = 4
BATCH_CAP = float(
    os.environ.get("SOM_POOL_BATCH_CAP", "0.20")
)  # of the host tier, held by the batch class
PIN_CAP = 0.40  # of the host tier, held by commit leases; SOM_POOL_PIN_CAP overrides
PIN_CAP_MIN_SLOTS = 64
HOLDER_SHARE = (
    0.5  # of a tenant's share of the lease cap that the gateway's holds may use
)
HOLDER_OPS = ("lease_many", "unlease", "set_no_floor")
NO_WRITE = -2  # below every end token, -1 (unknown) included
PIN_REFUSED = (
    -2
)  # in a lease reply's writer field: refused by the lease cap, not evicted
CHAIN_WINDOW = (
    8  # prefix chains considered at once when choosing a victim inside a tenant
)
CHAIN_SCAN = 512  # chains (or lone chunks) looked at while finding those
EVICT_AGE_ALPHA = 0.1  # weight of the newest eviction in host_evict_age_s
LINK_BUFFER_BYTES = 64 << 20  # an observer's unsent replies; past this it is dropped
# Change stream: deltas are JSON lines; a subscriber that falls this far behind is dropped.
STREAM_BUFFER_BYTES = 4 << 20
STATS_EVERY_S = 1.0
TENANT_MAX = 1 << 31

_encode = msgspec.msgpack.Encoder().encode
_decode = msgspec.msgpack.Decoder().decode


class OwnerLost(RuntimeError):
    """The owner is gone. Its index died with it, so the engine must stop."""


def pid_alive(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        # A zombie still holds nothing: its mappings are gone.
        return stat.read_text().rpartition(") ")[2][:1] != "Z"
    except OSError:
        return True


# --- fair eviction: pure functions, no index access ---


@dataclass(frozen=True, slots=True)
class Chunk:
    """One whole evictable prefix chunk (all its READY pieces), as the policy sees it."""

    id: int  # opaque to the policy: the owner uses the chunk's first slot
    tenant: int
    cls: int
    chain: int  # conversation tag; 0 = unknown, so the chunk is a chain of its own
    pos: int  # end token position; -1 = unknown
    slots: int  # slots freed by evicting it
    on_disk: bool = False  # a copy is already on the disk tier (not built yet)
    pieces: tuple[int, ...] = ()  # every slot it frees; empty means just `id`

    @property
    def members(self) -> tuple[int, ...]:
        return self.pieces or (self.id,)


@dataclass(frozen=True, slots=True)
class Pick:
    reason: str  # "batch_cap", "over_share" or "lru"
    tenant: int
    batch_only: bool  # take only the tenant's batch-class chunks


def share_floor(capacity: int, n_active: int) -> int:
    """F = C / max(N_active, 4): what an active tenant keeps whatever others do."""
    return max(1, capacity // max(n_active, MIN_SHARE_TENANTS))


def pick_tenant(
    used: Mapping[int, int],
    batch_used: Mapping[int, int],
    oldest: Mapping[int, int],
    capacity: int,
    active: Collection[int],
    requester: int,
    exhausted: Collection[tuple[int, bool]] = (),
    no_floor: Collection[int] = (),
) -> Pick | None:
    """Whose chunk to evict next.

    used / batch_used: slots held per tenant (all classes / batch class only).
    oldest: age stamp of each tenant's oldest chunk (smaller = older).
    active: tenants with activity in the last ACTIVE_WINDOW_S, the requester included.
    exhausted: (tenant, batch_only) pairs with no evictable chunk left.
    no_floor: tenants the gateway says rarely come back; like an inactive tenant they have no
    floor, so they are over their share whenever they hold anything.

    1. Batch above its cap (20% of the tier): the tenant holding the most batch.
    2. The tenant with the largest used / F above 1. A tenant that is not active has no
       floor, so it counts as infinitely far above it.
    3. Nobody is above a floor: the requester's own oldest chunk. Nothing else: it must
       not take from a tenant at or under its floor, so with no chunk of its own to give
       the answer is None and the caller stores less.
    """
    floor = share_floor(capacity, len(active))

    def open_for(tenant: int, batch_only: bool) -> bool:
        return (tenant, batch_only) not in exhausted

    if sum(batch_used.values()) > BATCH_CAP * capacity:
        held = [t for t, n in batch_used.items() if n > 0 and open_for(t, True)]
        if held:
            return Pick(
                "batch_cap",
                max(held, key=lambda t: (batch_used[t], -oldest.get(t, 0))),
                True,
            )
    held = [t for t, n in used.items() if n > 0 and open_for(t, False)]
    if not held:
        return None

    def over(tenant: int) -> float:
        if tenant in no_floor or tenant not in active:
            return float("inf")
        return used[tenant] / floor

    above = [t for t in held if over(t) > 1]
    if above:
        return Pick(
            "over_share", max(above, key=lambda t: (over(t), -oldest.get(t, 0))), False
        )
    if requester in held:
        return Pick("lru", requester, False)
    return None


def order_chunks(chunks: Iterable[Chunk]) -> list[Chunk]:
    """The order to evict one tenant's chunks, given oldest first.

    Chunks already backed on disk go first. Then the oldest prefix chain, tail first, so a
    chain never keeps blocks behind a hole. A chunk of unknown chain is a chain of its own,
    which leaves plain oldest-first order for it.
    """
    chunks = list(chunks)
    rank: dict[int, int] = {}
    keyed = []
    for i, chunk in enumerate(chunks):
        chain = rank.setdefault(chunk.chain or -1 - i, len(rank))
        keyed.append((not chunk.on_disk, chain, -chunk.pos, chunk))
    keyed.sort(key=lambda k: k[:3])
    return [k[3] for k in keyed]


def select_victims(
    need: int,
    used: Mapping[int, int],
    batch_used: Mapping[int, int],
    oldest: Mapping[int, int],
    capacity: int,
    active: Collection[int],
    requester: int,
    chunks_of: Callable[[int, bool, set[int]], Iterable[Chunk]],
    partial: bool = False,
    no_floor: Collection[int] = (),
) -> list[tuple[str, Chunk]] | None:
    """Chunks to evict, with the rule that chose each, until at least `need` slots are freed.

    chunks_of(tenant, batch_only, taken) yields that tenant's evictable chunks, oldest
    first, leaving out what must stay (pinned, protected) and the slots already taken; it may
    return only a window of them and is asked again when that is used up. None if need
    cannot be met and not partial.
    Pure: it keeps its own copy of the counts as it goes.
    """
    used, batch_used = dict(used), dict(batch_used)
    plans: dict[tuple[int, bool], deque[Chunk]] = {}
    exhausted: set[tuple[int, bool]] = set()
    taken: set[int] = set()
    chosen: list[tuple[str, Chunk]] = []
    freed = 0
    while freed < need:
        pick = pick_tenant(
            used, batch_used, oldest, capacity, active, requester, exhausted, no_floor
        )
        if pick is None:
            break
        plan_key = pick.tenant, pick.batch_only
        plan = plans.setdefault(plan_key, deque())
        while plan and not taken.isdisjoint(plan[0].members):
            plan.popleft()
        if not plan:
            plan.extend(order_chunks(chunks_of(pick.tenant, pick.batch_only, taken)))
        if not plan:
            exhausted.add(plan_key)
            continue
        chunk = plan.popleft()
        taken.update(chunk.members)
        chosen.append((pick.reason, chunk))
        freed += chunk.slots
        used[chunk.tenant] -= chunk.slots
        if chunk.cls == BATCH:
            batch_used[chunk.tenant] = batch_used.get(chunk.tenant, 0) - chunk.slots
    return chosen if freed >= need or partial else None


class PoolIndex:
    """The block index. Single-threaded; the server calls it, nothing else does."""

    def __init__(
        self,
        region_bytes: int,
        width: int,
        layout: bytes,
        groups: int,
        clock: Callable[[], float] = time.monotonic,
        pin_cap: float = PIN_CAP,
        group_ids: Collection[int] | None = None,
        tail_groups: Collection[int] = (),
        chunk_tokens: int = 0,
    ):
        self.slots = region_bytes // width
        if self.slots < 1 or width <= 0:
            raise ValueError("shared pool region smaller than one chunk")
        self.width, self.layout, self.groups = width, layout, groups
        # The KV groups the engines really offload (ids keep the model's numbering, so there
        # can be gaps), and those of them stored only for the tail of a request (sliding
        # window). chunk_tokens is the tokens one chunk covers; 0 when the engines disagree.
        self.group_ids = tuple(
            sorted(group_ids if group_ids is not None else range(groups))
        )
        self.tail_groups = tuple(sorted(set(tail_groups) & set(self.group_ids)))
        self.chunk_tokens = chunk_tokens
        n = self.slots
        self.phase = [FREE] * n
        self.key: list[bytes | None] = [None] * n
        self.writer = [-1] * n
        self.gen = [0] * n
        self.pins = [0] * n
        self.rank_pins: dict[int, Counter[int]] = {
            0: Counter(),
            1: Counter(),
            HOLDER: Counter(),
        }
        self.by_key: dict[bytes, list[int]] = {}
        self.free = list(range(n - 1, -1, -1))
        self.lru: OrderedDict[int, None] = OrderedDict()  # oldest first
        self.nevict = 0
        self.nwriting = 0
        self.version = 0  # bumps on every change to the set of READY keys
        # WRITING slots of ranks whose engine died, by rank, held until the worker exits.
        self.held: dict[int, list[int]] = {0: [], 1: []}
        self.counts: Counter[str] = Counter()
        self.clock = clock
        self.pin_cap = max(0.0, pin_cap)
        # Ownership, set when a slot is allocated: tenant, class, conversation tag, end token.
        self.tenant = [UNATTRIBUTED] * n
        self.cls = [INTERACTIVE] * n
        self.conv = [0] * n
        self.pos = [-1] * n
        self.stamp = [0] * n  # recency counter value at the last publish or touch
        self.used_at = [0.0] * n  # clock time of the same
        self.evict_age_s: float | None = (
            None  # EWMA of idle time of evicted READY slots
        )
        # WRITING slots of one conversation, so eviction leaves the blocks beneath them.
        self.writing_chain: dict[tuple[int, int], set[int]] = {}
        self.recency = 0
        # Slots held (WRITING or READY) per tenant and per class; batch slots per tenant.
        self.used: Counter[int] = Counter()
        self.batch_used: Counter[int] = Counter()
        self.class_used: Counter[int] = Counter()
        self.tenant_lru: dict[
            int, OrderedDict[int, None]
        ] = {}  # READY slots, oldest first
        self.chains: dict[
            tuple[int, int], set[int]
        ] = {}  # READY slots of one conversation
        self.last_seen: dict[int, float] = {}
        self.no_floor: set[int] = (
            set()
        )  # tenants the gateway says rarely return (op_set_no_floor)
        self.npinned = 0  # slots with at least one pin
        self.tenant_pinned: Counter[int] = Counter()
        # Commit leases (the speculative pins the cap governs), by requesting tenant. One
        # entry per lease: (rank, slot) -> the tenants that hold one.
        self.lease_log: dict[tuple[int, int], list[int]] = {}
        # Leases are counted per distinct (tenant, slot): a slot a tenant holds through two
        # leases (its engine's and the gateway's, say) costs its share once.
        self.slot_lessees: dict[int, Counter[int]] = {}
        self.tenant_leased: Counter[int] = Counter()
        self.holder_leased: Counter[int] = (
            Counter()
        )  # distinct slots held by the gateway
        self.nleased = 0
        # Change stream: the server drains `deltas` after every request. None = nobody listens.
        self.seq = 0
        self.deltas: list[tuple] | None = None
        self.quiet = (
            False  # a reset retires many slots and announces them as one `cleared`
        )
        self.survivors: list[bytes] = []  # keys a reset retired that a peer copy keeps

    # --- primitives ---

    def _emit(self, kind: str, slot: int, key: bytes | None = None) -> None:
        self.seq += 1
        if self.deltas is not None:
            self.deltas.append(
                (
                    self.seq,
                    kind,
                    key,
                    self.tenant[slot],
                    self.cls[slot],
                    self.conv[slot],
                    self.pos[slot],
                    self.writer[slot],
                )
            )

    def _ready_copy(self, key: bytes, besides: int) -> bool:
        return any(
            s != besides and self.phase[s] == READY for s in self.by_key.get(key, ())
        )

    def _check(self, slot: int, key: bytes | None, gen: int) -> None:
        if not (
            0 <= slot < self.slots
            and (key is None or self.key[slot] == key)
            and (gen < 0 or self.gen[slot] == gen)
        ):
            raise RuntimeError("shared pool: slot no longer holds that block")

    def _hash_in(self, slot: int, key: bytes) -> None:
        self.key[slot] = key
        self.by_key.setdefault(key, []).append(slot)
        tenant, cls = self.tenant[slot], self.cls[slot]
        self.used[tenant] += 1
        self.class_used[cls] += 1
        if cls == BATCH:
            self.batch_used[tenant] += 1

    def _hash_out(self, slot: int) -> None:
        key = self.key[slot]
        copies = self.by_key[key]
        copies.remove(slot)
        if not copies:
            del self.by_key[key]
        self.key[slot] = None
        tenant, cls = self.tenant[slot], self.cls[slot]
        for counter, name in (
            (self.used, tenant),
            (self.class_used, cls),
            *(((self.batch_used, tenant),) if cls == BATCH else ()),
        ):
            counter[name] -= 1
            if not counter[name]:
                del counter[name]

    def _free(self, slot: int) -> None:
        self.phase[slot], self.writer[slot], self.pins[slot] = FREE, -1, 0
        self.free.append(slot)

    def _best(self, key: bytes) -> int:
        writing = -1
        for slot in self.by_key.get(key, ()):
            if self.phase[slot] == READY:
                return slot
            if writing < 0 and self.phase[slot] == WRITING:
                writing = slot
        return writing

    def _write_over(self, slot: int) -> None:
        """A WRITING slot stops being one (published, aborted, quarantined or dropped)."""
        self.nwriting -= 1
        group = self.tenant[slot], self.conv[slot]
        writing = self.writing_chain.get(group)
        if writing is not None:
            writing.discard(slot)
            if not writing:
                del self.writing_chain[group]

    def _make_ready(self, slot: int) -> None:
        self.phase[slot] = READY
        self._write_over(slot)
        self.lru[slot] = None
        self.recency += 1
        self.stamp[slot] = self.recency
        self.used_at[slot] = self.clock()
        self.tenant_lru.setdefault(self.tenant[slot], OrderedDict())[slot] = None
        if self.conv[slot]:
            self.chains.setdefault((self.tenant[slot], self.conv[slot]), set()).add(
                slot
            )
        if not self.pins[slot]:
            self.nevict += 1
        self.version += 1
        if not self._ready_copy(self.key[slot], slot):
            self._emit("stored", slot, self.key[slot])

    def _retire(self, slot: int) -> None:
        """Take a READY slot out of the index. A pinned slot waits for its readers."""
        key = self.key[slot]
        del self.lru[slot]
        tenant = self.tenant[slot]
        del self.tenant_lru[tenant][slot]
        if not self.tenant_lru[tenant]:
            del self.tenant_lru[tenant]
        if self.conv[slot]:
            chain = self.chains[(tenant, self.conv[slot])]
            chain.discard(slot)
            if not chain:
                del self.chains[(tenant, self.conv[slot])]
        self._hash_out(slot)
        self.version += 1
        if not self.quiet and not self._ready_copy(key, slot):
            self._emit("removed", slot, key)
        if self.pins[slot]:
            self.phase[slot] = DEAD
        else:
            self.nevict -= 1
            self._free(slot)

    def _pin(self, rank: int, slot: int) -> None:
        if not self.pins[slot]:
            self.npinned += 1
            self.tenant_pinned[self.tenant[slot]] += 1
            if self.phase[slot] == READY:
                self.nevict -= 1
        self.pins[slot] += 1
        self.rank_pins[rank][slot] += 1

    def _unpin(self, rank: int, slot: int) -> None:
        mine = self.rank_pins[rank]
        if mine[slot] <= 0:
            raise RuntimeError("shared pool: unpin of a slot this rank has not pinned")
        mine[slot] -= 1
        if not mine[slot]:
            del mine[slot]
        self.pins[slot] -= 1
        if self.pins[slot]:
            return
        self.npinned -= 1
        self.tenant_pinned[self.tenant[slot]] -= 1
        if not self.tenant_pinned[self.tenant[slot]]:
            del self.tenant_pinned[self.tenant[slot]]
        if self.phase[slot] == DEAD:
            self._free(slot)
        elif self.phase[slot] == READY:
            self.nevict += 1

    def _touch(self, slot: int) -> None:
        self.lru.move_to_end(slot)
        self.tenant_lru[self.tenant[slot]].move_to_end(slot)
        self.recency += 1
        self.stamp[slot] = self.recency
        self.used_at[slot] = self.clock()

    def _retag(self, slot: int, conv: int) -> None:
        """Make a READY slot a block of another conversation of the same tenant (a prefix
        that several conversations share belongs to whichever used it last)."""
        tenant, old = self.tenant[slot], self.conv[slot]
        if old:
            chain = self.chains[(tenant, old)]
            chain.discard(slot)
            if not chain:
                del self.chains[(tenant, old)]
        self.conv[slot] = conv
        self.chains.setdefault((tenant, conv), set()).add(slot)
        self._emit("retag", slot, self.key[slot])

    def _own_write(self, rank: int, slot: int, key: bytes, gen: int) -> None:
        self._check(slot, key, gen)
        if self.phase[slot] != WRITING or self.writer[slot] != rank:
            raise RuntimeError("shared pool: slot is not a write this rank owns")

    def _pieces(self, slot: int) -> list[int] | None:
        """Every READY slot holding any group of the given slot's block, the slot first;
        None if it is not READY. That includes the copies both ranks stored of one block,
        so a block's pieces are the same whichever of them the walk met first and no slot
        belongs to two chunks."""
        if self.phase[slot] != READY:
            return None
        stem = self.key[slot][:-4]
        pieces = [slot]
        for group in self.group_ids:
            for copy in self.by_key.get(stem + group.to_bytes(4, "big"), ()):
                if copy != slot and self.phase[copy] == READY:
                    pieces.append(copy)
        return pieces

    def _evictable_pieces(self, slot: int, protected: set[bytes]) -> list[int] | None:
        """The READY pieces of slot's chunk, or None if any is pinned, protected or not READY."""
        pieces = self._pieces(slot)
        if pieces is None or any(
            self.pins[s] or self.key[s] in protected for s in pieces
        ):
            return None
        return pieces

    def _chunk(self, pieces: list[int]) -> Chunk:
        first = min(pieces)
        return Chunk(
            id=first,
            tenant=self.tenant[first],
            cls=self.cls[first],
            chain=self.conv[first],
            pos=self.pos[first],
            slots=len(pieces),
            pieces=tuple(pieces),
        )

    def _write_ceiling(
        self, tenant: int, conv: int, writing: tuple[int, int] = (0, 0)
    ) -> int:
        """Highest end token being written for this conversation (NO_WRITE: none; unknown counts
        as above everything). READY blocks at or below it are underneath that write. The
        requester's own conversation (writing) counts as being written: it is about to extend
        the chain, and taking its tail would leave the new block behind a hole."""
        if (tenant, conv) == writing:
            return 1 << 62
        ceiling = NO_WRITE
        for slot in self.writing_chain.get((tenant, conv), ()):
            if self.pos[slot] < 0:
                return 1 << 62
            ceiling = max(ceiling, self.pos[slot])
        return ceiling

    def _chunks_of(
        self,
        tenant: int,
        batch_only: bool,
        taken: set[int],
        protected: set[bytes],
        writing: tuple[int, int] = (0, 0),
    ) -> Iterable[Chunk]:
        """The tenant's evictable chunks: its oldest CHAIN_WINDOW prefix chains, each whole
        and tail first. A chain is never left with a block beyond a hole: from the tail down,
        the first block that must stay (pinned, protected, of another class than the pick
        takes, or below a write in flight) keeps every block under it as well."""
        done: set[int] = set()
        seen_chains: set[int] = set()
        yielded = scanned = 0
        for slot in list(self.tenant_lru.get(tenant, ())):
            if slot in done:
                continue
            conv = self.conv[slot]
            if conv:
                if conv in seen_chains:
                    continue
                seen_chains.add(conv)
                members = sorted(
                    self.chains[(tenant, conv)],
                    key=lambda s: (-self.pos[s], self.stamp[s]),
                )
                ceiling = self._write_ceiling(tenant, conv, writing)
            else:
                members, ceiling = [slot], NO_WRITE
            scanned += 1
            blocked = False
            produced = 0
            for member in members:
                if member in done:
                    continue
                pieces = None
                if not (batch_only and self.cls[member] != BATCH):
                    pieces = self._evictable_pieces(member, protected)
                if pieces is not None and not taken.isdisjoint(pieces):
                    continue  # already chosen: going anyway, so it holds nothing back
                if blocked or pieces is None or self.pos[member] <= ceiling:
                    blocked = True
                    continue
                if not done.isdisjoint(pieces):
                    continue  # the twin of a chunk just yielded
                done.update(pieces)
                produced += 1
                yield self._chunk(pieces)
            yielded += produced > 0
            if yielded >= CHAIN_WINDOW or scanned >= CHAIN_SCAN:
                return

    def _active(self, requester: int | None = None) -> set[int]:
        now = self.clock()
        active = {
            t for t, seen in self.last_seen.items() if now - seen <= ACTIVE_WINDOW_S
        }
        if requester is not None:
            active.add(requester)
        return active

    def _victims(
        self,
        n: int,
        protected: set[bytes],
        requester: int,
        partial: bool = False,
        conv: int = 0,
    ) -> list[tuple[str, int]] | None:
        """At least n slots of whole prefix chunks, as (rule, slot); None if not available.

        With partial, whatever can be taken (possibly fewer than n) is returned.
        """
        oldest = {t: self.stamp[next(iter(lru))] for t, lru in self.tenant_lru.items()}

        def chunks_of(tenant: int, batch_only: bool, taken: set[int]):
            return self._chunks_of(
                tenant, batch_only, taken, protected, (requester, conv)
            )

        chosen = select_victims(
            n,
            self.used,
            self.batch_used,
            {t: oldest.get(t, 0) for t in self.used},
            self.slots,
            self._active(requester),
            requester,
            chunks_of,
            partial,
            self.no_floor,
        )
        if chosen is None:
            return None
        victims: list[tuple[str, int]] = []
        listed: set[int] = set()
        for reason, chunk in chosen:
            for slot in chunk.members:
                if slot not in listed:
                    listed.add(slot)
                    victims.append((reason, slot))
        return victims

    def _evicted(self, reason: str, slot: int, requester: int) -> None:
        self.counts["evictions_taken"] += 1
        age = max(0.0, self.clock() - self.used_at[slot])
        self.evict_age_s = (
            age
            if self.evict_age_s is None
            else self.evict_age_s + EVICT_AGE_ALPHA * (age - self.evict_age_s)
        )
        self.counts["evict_" + reason] += 1
        if self.tenant[slot] != requester:
            self.counts["evict_cross_tenant"] += 1

    # --- ops. Each takes the calling rank first. ---

    def op_lookup(self, rank, key, touch=False):
        slot = self._best(key)
        if slot < 0:
            return [MISSING, -1, 0, -1]
        if touch and self.phase[slot] == READY:
            self._touch(slot)
        return [self.phase[slot], slot, self.gen[slot], self.writer[slot]]

    def op_lookup_many(self, rank, keys):
        return [self.op_lookup(rank, key) for key in keys]

    def op_lease(self, rank, key, owner=None):
        """Lease one key: op_lease_many for a request of one block."""
        return self.op_lease_many(rank, [key], owner)[0]

    def op_lease_many(self, rank, keys, owner=None):
        """Look up keys and pin their READY copies for this rank as one request's commit
        lease, making them MRU. Returns [phase, slot, gen, writer] per key.

        Leases are speculative (the plan may never load), so they are capped, but a refusal
        costs the request its whole host hit. It is therefore all or nothing and rare: a
        request is refused only while other tenants hold leases and its own tenant has
        either used its share of the cap or would pass the cap. Only slots the tenant does
        not already lease count. A tenant with no lease yet is always admitted, whatever the
        size of its request, and so is anyone alone; the gateway's holds (rank HOLDER) live
        long, so they have no such exemption and also a cap of their own. A refused READY key
        comes back MISSING with PIN_REFUSED as its writer.
        """
        tenant = self._owner(owner)[0]
        self.last_seen[tenant] = self.clock()
        slots = [self._best(key) for key in keys]
        ready = {s for s in slots if s >= 0 and self.phase[s] == READY}
        new = sum(1 for s in ready if tenant not in self.slot_lessees.get(s, ()))
        held = sum(1 for s in ready if tenant not in self.lease_log.get((rank, s), ()))
        refused = not self._lease_admitted(
            tenant, new, held if rank == HOLDER else None
        )
        if refused:
            self.counts["pin_cap_refused"] += 1
            self.counts["pin_cap_refused_keys"] += len(ready)
        replies = []
        for slot in slots:
            if slot < 0:
                replies.append([MISSING, -1, 0, -1])
            elif self.phase[slot] == READY and refused:
                replies.append([MISSING, -1, 0, PIN_REFUSED])
            else:
                if self.phase[slot] == READY:
                    self._lease(rank, slot, tenant)
                    self._touch(slot)
                replies.append(
                    [self.phase[slot], slot, self.gen[slot], self.writer[slot]]
                )
        return replies

    def _lease_admitted(self, tenant: int, new: int, held: int | None = None) -> bool:
        """`new`: slots the tenant would lease that it does not lease now. `held`: for the
        gateway's holds, how many of them it would newly hold itself; None for an engine's."""
        mine = self.tenant_leased[tenant]
        if new <= 0:
            return True
        if held is None and (mine == 0 or self.nleased == mine):
            return True
        limit = self.pin_limit()
        share = limit // (len(self.tenant_leased) + (0 if mine else 1))
        if held is not None and (
            self.holder_leased[tenant] + held > int(share * HOLDER_SHARE)
        ):
            return False
        return mine + new <= share and self.nleased + new <= limit

    def pin_limit(self) -> int:
        """Most slots that commit leases may hold at once, shared among the tenants holding
        them: PIN_CAP of the tier, but never fewer than PIN_CAP_MIN_SLOTS (a tiny pool is
        not shared among tenants in any useful way). Load pins are not counted."""
        return max(PIN_CAP_MIN_SLOTS, int(self.pin_cap * self.slots))

    def _lease(self, rank: int, slot: int, tenant: int) -> None:
        self._pin(rank, slot)
        log = self.lease_log.setdefault((rank, slot), [])
        if rank == HOLDER and tenant not in log:
            self.holder_leased[tenant] += 1
        log.append(tenant)
        lessees = self.slot_lessees.setdefault(slot, Counter())
        if not lessees[tenant]:
            self.tenant_leased[tenant] += 1
            self.nleased += 1
        lessees[tenant] += 1

    def _forget_lease(self, rank: int, slot: int, tenant: int, log: list[int]) -> None:
        """One lease of `tenant` on the slot ended; `log` is what remains of the rank's."""
        if rank == HOLDER and tenant not in log:
            self.holder_leased[tenant] -= 1
            if not self.holder_leased[tenant]:
                del self.holder_leased[tenant]
        lessees = self.slot_lessees[slot]
        lessees[tenant] -= 1
        if lessees[tenant]:
            return
        del lessees[tenant]
        if not lessees:
            del self.slot_lessees[slot]
        self.tenant_leased[tenant] -= 1
        if not self.tenant_leased[tenant]:
            del self.tenant_leased[tenant]
        self.nleased -= 1

    def op_unlease(self, rank, slots):
        """Release commit leases (op_lease_many); load pins are released with unpin."""
        for slot in slots:
            tenants = self.lease_log.get((rank, slot))
            if not tenants:
                raise RuntimeError(
                    "shared pool: unlease of a slot this rank has not leased"
                )
            tenant = tenants.pop()
            self._forget_lease(rank, slot, tenant, tenants)
            if not tenants:
                del self.lease_log[(rank, slot)]
            self._unpin(rank, slot)

    def _owner(self, owner) -> tuple[int, int, int]:
        """(tenant, class, conversation tag) from a request's owner triple; anything
        malformed is the shared unattributed tenant, never an error."""
        try:
            tenant, cls, conv = owner
            if (
                all(type(v) is int for v in (tenant, cls, conv))
                and 0 <= tenant < TENANT_MAX
                and 0 <= cls <= BATCH
                and 0 <= conv < 1 << 63
            ):
                return tenant, cls, conv
        except (TypeError, ValueError):
            pass
        return UNATTRIBUTED, INTERACTIVE, 0

    def op_alloc(self, rank, keys, reserved, protected, owner=None, positions=None):
        """A WRITING slot per key, invisible to lookup. Returns [slots, gens, evicted keys].

        owner is [tenant, class, conversation tag] and positions the end token of each key
        (-1 unknown): both are recorded on the slots. Slots reserved for this rank go
        first, then free slots, then whole chunks chosen by the fair policy (never one
        holding a key of this call or in protected). Fewer slots than keys come back when
        the room cannot be found (everything left is pinned, being written, or protected by the
        fairness floors); the caller then aborts them and skips the store.
        """
        if not all(0 < len(key) <= KEY_MAX for key in keys):
            raise ValueError("bad pool key")
        tenant, cls, conv = self._owner(owner)
        self.last_seen[tenant] = self.clock()
        keep = set(protected) | set(keys)
        slots: list[int] = []
        evicted: list[bytes] = []
        deficit = len(keys) - len(reserved) - len(self.free)
        if deficit > 0:
            for reason, victim in self._victims(
                deficit, keep, tenant, partial=True, conv=conv
            ):
                evicted.append(self.key[victim])
                self._evicted(reason, victim, tenant)
                self._retire(victim)
        for i, key in enumerate(keys):
            if reserved:
                slot = reserved.pop()
                if self.phase[slot] != RESERVED or self.writer[slot] != rank:
                    raise RuntimeError("shared pool: reserved slot is not ours")
            elif self.free:
                slot = self.free.pop()
            else:
                break
            self.phase[slot], self.pins[slot], self.writer[slot] = WRITING, 0, rank
            self.gen[slot] += 1
            self.tenant[slot], self.cls[slot], self.conv[slot] = tenant, cls, conv
            position = positions[i] if positions and i < len(positions) else -1
            self.pos[slot] = position if type(position) is int else -1
            self._hash_in(slot, key)
            self.nwriting += 1
            if conv:
                self.writing_chain.setdefault((tenant, conv), set()).add(slot)
            slots.append(slot)
        return [slots, [self.gen[s] for s in slots], evicted]

    def op_publish(self, rank, items):
        """WRITING -> READY once the GPU->host copy finished. items are [slot, key, gen]."""
        for slot, key, gen in items:
            self._own_write(rank, slot, key, gen)
            self._make_ready(slot)
            self.counts["writes"] += 1

    def op_abort(self, rank, slot, key, gen):
        self._own_write(rank, slot, key, gen)
        self._hash_out(slot)
        self._write_over(slot)
        self._free(slot)

    def op_quarantine(self, rank, slot, key, gen):
        """Hide a write a failed copy may still land on; the slot is never reused."""
        self._own_write(rank, slot, key, gen)
        self._hash_out(slot)
        self._write_over(slot)
        self.phase[slot] = QUARANTINED
        self.counts["quarantined"] += 1

    def op_pin(self, rank, key, slot, gen):
        """Pin a READY copy of key for a load; the slot, or -1 if it is gone."""
        if not (
            0 <= slot < self.slots
            and self.key[slot] == key
            and self.phase[slot] == READY
            and (gen < 0 or self.gen[slot] == gen)
        ):
            slot = self._best(key)
            if slot < 0 or self.phase[slot] != READY:
                return [-1, 0]
        self._pin(rank, slot)
        self._touch(slot)
        return [slot, self.gen[slot]]

    def op_unpin(self, rank, slots):
        for slot in slots:
            self._unpin(rank, slot)

    def op_retire(self, rank, slot, key, gen):
        """Remove a READY copy (invalidation). False if it was already gone."""
        if not (
            0 <= slot < self.slots
            and self.key[slot] == key
            and self.phase[slot] == READY
            and (gen < 0 or self.gen[slot] == gen)
        ):
            return False
        self._retire(slot)
        return True

    def op_evict(self, rank, n, protected, owner=None):
        """Take at least n slots for this rank, whole prefix chunks at a time, chosen by the
        fair policy for the requesting tenant (owner, as in alloc).

        All or nothing. The first n slots wait as RESERVED for this rank's next
        alloc, so the peer cannot take them in between; the rest are freed.
        Returns [[key, slot], ...] for the reserved ones, or None.
        """
        if n <= 0:
            return []
        tenant, _, conv = self._owner(owner)
        self.last_seen[tenant] = self.clock()
        victims = self._victims(n, set(protected), tenant, conv=conv)
        if victims is None:
            return None
        taken = []
        for reason, slot in victims:
            key = self.key[slot]
            self._evicted(reason, slot, tenant)
            self._retire(slot)
            if len(taken) < n:
                self.free.pop()  # _retire put exactly this slot last
                self.phase[slot], self.writer[slot] = RESERVED, rank
                taken.append([key, slot])
        return taken

    def op_release(self, rank, slots):
        """Return RESERVED slots this rank no longer needs."""
        for slot in slots:
            if self.phase[slot] != RESERVED or self.writer[slot] != rank:
                raise RuntimeError("shared pool: released slot is not reserved by us")
            self._free(slot)

    def op_touch(self, rank, keys, owner=None):
        """Make keys' READY copies most recent, in order: the last key ends MRU. The owner,
        if given, is the tenant whose request this was: it counts as active, and blocks
        another conversation of the same tenant wrote become that conversation's."""
        tenant, _, conv = self._owner(owner)
        self.last_seen[tenant] = self.clock()
        for key in keys:
            slot = self._best(key)
            if slot >= 0 and self.phase[slot] == READY:
                self._touch(slot)
            if not conv:
                continue
            # Every READY copy (the other rank's twin too), or evicting the old
            # conversation would take the new one's head.
            for copy in list(self.by_key.get(key, ())):
                if (
                    self.phase[copy] == READY
                    and self.conv[copy] != conv
                    and self.tenant[copy] == tenant
                ):
                    self._retag(copy, conv)

    def op_set_no_floor(self, rank, tenants):
        """The gateway names the tenants that get no floor (it replaces the set). A malformed
        entry is ignored; an empty list gives every tenant its floor back."""
        self.no_floor = {t for t in tenants if type(t) is int and 0 < t < TENANT_MAX}

    def op_reset(self, rank, drop_ready):
        """Forget what this rank holds: pins, reservations, unpublished writes.

        drop_ready also retires the READY blocks this rank wrote (a cache reset).
        """
        for slot in list(self.rank_pins[rank]):
            self._unpin_all(rank, slot)
        cleared = False
        self.survivors = []
        for slot in range(self.slots):
            if self.writer[slot] != rank:
                continue
            if self.phase[slot] == RESERVED:
                self._free(slot)
            elif self.phase[slot] == WRITING:
                self._hash_out(slot)
                self._write_over(slot)
                self._free(slot)
            elif drop_ready and self.phase[slot] == READY:
                key = self.key[slot]
                self.quiet = True
                try:
                    self._retire(slot)
                finally:
                    self.quiet = False
                cleared = True
                if self._ready_copy(key, slot):
                    self.survivors.append(key)
        if cleared:
            self.seq += 1
            if self.deltas is not None:
                self.deltas.append((self.seq, "cleared", None, 0, 0, 0, -1, rank))
            # A block the peer also holds stays resident: announce it again, as the peer's.
            for key in dict.fromkeys(self.survivors):
                slot = self._best(key)
                if slot >= 0 and self.phase[slot] == READY:
                    self._emit("stored", slot, key)
        self.survivors = []

    def op_release_pins(self, rank):
        """Drop every pin and reservation of this rank. Its writes stay (see drop_rank)."""
        for slot in list(self.rank_pins[rank]):
            self._unpin_all(rank, slot)
        for slot in range(self.slots):
            if self.phase[slot] == RESERVED and self.writer[slot] == rank:
                self._free(slot)

    def _unpin_all(self, rank: int, slot: int) -> None:
        remaining = self.lease_log.pop((rank, slot), [])
        while remaining:
            tenant = remaining.pop()
            self._forget_lease(rank, slot, tenant, remaining)
        for _ in range(self.rank_pins[rank][slot]):
            self._unpin(rank, slot)

    def op_counts(self, rank):
        return self.snapshot()

    def op_residency(self, rank, limit=1 << 20, detail=False):
        """READY blocks, oldest first, with the rank that wrote each: [version, [[key, writer]...]].

        With detail, each block also carries tenant, class, conversation tag and end token,
        and the reply ends with the stream position the snapshot is consistent with and the
        pool's shape: [version, blocks, seq, {groups, group_ids, tail_groups, chunk_tokens,
        slots, width}]. A stream client applies
        deltas after that seq.
        """
        slots = list(self.lru)[:limit]
        if not detail:
            return [self.version, [[self.key[s], self.writer[s]] for s in slots]]
        blocks = [
            [
                self.key[s],
                self.writer[s],
                self.tenant[s],
                self.cls[s],
                self.conv[s],
                self.pos[s],
            ]
            for s in slots
        ]
        shape = dict(
            groups=self.groups,
            group_ids=list(self.group_ids),
            tail_groups=list(self.tail_groups),
            chunk_tokens=self.chunk_tokens,
            slots=self.slots,
            width=self.width,
        )
        return [self.version, blocks, self.seq, shape]

    # --- not ops ---

    def drop_rank(self, rank: int) -> None:
        """The rank's scheduler is gone: release its pins, hold its writes for its worker."""
        self.op_release_pins(rank)
        for slot in range(self.slots):
            if self.writer[slot] == rank and self.phase[slot] == WRITING:
                self._hash_out(slot)
                self._write_over(slot)
                self.phase[slot] = QUARANTINED
                self.held[rank].append(slot)
                self.counts["quarantined"] += 1

    def release_held(self, rank: int) -> int:
        slots, self.held[rank] = self.held[rank], []
        for slot in slots:
            self._free(slot)
        return len(slots)

    def fairness(self) -> dict[str, int]:
        """Who holds what, without naming anyone: counts of tenants, not tenants."""
        active = self._active()
        floor = share_floor(self.slots, len(active))
        held = [self.used[t] for t in active if t in self.used]
        return dict(
            tenants=len(self.used),
            tenants_active=len(active),
            tenants_over_share=sum(1 for n in held if n > floor),
            share_floor_slots=floor,
            max_tenant_slots=max(self.used.values(), default=0),
            max_tenant_pinned_slots=max(self.tenant_pinned.values(), default=0),
            leased_slots=self.nleased,
            max_tenant_leased_slots=max(self.tenant_leased.values(), default=0),
            pin_cap_slots=self.pin_limit(),
            **{f"{CLASS_NAMES[c]}_slots": self.class_used[c] for c in range(3)},
        )

    def snapshot(self) -> dict:
        return dict(
            self.counts,
            resident_bytes=len(self.lru) * self.width,
            capacity_bytes=self.slots * self.width,
            free_slots=len(self.free),
            evictable_slots=self.nevict,
            pending=self.nwriting,
            pinned_slots=self.npinned,
            width=self.width,
            groups=self.groups,
            group_ids=list(self.group_ids),
            tail_groups=list(self.tail_groups),
            chunk_tokens=self.chunk_tokens,
            seq=self.seq,
            **(
                {}
                if self.evict_age_s is None
                else dict(host_evict_age_s=round(self.evict_age_s, 1))
            ),
            **self.fairness(),
        )

    def check(self) -> None:
        """Assert the index is self-consistent. For tests and post-mortems."""
        phase = self.phase
        assert len(self.free) == len(set(self.free))
        assert all(phase[s] == FREE for s in self.free)
        assert phase.count(FREE) == len(self.free)
        ready = [s for s in range(self.slots) if phase[s] == READY]
        assert sorted(self.lru) == ready
        assert self.nwriting == phase.count(WRITING)
        assert self.nevict == sum(1 for s in ready if not self.pins[s])
        assert all(p >= 0 for p in self.pins)
        assert all(self.pins[s] > 0 for s in range(self.slots) if phase[s] == DEAD)
        for rank, mine in self.rank_pins.items():
            assert all(c > 0 for c in mine.values()), rank
        assert self.pins == [
            sum(m[s] for m in self.rank_pins.values()) for s in range(self.slots)
        ]
        hashed = sorted(s for copies in self.by_key.values() for s in copies)
        assert hashed == sorted(
            s for s in range(self.slots) if phase[s] in (READY, WRITING)
        )
        assert all(phase[s] == QUARANTINED for r in self.held.values() for s in r)
        held_slots = [s for s in range(self.slots) if phase[s] in (READY, WRITING)]
        assert sum(self.used.values()) == len(held_slots)
        assert self.used == Counter(self.tenant[s] for s in held_slots)
        assert self.class_used == Counter(self.cls[s] for s in held_slots)
        assert self.batch_used == Counter(
            self.tenant[s] for s in held_slots if self.cls[s] == BATCH
        )
        assert sorted(s for lru in self.tenant_lru.values() for s in lru) == ready
        assert all(
            self.tenant[s] == t for t, lru in self.tenant_lru.items() for s in lru
        )
        chained = sorted(s for slots in self.chains.values() for s in slots)
        assert chained == sorted(s for s in ready if self.conv[s])
        pinned = [s for s in range(self.slots) if self.pins[s]]
        assert self.npinned == len(pinned)
        assert self.tenant_pinned == Counter(self.tenant[s] for s in pinned)
        per_slot: dict[int, Counter[int]] = {}
        for (_, slot), ts in self.lease_log.items():
            per_slot.setdefault(slot, Counter()).update(ts)
        assert per_slot == self.slot_lessees
        leases = Counter(t for lessees in per_slot.values() for t in lessees)
        assert self.tenant_leased == leases
        assert self.nleased == sum(leases.values())
        assert self.holder_leased == Counter(
            t for (r, _), ts in self.lease_log.items() if r == HOLDER for t in set(ts)
        )
        for (rank, slot), tenants in self.lease_log.items():
            assert tenants and len(tenants) <= self.rank_pins[rank][slot]
        writing = sorted(s for g in self.writing_chain.values() for s in g)
        assert writing == sorted(
            s for s in range(self.slots) if phase[s] == WRITING and self.conv[s]
        )


class _Link:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buffer = bytearray()
        self.rank: int | None = None  # None until attached
        self.role = ""
        self.out = (
            bytearray()
        )  # an observer's unsent replies (its socket is non-blocking)


class _Subscriber:
    """One change-stream client. Never blocks the owner: what the socket will not take now
    waits in `buffer`, and a subscriber whose buffer outgrows `limit` is dropped."""

    def __init__(self, sock: socket.socket, limit: int):
        sock.setblocking(False)
        self.sock, self.limit = sock, limit
        self.buffer = bytearray()

    def push(self, data: bytes) -> bool:
        """Queue data and send what fits. False if the subscriber is gone or too far behind."""
        self.buffer += data
        return self.drain() and len(self.buffer) <= self.limit

    def drain(self) -> bool:
        while self.buffer:
            try:
                sent = self.sock.send(self.buffer)
            except BlockingIOError:
                return True
            except OSError:
                return False
            del self.buffer[:sent]
        return True


def remove_stale_socket(path: str) -> None:
    """Unlink a socket file of ours that no process listens on; leave anything else."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise SystemExit(f"shared pool owner: {path} exists and is not our socket")
    os.unlink(path)


def events_path(sock_path: str) -> str:
    """The change stream's socket, next to the owner's request socket."""
    return sock_path.removesuffix(".sock") + ".events.sock"


def delta_line(delta: tuple) -> bytes:
    """One stream line: seq, kind, then the block (key as hex, tenant, class, conversation
    tag, end token, writer rank) for stored and removed; `cleared` names the writer."""
    seq, kind, key, tenant, cls, conv, pos, writer = delta
    body = dict(seq=seq, t=kind, w=writer, tier="host")
    if key is not None:
        body.update(k=key.hex(), tn=tenant, c=cls, v=conv, p=pos)
    return json.dumps(body, separators=(",", ":")).encode() + b"\n"


class Server:
    """The owner's event loop."""

    def __init__(
        self,
        directory: Path,
        sock_path: str,
        alive=pid_alive,
        *,
        max_buffer: int = STREAM_BUFFER_BYTES,
        clock: Callable[[], float] = time.monotonic,
        pin_cap: float | None = None,
    ):
        self.directory = Path(directory)
        self.region = self.directory / "region"
        self.sock_path = sock_path
        self.events_path = events_path(sock_path)
        self.max_buffer = max_buffer
        self.clock = clock
        self.pin_cap = (
            float(os.environ.get("SOM_POOL_PIN_CAP", PIN_CAP))
            if pin_cap is None
            else pin_cap
        )
        self.subscribers: dict[int, _Subscriber] = {}
        self.stream: Counter[str] = Counter()  # subscribers dropped, deltas sent
        self.stats_at = 0.0
        self.event_listener: socket.socket | None = None
        self.alive = alive
        self.index: PoolIndex | None = None
        self.workers: dict[int, set[int]] = {0: set(), 1: set()}
        # Worker pids of a rank whose scheduler is gone: its quarantined writes wait for these only,
        # so a restarted rank's new workers do not keep the old generation's slots held.
        self.retired: dict[int, set[int]] = {0: set(), 1: set()}
        self.attached: dict[int, bool] = {0: False, 1: False}
        self.prefaulted = False
        self.epoch = os.urandom(8).hex()
        self.links: dict[int, _Link] = {}
        self.sel = selectors.DefaultSelector()
        self.stopping = False
        self.wake_r, self.wake_w = socket.socketpair()
        self.listener: socket.socket | None = None

    def claim(self) -> None:
        """A directory has one owner for its whole life; a restart finds the mark."""
        try:
            fd = os.open(
                self.directory / "owner", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
        except FileExistsError:
            raise SystemExit(
                "shared pool owner: this directory already had an owner; its index "
                "is gone, so the job must restart"
            ) from None
        with os.fdopen(fd, "w") as mark:
            mark.write(f"{os.getpid()} {self.epoch}\n")

    def listen(self) -> None:
        # claim() made this process the only owner, so a socket file left by a killed one
        # is nobody's: bind would fail with EADDRINUSE on it.
        for path in (self.sock_path, self.events_path):
            remove_stale_socket(path)
        old = os.umask(0o177)
        try:
            self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.listener.bind(self.sock_path)
        finally:
            os.umask(old)
        self.listener.listen(8)
        self.sel.register(self.listener, selectors.EVENT_READ, "listen")
        old = os.umask(0o177)
        try:
            self.event_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.event_listener.bind(self.events_path)
        finally:
            os.umask(old)
        self.event_listener.listen(8)
        self.sel.register(self.event_listener, selectors.EVENT_READ, "events")
        self.sel.register(self.wake_r, selectors.EVENT_READ, "wake")

    def stop(self) -> None:
        self.stopping = True
        try:
            self.wake_w.send(b"x")
        except OSError:
            pass

    def _dispatch(self, event) -> None:
        tag = event.data
        if tag == "listen":
            self._accept()
        elif tag == "events":
            self._subscribe()
        elif isinstance(tag, _Subscriber):
            self._subscriber_ready(tag, event.events)
        elif tag == "wake":
            self.wake_r.recv(64)
        else:
            if event.events & selectors.EVENT_READ:
                self._readable(tag)
            if event.events & selectors.EVENT_WRITE:
                self._link_writable(tag)

    def serve_forever(self) -> None:
        while not self.stopping:
            for event, _ in self.sel.select(TICK_S):
                self._dispatch(event)
            self.tick()
        for link in list(self.links.values()):
            self._close(link)
        for sub in list(self.subscribers.values()):
            self._drop(sub, "shutdown")
        self.listener.close()
        self.event_listener.close()
        for path in (self.sock_path, self.events_path):
            try:
                os.unlink(path)
            except OSError:
                pass

    def tick(self) -> None:
        """Free the writes of a dead rank once its worker processes are gone; push stats."""
        if self.index is None:
            return
        self._flush_deltas()
        now = self.clock()
        if self.subscribers and now - self.stats_at >= STATS_EVERY_S:
            self.stats_at = now
            line = json.dumps(dict(t="stats", **self._counts()), separators=(",", ":"))
            self._publish(line.encode() + b"\n")
        for rank in (0, 1):
            if self._worker_gone(rank):
                self.retired[rank] = set()
                if self.index.held[rank]:
                    freed = self.index.release_held(rank)
                    print(
                        f"SOM_POOL_OWNER released {freed} quarantined slots of rank {rank}",
                        flush=True,
                    )

    def _worker_gone(self, rank: int) -> bool:
        pids = self.retired[rank]
        return bool(pids) and not any(self.alive(pid) for pid in pids)

    def _accept(self) -> None:
        sock, _ = self.listener.accept()
        link = _Link(sock)
        self.links[sock.fileno()] = link
        self.sel.register(sock, selectors.EVENT_READ, link)

    def _readable(self, link: _Link) -> None:
        try:
            data = link.sock.recv(1 << 20)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            data = b""
        if not data:
            self._close(link)
            return
        link.buffer += data
        while len(link.buffer) >= 4:
            (size,) = FRAME.unpack_from(link.buffer)
            if size > MAX_FRAME:
                self._close(link)
                return
            if len(link.buffer) < 4 + size:
                return
            body = bytes(link.buffer[4 : 4 + size])
            del link.buffer[: 4 + size]
            try:
                reply = self._handle(link, _decode(body))
                if link.role in ("observer", "holder"):
                    if not self._send_later(link, FRAME.pack(len(reply)) + reply):
                        self._close(link)
                        return
                else:
                    link.sock.sendall(FRAME.pack(len(reply)) + reply)
            except OSError:
                self._close(link)
                return

    def _send_later(self, link: _Link, data: bytes) -> bool:
        """Queue a reply to an observer and send what its socket takes now. A snapshot is
        larger than a socket buffer, and an observer that stops reading must not stop the
        owner (and with it both engines). False if the observer is gone or too far behind."""
        link.out += data
        if not self._drain_link(link):
            return False
        if link.out and link.sock.fileno() in self.links:
            self.sel.modify(
                link.sock, selectors.EVENT_READ | selectors.EVENT_WRITE, link
            )
        return len(link.out) <= LINK_BUFFER_BYTES

    def _drain_link(self, link: _Link) -> bool:
        while link.out:
            try:
                sent = link.sock.send(link.out)
            except (BlockingIOError, InterruptedError):
                return True
            except OSError:
                return False
            del link.out[:sent]
        return True

    def _link_writable(self, link: _Link) -> None:
        if link.sock.fileno() not in self.links:
            return
        if not self._drain_link(link):
            self._close(link)
        elif not link.out:
            self.sel.modify(link.sock, selectors.EVENT_READ, link)

    def _close(self, link: _Link) -> None:
        if self.links.pop(link.sock.fileno(), None) is None:
            return
        self.sel.unregister(link.sock)
        link.sock.close()
        if link.role == "holder" and self.index is not None:
            # A gateway that died takes its leases with it; nobody else would release them.
            self.index.op_release_pins(HOLDER)
            self.index.no_floor = set()
        if link.role == "sched" and self.index is not None:
            self.index.drop_rank(link.rank)
            self.attached[link.rank] = False
            self.retired[link.rank] |= self.workers[link.rank]
            self.workers[link.rank] = set()
            print(
                f"SOM_POOL_OWNER rank {link.rank} scheduler gone: pins dropped, "
                f"{len(self.index.held[link.rank])} writes quarantined",
                flush=True,
            )

    def _handle(self, link: _Link, ops: list) -> bytes:
        results = []
        for name, *args in ops:
            try:
                results.append(self._op(link, name, args))
            except Exception as error:  # reported to the caller; the owner stays up
                results.append({"err": f"{type(error).__name__}: {error}"})
        index = self.index
        reply = _encode(
            [results, len(index.free) if index else 0, index.nevict if index else 0]
        )
        self._flush_deltas()
        return reply

    def _counts(self) -> dict:
        return dict(
            self.index.snapshot(),
            **{f"stream_{k}": v for k, v in self.stream.items()},
            stream_subscribers=len(self.subscribers),
        )

    def _flush_deltas(self) -> None:
        index = self.index
        if index is None or not index.deltas:
            return
        deltas, index.deltas = index.deltas, []
        if self.subscribers:
            self.stream["deltas"] += len(deltas)
            self._publish(b"".join(map(delta_line, deltas)))

    def _publish(self, data: bytes) -> None:
        for sub in list(self.subscribers.values()):
            if not sub.push(data):
                self._drop(sub, "slow")
            elif sub.buffer:
                self.sel.modify(
                    sub.sock, selectors.EVENT_READ | selectors.EVENT_WRITE, sub
                )

    def _subscribe(self) -> None:
        sock, _ = self.event_listener.accept()
        sub = _Subscriber(sock, self.max_buffer)
        self.subscribers[sock.fileno()] = sub
        self.sel.register(sock, selectors.EVENT_READ, sub)
        index = self.index
        hello = dict(t="hello", epoch=self.epoch, seq=index.seq if index else 0)
        if not sub.push(json.dumps(hello).encode() + b"\n"):
            self._drop(sub, "gone")

    def _subscriber_ready(self, sub: _Subscriber, events: int) -> None:
        if events & selectors.EVENT_READ:
            try:
                data = sub.sock.recv(4096)  # subscribers say nothing; EOF means gone
            except (BlockingIOError, InterruptedError):
                data = None
            except OSError:
                data = b""
            if data == b"":
                self._drop(sub, "gone")
                return
        if events & selectors.EVENT_WRITE:
            if not sub.drain():
                self._drop(sub, "gone")
            elif not sub.buffer:
                self.sel.modify(sub.sock, selectors.EVENT_READ, sub)

    def _drop(self, sub: _Subscriber, why: str) -> None:
        """Close a subscriber. A dropped client reconnects and takes a fresh snapshot."""
        if self.subscribers.pop(sub.sock.fileno(), None) is None:
            return
        self.sel.unregister(sub.sock)
        sub.sock.close()
        self.stream["dropped_" + why] += 1

    def _op(self, link: _Link, name: str, args: list):
        if name == "attach":
            return self._attach(link, *args)
        if link.role == "":
            raise RuntimeError("attach first")
        if link.role == "worker":
            raise RuntimeError("workers do not use the index")
        if link.role == "holder" and name not in HOLDER_OPS:
            raise RuntimeError(
                "holders only lease, unlease and set the no-floor tenants"
            )
        if self.index is None:
            if name == "residency":
                return [0, []]
            raise RuntimeError("index not initialized")
        if link.role == "observer" and name not in ("residency", "counts"):
            raise RuntimeError("observers are read-only")
        if name == "counts":
            return self._counts()
        return getattr(self.index, "op_" + name)(link.rank, *args)

    def _attach(
        self,
        link: _Link,
        role,
        rank,
        width=0,
        layout=b"",
        groups=1,
        pid=0,
        group_ids=None,
        tail_groups=(),
        chunk_tokens=0,
    ):
        if link.role:
            raise RuntimeError("already attached")
        if role == "holder" and any(
            other.role == "holder" for other in self.links.values()
        ):
            raise RuntimeError("a lease holder is already attached")
        if role in ("observer", "holder"):
            link.role, link.rank = role, OBSERVER if role == "observer" else HOLDER
            link.sock.setblocking(False)
            return dict(epoch=self.epoch)
        if rank not in (0, 1):
            raise ValueError("invalid rank")
        if role == "worker":
            # A restarted rank: forget pids that are gone before counting the new one.
            self.workers[rank] = {p for p in self.workers[rank] if self.alive(p)}
            self.workers[rank].add(int(pid))
            link.role, link.rank = role, rank
            return dict(epoch=self.epoch, prefaulted=self.prefaulted)
        if role != "sched":
            raise ValueError("invalid role")
        if self.attached[rank]:
            raise RuntimeError("a scheduler is already attached for this rank")
        ids = tuple(sorted(range(groups) if group_ids is None else group_ids))
        tails = tuple(sorted(tail_groups))
        if not all(type(g) is int and 0 <= g < groups for g in ids + tails):
            raise ValueError("invalid KV group ids")
        if self.index is None:
            self.index = PoolIndex(
                self.region.stat().st_size,
                width,
                layout,
                groups,
                clock=self.clock,
                pin_cap=self.pin_cap,
                group_ids=ids,
                tail_groups=tails,
                chunk_tokens=chunk_tokens,
            )
            self.index.deltas = []
        elif (width, layout, groups, ids, tails, chunk_tokens) != (
            self.index.width,
            self.index.layout,
            self.index.groups,
            self.index.group_ids,
            self.index.tail_groups,
            self.index.chunk_tokens,
        ):
            raise ValueError(
                "shared pool layout mismatch: the engines differ in model, KV dtype, "
                "block size or group layout"
            )
        self.attached[rank] = True
        link.role, link.rank = role, rank
        return dict(epoch=self.epoch, slots=self.index.slots)


class PoolClient:
    """One connection to the owner. Not thread-safe: the scheduler is one thread."""

    def __init__(
        self,
        sock_path: str,
        role: str,
        rank: int = OBSERVER,
        *,
        width: int = 0,
        layout: bytes = b"",
        groups: int = 1,
        pid: int = 0,
        group_ids: Iterable[int] | None = None,
        tail_groups: Iterable[int] = (),
        chunk_tokens: int = 0,
    ):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(sock_path)
        self.rank, self.role = rank, role
        self.lost = False
        self.free_slots = self.evictable_slots = 0
        self.calls = 0
        ids = None if group_ids is None else list(group_ids)
        (self.info,) = self.call(
            [
                "attach",
                role,
                rank,
                width,
                layout,
                groups,
                pid,
                ids,
                list(tail_groups),
                chunk_tokens,
            ]
        )
        self.epoch = self.info["epoch"]

    def call(self, *ops):
        """Send one batch; return one result per op. Raises OwnerLost, or the op's error."""
        if self.lost:
            raise OwnerLost("shared pool owner is gone; it is not restartable")
        body = _encode(list(ops))
        try:
            self.sock.sendall(FRAME.pack(len(body)) + body)
            reply = self._frame()
        except OSError:
            reply = None
        if reply is None:
            self.lost = True
            raise OwnerLost("shared pool owner closed the connection")
        results, self.free_slots, self.evictable_slots = reply
        self.calls += 1
        for result in results:
            if isinstance(result, dict) and "err" in result:
                raise RuntimeError("shared pool owner: " + result["err"])
        return results

    def _frame(self):
        head = self._read(4)
        if head is None:
            return None
        body = self._read(FRAME.unpack(head)[0])
        return None if body is None else _decode(body)

    def _read(self, n: int):
        chunks = []
        while n:
            piece = self.sock.recv(min(n, 1 << 20))
            if not piece:
                return None
            chunks.append(piece)
            n -= len(piece)
        return b"".join(chunks)

    def close(self) -> None:
        self.sock.close()


# --- prefault ---

MPOL_INTERLEAVE = 3
MADV_HUGEPAGE = 14
MADV_POPULATE_WRITE = 23
SYS_MBIND = {"x86_64": 237, "aarch64": 235}


def online_nodes() -> list[int]:
    try:
        text = Path("/sys/devices/system/node/online").read_text().strip()
    except OSError:
        return []
    nodes: list[int] = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        nodes.extend(range(int(low), int(high or low) + 1))
    return nodes


def interleave(address: int, size: int, nodes: list[int]) -> str:
    """mbind(MPOL_INTERLEAVE) over every online node; a shmem policy outlives the mapping."""
    number = SYS_MBIND.get(platform.machine())
    if number is None or len(nodes) < 2:
        return "skipped"
    mask = (ctypes.c_ulong * (max(nodes) // 64 + 1))()
    for node in nodes:
        mask[node // 64] |= 1 << (node % 64)
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(
        number,
        ctypes.c_void_p(address),
        ctypes.c_ulong(size),
        ctypes.c_int(MPOL_INTERLEAVE),
        mask,
        ctypes.c_ulong(max(nodes) + 2),
        ctypes.c_uint(0),
    )
    return "ok" if result == 0 else f"failed errno={ctypes.get_errno()}"


def meminfo(path: str, key: str) -> int:
    try:
        for line in Path(path).read_text().splitlines():
            if f"{key}:" in line:
                return int(line.split(":")[1].split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return -1


def huge_mode() -> str:
    try:
        mounts = [m.split() for m in Path("/proc/mounts").read_text().splitlines()]
        options = next(m[3] for m in mounts if m[1] == "/dev/shm")
        if "huge=always" in options or "huge=within_size" in options:
            return "mount"
    except (OSError, StopIteration, IndexError):
        pass
    try:
        text = Path("/sys/kernel/mm/transparent_hugepage/shmem_enabled").read_text()
        if "[advise]" in text or "[always]" in text or "[within_size]" in text:
            return "madvise"
    except OSError:
        pass
    return "unavailable"


def prefault(path: Path, huge: bool, step: int = 1 << 30) -> dict:
    """Fault every page of the region in, NUMA-interleaved, before an engine maps it."""
    started = time.monotonic()
    nodes = online_nodes()
    report: dict = dict(nodes=nodes)
    fd = os.open(path, os.O_RDWR)
    try:
        size = os.fstat(fd).st_size
        region = mmap.mmap(fd, size)
        anchor = ctypes.c_char.from_buffer(region)
        report["mbind"] = interleave(ctypes.addressof(anchor), size, nodes)
        if huge:
            report["huge"] = mode = huge_mode()
            if mode == "madvise":
                region.madvise(MADV_HUGEPAGE)
            elif mode == "unavailable":
                report["huge"] = (
                    "skipped: no huge tmpfs mount and no shmem THP (needs root)"
                )
            report["huge_kib_before"] = meminfo("/proc/meminfo", "ShmemHugePages")
        try:
            for start in range(0, size, step):
                region.madvise(MADV_POPULATE_WRITE, start, min(step, size - start))
            report["populate"] = "madvise"
        except (OSError, ValueError):
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(fd, 0, size)
                report["populate"] = "fallocate"
            else:  # not Linux: tests only
                for start in range(0, size, step):
                    region[start : start + min(step, size - start)] = bytes(
                        min(step, size - start)
                    )
                report["populate"] = "write"
        del anchor
        region.close()
        if huge:
            report["huge_kib_after"] = meminfo("/proc/meminfo", "ShmemHugePages")
    finally:
        os.close(fd)
    report["per_node_shmem_kib"] = {
        n: meminfo(f"/sys/devices/system/node/node{n}/meminfo", "Shmem") for n in nodes
    }
    report["seconds"] = round(time.monotonic() - started, 1)
    return report


def serve(directory: Path, sock_path: str) -> None:
    server = Server(directory, sock_path)
    server.claim()
    if os.environ.get("SOM_POOL_PREFAULT", "1") == "1":
        report = prefault(server.region, os.environ.get("SOM_POOL_HUGE") == "1")
        server.prefaulted = True
        print("SOM_POOL_PREFAULT " + str(report), flush=True)
    server.listen()
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: server.stop())
    print(f"SOM_POOL_OWNER ready pid={os.getpid()} sock={sock_path}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "serve":
        raise SystemExit("usage: pool_owner.py serve DIR SOCKET")
    serve(Path(sys.argv[2]), sys.argv[3])
