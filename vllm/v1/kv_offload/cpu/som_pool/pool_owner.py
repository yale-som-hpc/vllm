"""Index owner of the node-wide primary KV tier (SOM_SHARED_PRIMARY=1).

One process, started by run.sbatch before the engines, owns the block index of the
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

import bisect
import heapq
import ctypes
import json
import math
import mmap
import os
import platform
import selectors
import signal
import socket
import stat
import struct
import sys
import random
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
FLOOR_MODES = ("window", "p_return", "smooth")
HOLDER_OPS = ("lease_many", "unlease", "set_no_floor", "set_policy", "set_state")
NO_WRITE = -2  # below every end token, -1 (unknown) included
PIN_REFUSED = (
    -2
)  # in a lease reply's writer field: refused by the lease cap, not evicted
CHAIN_WINDOW = (
    8  # prefix chains considered at once when choosing a victim inside a tenant
)
EVICT_VALUE_CHAINS = 256  # chains scored per victim choice with evict_value
EVICT_VALUE_CHUNKS = 2048  # chunks scored at most
CHAIN_SCAN = 512  # chains (or lone chunks) looked at while finding those
# Restore-boundary loss accounting (TailLoss): histogram edges in tokens (a last bucket takes
# the rest), decision records kept, chains examined per decision, removed keys remembered for
# the re-store join, and how many loss-free decisions share one record.
TAIL_LOSS_EDGES = (1, 1024, 4096, 16384, 32768, 65536, 131072)
TAIL_LOSS_RECORDS = 256
TAIL_LOSS_CHAINS = 64
TAIL_LOSS_PENDING = 20000
TAIL_LOSS_SAMPLE = 16
TAIL_LOSS_EVENTS = 1000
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
    stamp: int = 0  # recency stamp of its oldest piece (smaller = older)
    # stamp of the chain's oldest block (pool_share off compares it); None: use stamp
    chain_stamp: int | None = None
    # A restore can end here: the chunk holds every group, tail groups included (always true for
    # a model with no tail groups). Chunks above a chain's highest such chunk can never be restored.
    tail: bool = True

    @property
    def members(self) -> tuple[int, ...]:
        return self.pieces or (self.id,)


@dataclass(frozen=True, slots=True)
class Pick:
    reason: str  # "batch_cap", "over_share" or "lru"; pool_share off uses "global_lru" (select_victims)
    tenant: int
    batch_only: bool  # take only the tenant's batch-class chunks


def share_floor(
    capacity: int, n_active: int, min_tenants: int = MIN_SHARE_TENANTS
) -> int:
    """F = C / max(N_active, 4): what an active tenant keeps whatever others do."""
    return max(1, capacity // max(n_active, min_tenants))


def pick_tenant(
    used: Mapping[int, int],
    batch_used: Mapping[int, int],
    oldest: Mapping[int, int],
    capacity: int,
    active: Collection[int],
    requester: int,
    exhausted: Collection[tuple[int, bool]] = (),
    no_floor: Collection[int] = (),
    min_tenants: int = MIN_SHARE_TENANTS,
    weight: Mapping[int, float] | None = None,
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

    weight (pool_floor_mode p_return): tenant -> estimated chance it returns, 0..1, replacing
    `active`. N_active becomes the sum of the weights and a tenant's floor F x its weight, so
    the floor shrinks smoothly as a tenant idles; under one slot it is no floor at all.
    """
    if weight is None:
        floor = share_floor(capacity, len(active), min_tenants)
    else:
        floor = max(1.0, capacity / max(sum(weight.values()), min_tenants))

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
        if weight is not None:
            own = floor * weight.get(tenant, 0.0)
            if tenant in no_floor or own < 1:
                return float("inf")
            return used[tenant] / own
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


def order_by_value(
    chunks: Iterable[Chunk],
    idle_age: Callable[[Chunk], float],
    p_return: Callable[[float], float | None],
    chunk_tokens: float,
) -> list[Chunk]:
    """The evict_value order for one tenant's chunks: lowest expected value per slot first.

        value(chain) = p_return(idle_age(chain)) x saved_tokens(chain) / slots(chain)

    * idle_age(chain): seconds since the most recently used chunk of the chain (the head of a
      chain that is still being extended keeps its tail alive).
    * p_return(age): the tenant's observed chance that a chain idle that long is asked for
      again (ReuseHistory); None when there is no data at all.
    * saved_tokens(chain): chunk_tokens per chunk (what a hit on it skips recomputing), so the
      value per slot differs between chains by the pieces a chunk occupies and by p_return.
      Depth enters through the order inside a chain, not the score: tail first, always, since
      a chunk whose parent is gone is useless (the same dependency rule as order_chunks).

    Chains are never interleaved. Chunks already on disk still go first. Ties (and chains of
    equal value) keep order_chunks' oldest-first order, and with no p_return data at all the
    result is order_chunks' exactly.
    """
    chunks = list(chunks)
    rank: dict[int, int] = {}
    chain_of = []
    for i, chunk in enumerate(chunks):
        chain_of.append(rank.setdefault(chunk.chain or -1 - i, len(rank)))
    age: dict[int, float] = {}
    saved: dict[int, float] = {}
    held: dict[int, int] = {}
    for chain, chunk in zip(chain_of, chunks):
        age[chain] = min(age.get(chain, math.inf), idle_age(chunk))
        saved[chain] = saved.get(chain, 0.0) + (chunk_tokens or 1.0)
        held[chain] = held.get(chain, 0) + chunk.slots
    value: dict[int, float] = {}
    for chain in rank.values():
        p = p_return(age[chain])
        if p is None:
            return order_chunks(chunks)
        value[chain] = p * saved[chain] / max(1, held[chain])
    keyed = [
        (not chunk.on_disk, value[chain], chain, -chunk.pos, chunk)
        for chain, chunk in zip(chain_of, chunks)
    ]
    keyed.sort(key=lambda k: k[:4])
    return [k[4] for k in keyed]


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
    order: Callable[[Iterable[Chunk]], list[Chunk]] = order_chunks,
    share: bool = True,
    min_tenants: int = MIN_SHARE_TENANTS,
    weight: Mapping[int, float] | None = None,
) -> list[tuple[str, Chunk]] | None:
    """Chunks to evict, with the rule that chose each, until at least `need` slots are freed.
    `order` ranks the chosen tenant's chunks (order_chunks, or the evict_value order).

    chunks_of(tenant, batch_only, taken) yields that tenant's evictable chunks, oldest
    first, leaving out what must stay (pinned, protected) and the slots already taken; it may
    return only a window of them and is asked again when that is used up. None if need
    cannot be met and not partial.
    Pure: it keeps its own copy of the counts as it goes.
    """
    if not share:
        return select_oldest(need, used, chunks_of, partial)
    used, batch_used, oldest = dict(used), dict(batch_used), dict(oldest)
    plans: dict[tuple[int, bool], deque[Chunk]] = {}
    exhausted: set[tuple[int, bool]] = set()
    taken: set[int] = set()
    chosen: list[tuple[str, Chunk]] = []
    freed = 0
    while freed < need:
        pick = pick_tenant(
            used,
            batch_used,
            oldest,
            capacity,
            active,
            requester,
            exhausted,
            no_floor,
            min_tenants,
            weight,
        )
        if pick is None:
            break
        plan_key = pick.tenant, pick.batch_only
        plan = plans.setdefault(plan_key, deque())
        while plan and not taken.isdisjoint(plan[0].members):
            plan.popleft()
        if not plan:
            plan.extend(order(chunks_of(pick.tenant, pick.batch_only, taken)))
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


def select_oldest(
    need: int,
    used: Mapping[int, int],
    chunks_of: Callable[[int, bool, set[int]], Iterable[Chunk]],
    partial: bool = False,
) -> list[tuple[str, Chunk]] | None:
    """pool_share off: after every chunk, the next victim is the eligible chunk whose chain is
    the oldest across all tenants (ties: lower tenant id). Only chunks that chunks_of yields are
    candidates, so a pinned, protected or write-barred chain is skipped in favour of the next
    older eligible one, whoever owns it; chains stay tail first. No floors, no batch cap, no
    no_floor, no value order: whatever evict_value says, each tenant's chunks come in chain
    order. A tenant's plan is refilled from chunks_of when used up (its window of chains is
    finite), and the tenant drops out only when a refill is empty."""
    used = dict(used)
    plans: dict[int, deque[Chunk]] = {}
    exhausted: set[int] = set()
    taken: set[int] = set()
    chosen: list[tuple[str, Chunk]] = []
    freed = 0
    while freed < need:
        best: tuple[tuple[int, int], int] | None = None
        for tenant, held in used.items():
            if held <= 0 or tenant in exhausted:
                continue
            plan = plans.setdefault(tenant, deque())
            while plan and not taken.isdisjoint(plan[0].members):
                plan.popleft()
            if not plan:
                plan.extend(chunks_of(tenant, False, taken))
            if not plan:
                exhausted.add(tenant)
                continue
            head = plan[0]
            age = head.stamp if head.chain_stamp is None else head.chain_stamp
            if best is None or (age, tenant) < best[0]:
                best = (age, tenant), tenant
        if best is None:
            break
        chunk = plans[best[1]].popleft()
        taken.update(chunk.members)
        chosen.append(("global_lru", chunk))
        freed += chunk.slots
        used[chunk.tenant] -= chunk.slots
    return chosen if freed >= need or partial else None


# --- pool_floor_mode smooth: a fitted return curve, a recompute-cost model, smooth fairness ---

# fit_return_curve.py output on the production inter-arrival aggregates (return_curve.json); the
# pool_return_curve policy key or SOM_POOL_RETURN_CURVE replaces it.
DEFAULT_RETURN_CURVE = dict(
    horizon_s=3600.0,
    cure=0.0,
    components=[[0.599325, -1.600674, 1.499931], [0.400675, 8.143206, 1.084923]],
)
# GPU-ms to recompute: price_default.json gpu_ms.prefill_tokens per token and gpu_ms.pairs per
# (token, earlier token) pair, read from there when that file sits beside this one.
DEFAULT_RECOMPUTE_COST = dict(token_ms=0.021342, pair_ms=3.648e-8)
def fair_k_from_R(R: float, clip: float) -> float:
    """fair_k that makes a tenant holding 2F (F its floor, large) worth 1/R of one holding F:
    the log factor k clip tanh(x / clip) moves by k clip tanh(1 / clip) between x = 0 and x = -1."""
    return math.log(R) / (clip * math.tanh(1.0 / clip))


def fair_R_from_k(k: float, clip: float) -> float:
    return math.exp(k * clip * math.tanh(1.0 / clip))


# Chain state labels the gateway attaches to a chain (see ReuseHistory.set_state): the optional
# fourth element of the owner, [tenant, class, conversation tag, state] with state an index into
# STATES, and the holder op set_state at a response's end. An owner of three elements carries no
# state: the chain keeps the one it has (DEFAULT_STATE when new). pool_return_curve holds one
# prior curve per state.
STATES = ("tool_pending", "interactive", "length", "aborted", "batch")
DEFAULT_STATE = "interactive"

SMOOTH_DEFAULTS = dict(
    # PROVISIONAL (a guess, not fitted): the value ratio that compensates a tenant for holding 2F
    # instead of F. fair_k is derived from it and the clip; a live fair_k alone (compatibility)
    # sets k directly and derives R, and R wins when both are given.
    fair_R=8.0,
    fair_k=fair_k_from_R(8.0, 6.0),  # strength of the below-floor protection (exp(k x))
    fair_clip=6.0,  # x is clip * tanh(x / clip): protection saturates, it never steps
    batch_k=1.0,  # a batch chunk's value is scaled by exp(-batch_k * batch_slots / (BATCH_CAP C))
    bandwidth_log=0.6,  # kernel width, in ln(age), of the evidence around an idle age
    pseudo_pool=8.0,  # chains' worth of at-risk time the prior is worth against the pooled evidence
    pseudo_tenant=4.0,  # the same for the pooled estimate against a tenant's own
    learn=True,  # false: prior-only (evidence is still gathered and reported, not used)
    refresh_s=1.0,  # evidence tables are rebuilt at most this often (0: on every read)
)
EVICT_REASON_COUNTS = tuple(
    "evict_" + r
    for r in ("batch_cap", "over_share", "under_share", "lru", "global_lru")
)
SMOOTH_RANGES = dict(
    fair_R=(1.0, 1e12),
    fair_k=(0.0, 50.0),
    fair_clip=(0.5, 50.0),
    batch_k=(0.0, 50.0),
    bandwidth_log=(0.05, 5.0),
    pseudo_pool=(0.0, 1e4),
    pseudo_tenant=(0.0, 1e4),
    refresh_s=(0.0, 3600.0),
)
EVIDENCE_LO_LN, EVIDENCE_HI_LN, EVIDENCE_STEP_LN = 0.0, math.log(86400.0), 0.25
EVIDENCE_BINS = int((EVIDENCE_HI_LN - EVIDENCE_LO_LN) / EVIDENCE_STEP_LN) + 1
# Bin j covers idle ages [LO[j], HI[j]): the ln-age grid points are the bin centres; the first bin
# starts at 0 and the last one has no end (its prior increment is taken to the grid's next edge).
EVIDENCE_LO = [0.0] + [
    math.exp(EVIDENCE_LO_LN + (j - 0.5) * EVIDENCE_STEP_LN)
    for j in range(1, EVIDENCE_BINS)
]
EVIDENCE_HI = EVIDENCE_LO[1:] + [math.inf]
EVIDENCE_HI_PRIOR = EVIDENCE_LO[1:] + [
    math.exp(EVIDENCE_LO_LN + (EVIDENCE_BINS - 0.5) * EVIDENCE_STEP_LN)
]
EVIDENCE_FADE_OBS = (
    4000.0  # a count's weight halves-ish after this many newer closed episodes
)
SELECT_CPU_SAMPLES = 1024  # pool selection times kept for the p99


_NOTHING: frozenset[bytes] = frozenset()


def _finite(v, lo: float, hi: float) -> bool:
    return type(v) in (int, float) and lo <= v <= hi  # NaN fails


class ReturnCurve:
    """Prior chance a chain idle `age` seconds is asked for within `horizon_s`:

        S(a) = cure + (1 - cure) * sum_k w_k Q((ln a - mu_k) / sigma_k)     (Q: normal survival)
        P(a) = (S(a) - S(a + H)) / S(a)

    S is the survival function of inter-turn gaps (fit_return_curve.py, right-censored); a
    smooth function of a, with no bucket and no threshold."""

    def __init__(
        self,
        horizon_s: float,
        cure: float,
        components: list[tuple[float, float, float]],
    ):
        self.horizon_s, self.cure = horizon_s, cure
        total = sum(w for w, _, _ in components)
        self.components = [(w / total, mu, sigma) for w, mu, sigma in components]

    @staticmethod
    def parse(params) -> "ReturnCurve | None":
        """None unless every field is valid (the live knob ignores a malformed curve)."""
        if not isinstance(params, dict):
            return None
        comps = params.get("components")
        horizon, cure = params.get("horizon_s"), params.get("cure", 0.0)
        if not (_finite(horizon, 1, 1e6) and _finite(cure, 0.0, 0.99)):
            return None
        if not (isinstance(comps, (list, tuple)) and 1 <= len(comps) <= 4):
            return None
        out = []
        for comp in comps:
            if not (isinstance(comp, (list, tuple)) and len(comp) == 3):
                return None
            w, mu, sigma = comp
            if not (
                _finite(w, 1e-9, 1e9)
                and _finite(mu, -20, 30)
                and _finite(sigma, 0.05, 10)
            ):
                return None
            out.append((float(w), float(mu), float(sigma)))
        return ReturnCurve(float(horizon), float(cure), out)

    def params(self) -> dict:
        return dict(
            horizon_s=self.horizon_s,
            cure=self.cure,
            components=[list(c) for c in self.components],
        )

    def survival(self, age: float) -> float:
        x = math.log(max(age, 1e-9))
        tail = sum(
            w * 0.5 * math.erfc((x - mu) / (sigma * math.sqrt(2)))
            for w, mu, sigma in self.components
        )
        return self.cure + (1 - self.cure) * tail

    def p(self, age: float) -> float:
        age = max(
            REUSE_MIN_AGE_S, age
        )  # touches within one request of each other are no gap
        s0 = self.survival(age)
        if s0 < 1e-300:
            return 0.0
        return min(1.0, max(0.0, (s0 - self.survival(age + self.horizon_s)) / s0))


    def grid(self) -> "PriorGrid":
        """The prior on the evidence grid, built once (a curve never changes after parse)."""
        grid = getattr(self, "_grid", None)
        if grid is None:
            grid = self._grid = PriorGrid(self)
        return grid


def ln_survival(curve: ReturnCurve, age: float) -> float:
    return math.log(max(curve.survival(age), 1e-300))


class PriorGrid:
    """What the return curve says per evidence bin: ln S at the bin start, the hazard it
    integrates over the bin (h0 = ln S(lo) - ln S(hi)), the bin's width, and h0 / width."""

    def __init__(self, curve: ReturnCurve):
        self.ln_s_lo = [ln_survival(curve, lo) for lo in EVIDENCE_LO]
        ln_s_hi = [ln_survival(curve, hi) for hi in EVIDENCE_HI_PRIOR]
        self.h0 = [max(0.0, a - b) for a, b in zip(self.ln_s_lo, ln_s_hi)]
        self.width = [hi - lo for lo, hi in zip(EVIDENCE_LO, EVIDENCE_HI_PRIOR)]
        self.rate = [h / w for h, w in zip(self.h0, self.width)]


def load_return_curve(path: str | None) -> ReturnCurve:
    """SOM_POOL_RETURN_CURVE (a fit_return_curve.py JSON), else the built-in fit."""
    if path:
        try:
            curve = ReturnCurve.parse(json.loads(Path(path).read_text()))
        except (OSError, ValueError):
            curve = None
        if curve is not None:
            return curve
    return ReturnCurve.parse(DEFAULT_RETURN_CURVE)


def load_recompute_cost() -> dict:
    cost = dict(DEFAULT_RECOMPUTE_COST)
    try:
        gpu = json.loads(
            (Path(__file__).resolve().parent / "price_default.json").read_text()
        )["gpu_ms"]
        cost = dict(token_ms=float(gpu["prefill_tokens"]), pair_ms=float(gpu["pairs"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return cost


def recompute_ms(cost: Mapping[str, float], end_token: int, tokens: float) -> float:
    """GPU-ms to prefill `tokens` tokens that end at `end_token`: a per-token term plus attention
    over everything before (pairs: sum of the positions, so a chunk deep in a long prefix costs
    more than the same chunk near the start). end_token < 0 (unknown): near the start."""
    end = float(end_token) if end_token >= 0 else tokens
    start = max(0.0, end - tokens)
    pairs = (end * end - start * start) / 2
    return cost["token_ms"] * tokens + cost["pair_ms"] * pairs


def soft_max_tenants(n_eff: float, n0: float) -> float:
    """max(N_eff, n0), smoothed: N + n0 exp(-N / n0). Strictly increasing and convex, equal to
    n0 at N = 0, and within 1% of N from N = 4.6 n0. Unlike log-sum-exp it needs no
    temperature beyond n0 and cannot overflow; it overshoots the hard max by at most 37% (at
    N = n0), which only makes floors a little smaller there."""
    return n_eff + n0 * math.exp(-n_eff / n0)


def smooth_floors(
    weight: Mapping[int, float],
    capacity: int,
    n0: float,
    no_floor: Collection[int] = (),
) -> dict[int, float]:
    """F_i = w_i C / softmax(sum w, n0), in slots (a float: no rounding). no_floor tenants: 0."""
    share = capacity / soft_max_tenants(sum(weight.values()), n0)
    return {t: 0.0 if t in no_floor else w * share for t, w in weight.items()}


def fair_log_factor(floor: float, used: float, k: float, clip: float) -> float:
    """ln of the factor on a tenant's chunk values: k x with x = (F - used) / (F + 1) soft-clipped
    to +-clip. Positive below the floor (its chunks are worth more, so they stay), negative above
    (they go first); continuous everywhere, with the +1 slot keeping F = 0 finite."""
    x = (floor - used) / (floor + 1.0)
    return k * clip * math.tanh(x / clip)


def chain_density(
    tenant: int,
    listed: list[Chunk],
    cost_ms: Callable[[Chunk], float],
    span_ms: Callable[[int, int], float] | None,
) -> dict[tuple[int, int], float]:
    """(tenant, endpoint chunk id) -> ms per slot, for one chain's chunks (tail first): each
    restore endpoint with the chunks under it down to the next endpoint (a segment)."""
    dens: dict[tuple[int, int], float] = {}
    if not listed[0].chain:  # unknown chain: one chunk, valued on its own
        dens[tenant, listed[0].id] = cost_ms(listed[0]) / max(1, listed[0].slots)
        return dens

    def segment(members: list[Chunk], below: int) -> None:
        """Price the segment `members` (endpoint first) whose next endpoint down ends at `below`."""
        if not (members and members[0].tail):
            return
        end = members[0].pos
        if span_ms is not None and 0 <= below < end:
            cost = span_ms(below, end)
        else:
            cost = sum(map(cost_ms, members))
        dens[tenant, members[0].id] = cost / max(1, sum(c.slots for c in members))

    start = 0  # chunks go tail first: an endpoint opens its segment
    for i, chunk in enumerate(listed):
        if chunk.tail:
            segment(listed[start:i], chunk.pos)
            start = i
    segment(listed[start:], 0)
    return dens


def select_victims_smooth(
    need: int,
    used: Mapping[int, int],
    batch_used: Mapping[int, int],
    capacity: int,
    floor: Mapping[int, float],
    chunks_of: Callable[[int, bool, set[int]], Iterable[Chunk]],
    chain_p: Callable[[int, list[Chunk]], float],
    cost_ms: Callable[[Chunk], float],
    partial: bool = False,
    knobs: Mapping[str, float] = SMOOTH_DEFAULTS,
    span_ms: Callable[[int, int], float] | None = None,
    plan_cache: dict[int, tuple[dict, dict]] | None = None,
    plan_builder: Callable[[int], tuple[dict, dict] | None] | None = None,
) -> list[tuple[str, Chunk, float]] | None:
    """pool_floor_mode smooth: after every chunk, the victim is the chain tail (chunks go tail
    first, so a chain never keeps blocks behind a hole) with the least

        value = P(return | chain idle age) x recompute_ms(segment) / slots(segment)   x fairness x batch

    where a segment is a restore endpoint (a chunk with a tail-group piece) with the chunks
    under it down to the next endpoint: what its loss stops a restore from reaching, over the
    slots that buy it (span_ms(a, b): GPU-ms to prefill tokens a..b of a prefix, from the
    positions; without it the sum of cost_ms over the segment's chunks). A hybrid chain's 8-slot tail chunk therefore carries the whole prefix's
    value over the whole chain's slots, not one chunk's. A chunk with no endpoint at or above
    it (stranded) is worth nothing and goes first.

    over all tenants at once; there is no tenant pick. fairness = exp(k x), rising smoothly as a
    tenant's holdings fall below its floor; batch = exp(-batch_k B / (BATCH_CAP C)) for a batch
    chunk (B: batch slots held), so batch is squeezed harder the more of it there is, with no
    cap to cross. A chunk already on disk costs nothing to lose (value 0 before the factors).
    plan_cache: tenant -> (chains, density), what a tenant's first listing of chunks yields (the
    chunk lists per chain, tail first, and each endpoint's ms per slot). The caller owns validity:
    it drops an entry whenever anything chunks_of, cost_ms or span_ms read for that tenant has
    changed. A hit skips chunks_of and the pricing; the values (chain_p) are always recomputed.
    plan_builder(tenant): on a first-listing miss, a (chains, density) built some cheaper way
    that must equal what chunks_of and chain_density would give, or None to use them.
    Returns (reason, chunk, ln value before the factors) with reason over_share (the tenant holds more than its
    floor), under_share, or batch_cap (a batch chunk while batch holds more than its share):
    labels only, nothing is decided by them. Ties go to the older chain."""
    used, batch_used = dict(used), dict(batch_used)
    plans: dict[int, dict[object, deque[Chunk]]] = {}
    prob: dict[tuple[int, object], float] = {}
    density: dict[tuple[int, int], float] = {}  # (tenant, endpoint chunk id) -> ms per slot
    heaps: dict[tuple[int, bool], list] = {}
    exhausted: set[int] = set()
    taken: set[int] = set()
    chosen: list[tuple[str, Chunk, float]] = []
    freed = 0
    batch_slots = float(sum(batch_used.values()))
    seq = 0

    def push(tenant: int, chain: object) -> None:
        nonlocal seq
        queue = plans[tenant][chain]
        while queue and not taken.isdisjoint(queue[0].members):
            queue.popleft()
        if not queue:
            del plans[tenant][chain]
            return
        tail = queue[0]
        value = (
            0.0
            if tail.on_disk
            else prob[tenant, chain] * density.get((tenant, tail.id), 0.0)
        )
        seq += 1
        age = tail.stamp if tail.chain_stamp is None else tail.chain_stamp
        heapq.heappush(
            heaps.setdefault((tenant, tail.cls == BATCH), []),
            (math.log(max(value, 1e-30)), age, seq, chain),
        )

    def listing(tenant: int, first: bool) -> tuple[dict, dict]:
        """The tenant's chunks by chain, and each endpoint's ms per slot (a cache hit on the
        first listing, when nothing is taken yet)."""
        if first and plan_cache is not None and tenant in plan_cache:
            return plan_cache[tenant]
        built = plan_builder(tenant) if first and plan_builder is not None else None
        if built is None:
            lists: dict[object, list[Chunk]] = {}
            for i, chunk in enumerate(chunks_of(tenant, False, taken)):
                lists.setdefault(chunk.chain or ("own", tenant, i), []).append(chunk)
            dens: dict[tuple[int, int], float] = {}
            for listed in lists.values():
                dens.update(chain_density(tenant, listed, cost_ms, span_ms))
            built = lists, dens
        if first and plan_cache is not None:
            plan_cache[tenant] = built
        return built

    def refill(tenant: int, first: bool = False) -> bool:
        lists, dens = listing(tenant, first)
        if not lists:
            return False
        chains = {chain: deque(listed) for chain, listed in lists.items()}
        plans[tenant] = chains
        heaps.pop((tenant, False), None)
        heaps.pop((tenant, True), None)
        density.update(dens)
        for chain, listed in lists.items():
            prob[tenant, chain] = chain_p(tenant, listed)
        for chain in list(chains):
            push(tenant, chain)
        return True

    for tenant, held in used.items():
        if held > 0 and not refill(tenant, True):
            exhausted.add(tenant)
    k, clip = knobs["fair_k"], knobs["fair_clip"]
    while freed < need:
        best = None
        for (tenant, is_batch), heap in heaps.items():
            while heap and (heap[0][3] not in plans.get(tenant, ())):
                heapq.heappop(heap)
            if not heap or tenant in exhausted:
                continue
            log_value, age, _, chain = heap[0]
            score = log_value + fair_log_factor(
                floor.get(tenant, 0.0), used[tenant], k, clip
            )
            if is_batch:
                score -= knobs["batch_k"] * batch_slots / max(1.0, BATCH_CAP * capacity)
            key = (score, age, tenant)
            if best is None or key < best[0]:
                best = key, tenant, is_batch, chain, log_value
        if best is None:
            again = [
                t
                for t in used
                if used[t] > 0 and t not in exhausted and not plans.get(t)
            ]
            if not again:
                break
            for tenant in again:
                if not refill(tenant):
                    exhausted.add(tenant)
            continue
        _, tenant, is_batch, chain, log_value = best
        heapq.heappop(heaps[(tenant, is_batch)])
        chunk = plans[tenant][chain].popleft()
        over = used[tenant] > floor.get(tenant, 0.0)
        reason = (
            "batch_cap"
            if chunk.cls == BATCH and batch_slots > BATCH_CAP * capacity
            else "over_share"
            if over
            else "under_share"
        )
        taken.update(chunk.members)
        chosen.append((reason, chunk, log_value))
        freed += chunk.slots
        used[chunk.tenant] -= chunk.slots
        if chunk.cls == BATCH:
            batch_used[chunk.tenant] = batch_used.get(chunk.tenant, 0) - chunk.slots
            batch_slots -= chunk.slots
        push(tenant, chain)
    return chosen if freed >= need or partial else None


def percentile(samples: Iterable[float], q: float) -> float:
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else 0.0


METER_BINS_S = tuple(
    float(w) for w in os.environ.get("SOM_POOL_METER_BINS_S", "1,10").split(",") if w
)


class _Bins:
    """Fixed-width time bins that decide which excess area is contested: a bin with at least one
    cross-tenant displacement makes the excess area accrued inside it contested. Only bins with
    an event can matter, so an idle stretch is skipped, not walked."""

    def __init__(self, width: float, start: float):
        self.width = width
        self.index = math.floor(start / width)
        self.contested: Counter[int] = Counter()
        self.bins: Counter[str] = Counter()  # closed bins by kind
        self._fresh()

    def _fresh(self) -> None:
        self.pending: Counter[int] = Counter()
        self.events: Counter[str] = Counter()

    def event(self, kind: str, n: int = 1) -> None:
        self.events[kind] += n

    def feed(self, a: float, b: float, excess: dict[int, int]) -> None:
        """Excess slots per tenant held constant over [a, b]; the clock is now b."""
        while True:
            end = (self.index + 1) * self.width
            if b < end:
                self._add(a, b, excess)
                return
            self._add(a, end, excess)
            self._close()
            self.index += 1
            a = end
            if b >= end + self.width:  # whole bins without an event: nothing to decide
                self.index = math.floor(b / self.width)
                a = self.index * self.width

    def _add(self, a: float, b: float, excess: dict[int, int]) -> None:
        if b > a:
            for tenant, slots in excess.items():
                self.pending[tenant] += slots * (b - a)

    def _close(self) -> None:
        ev = self.events
        if ev:
            displaced = ev["displaced"] > 0
            self.bins["with_events"] += 1
            self.bins["displaced"] += displaced
            self.bins["blocked"] += ev["blocked"] > 0
            self.bins["blocked_no_displacement"] += ev["blocked"] > 0 and not displaced
            self.bins["stored"] += ev["stored"] > 0
            self.bins["batch_cap"] += ev["batch_cap"] > 0
            if displaced:
                self.contested.update(self.pending)
        self._fresh()


class PoolMeter:
    """Owner-side monotonic integration of physical host slot-seconds per tenant (what the
    gateway cannot see from the change stream). Numbers only: tenant numbers, never content.

    area: slot-seconds of READY + WRITING slots ("allocated": writes included), by tenant, the
    unattributed tenant 0 apart. Quarantined and dead slots are in no tenant's area; their own
    counts and slot-seconds are kept. excess: the same area above F = share_floor(C, N_active),
    the pool's own floor, for active tenants only (an expired tenant's slots are idle area).
    contested: excess area inside bins that saw a cross-tenant displacement. Every change of
    occupancy, of the active set (including its expiry) and of the floor is integrated before it
    takes effect, so the totals are exact for a clock that does not jump back.
    """

    def __init__(self, index: "PoolIndex", widths: Iterable[float] = METER_BINS_S):
        self.index = index
        self.t = index.clock()
        self.area: Counter[int] = Counter()
        self.excess: Counter[int] = Counter()
        self.held_area = 0.0  # integral of READY + WRITING from the index's own counts
        self.quarantined_s = self.dead_s = 0.0
        self.bins = [_Bins(w, self.t) for w in widths]
        self.events: Counter[str] = Counter()
        self.supplied: Counter[int] = (
            Counter()
        )  # cross-tenant victims taken from a tenant
        self.supplied_over_share: Counter[int] = Counter()

    def advance(self) -> None:
        """Integrate to now. Call before anything that changes occupancy or last_seen."""
        index = self.index
        t0, t1 = self.t, index.clock()
        if t1 <= t0:
            return
        self.t = t1
        used = index.used
        self.held_area += (len(index.lru) + index.nwriting) * (t1 - t0)
        self.quarantined_s += index.n_quarantined * (t1 - t0)
        self.dead_s += index.n_dead * (t1 - t0)
        window = index.active_window_s
        expiries = sorted(
            {
                seen + window
                for seen in index.last_seen.values()
                if t0 < seen + window < t1
            }
        )
        a = t0
        for b in (*expiries, t1):
            # Active throughout (a, b): last seen within the window of the segment's end.
            active = {t for t, seen in index.last_seen.items() if seen + window >= b}
            floor = share_floor(index.slots, len(active), index.min_share_tenants)
            over = {
                t: n - floor
                for t, n in used.items()
                if t != UNATTRIBUTED and t in active and n > floor
            }
            for tenant, n in used.items():
                self.area[tenant] += n * (b - a)
            for tenant, n in over.items():
                self.excess[tenant] += n * (b - a)
            for bins in self.bins:
                bins.feed(a, b, over)
            a = b

    def event(self, kind: str, n: int = 1) -> None:
        self.advance()
        self.events[kind] += n
        for bins in self.bins:
            bins.event(kind, n)

    def displaced(self, victim: int, reason: str) -> None:
        self.event("displaced")
        self.supplied[victim] += 1
        if reason == "over_share":
            self.supplied_over_share[victim] += 1

    def export(self) -> dict:
        self.advance()
        index = self.index
        active = index._active()
        tenants = sorted(
            set(self.area) | set(self.excess) | set(self.supplied) | set(index.used)
        )
        main = self.bins[0]
        return dict(
            t=self.t,
            width=index.width,
            capacity=index.slots,
            floor=share_floor(index.slots, len(active), index.min_share_tenants),
            tenants_active=len(active),
            held_slot_seconds=self.held_area,
            quarantined_slots=index.n_quarantined,
            dead_slots=index.n_dead,
            quarantined_slot_seconds=self.quarantined_s,
            dead_slot_seconds=self.dead_s,
            events=dict(self.events),
            bins={
                str(b.width): dict(
                    b.bins, contested_slot_seconds=sum(b.contested.values())
                )
                for b in self.bins
            },
            tenants=[
                [
                    t,
                    self.area[t],
                    self.excess[t],
                    main.contested[t],
                    self.supplied[t],
                    self.supplied_over_share[t],
                    index.used[t],
                ]
                for t in tenants
            ],
            contested_by_width={
                str(b.width): [[t, v] for t, v in sorted(b.contested.items())]
                for b in self.bins[1:]
            },
        )


REUSE_EDGES_S = (5.0, 15.0, 45.0, 120.0, 360.0, 1200.0, 3600.0)  # idle-age buckets
REUSE_REMEMBER = int(os.environ.get("SOM_POOL_REUSE_REMEMBER", "200000"))  # evictions
REUSE_WINDOW_S = float(os.environ.get("SOM_POOL_REUSE_WINDOW_S", "3600"))
REUSE_MIN_AGE_S = (
    1.0  # a touch sooner after the last is the same request again, not a return
)
REUSE_MIN_TRIALS = 20  # global trials needed before p_return is anything but None
REUSE_PRIOR = 4.0  # trials a tenant's own curve is worth of the global one, as a prior
REUSE_DRAIN_MAX = (
    2048  # expired or over-capacity records dropped per call, so no RPC stalls
)
REUSE_MIN_SUPPORT = (
    20  # independent chain observations a bucket needs before it can rank
)
# The op that saw an evicted key again. A probe is counted but is not a return (ReuseHistory.probe).
REUSE_OPS = ("probe", "lease", "store")
REUSE_HALVE_AT = 2000  # a bucket's counts are halved past this, so old behavior fades


def evidence_bin(age: float) -> int:
    x = (math.log(max(age, 1.0)) - EVIDENCE_LO_LN) / EVIDENCE_STEP_LN
    return min(EVIDENCE_BINS - 1, max(0, round(x)))


class Episode:
    """One chain's stretch at risk: from its last demand until the next one (or censoring)."""

    __slots__ = ("start", "state", "evicted_at")

    def __init__(self, start: float, state: str):
        self.start, self.state = start, state
        self.evicted_at: float | None = None  # when its latest key went to the ghost ledger


class SurvivalEvidence:
    """Return evidence as survival data on independent at-risk episodes.

    One episode per (tenant, chain), from the chain's last demand to its next demand, whether the
    chain is resident or evicted (the ghost ledger keeps hashes of evicted keys, so a later demand
    is still seen). Per ln-age bin: events d (the episode ended in a demand there) and exposure E
    (seconds at risk in that bin). An episode that ends otherwise (pool reset, the ledger forgot
    the chain, trace end) is censored: its exposure counts and it never counts as a non-return.
    Resident survivors count too: an open episode contributes its exposure so far whenever the
    tables are rebuilt. Many slot hits of one request are one demand.

    The posterior is a hazard multiplier rho(a) on the fitted prior's hazard, per bin:

        pooled(a) = sum_i K(a, i) (d_i + m_pool h0_i) / sum_i K(a, i) (E0_i + m_pool h0_i)
        own(a)    = sum_i K(a, i) (d_i + m_ten rho_pool_i h0_i) / sum_i K(a, i) (E0_i + m_ten h0_i)

    with h0_i the prior's integrated hazard over bin i, E0_i the events the prior expects from the
    exposure (exposure times the prior's hazard rate), K a Gaussian kernel in ln age. A pseudo
    count of m chains is m h0_i events over m width_i seconds: the prior's own rate. rho = 1 with
    no evidence, and the pooled estimate leaves the tenant's own evidence out of its own prior.
    P(return within H | a) = 1 - exp(-(L(a + H) - L(a))) with L the cumulative of rho times the
    prior hazard, so it is the prior exactly when rho = 1 and continuous in a. A zero denominator
    (no evidence and no pseudo count) falls back to rho = 1. Counts fade by the number of closed
    episodes (EVIDENCE_FADE_OBS), exposure included."""

    def __init__(self, clock: Callable[[], float]):
        self.clock = clock
        self.open: dict[int, dict[object, Episode]] = {}
        self.events: dict[int, list[float]] = {}  # tenant -> faded events per bin
        self.exposure: dict[int, dict[str, list[float]]] = {}  # tenant -> state -> seconds
        self._inc = 1.0
        # Cumulative raw telemetry per tenant, never faded and kept across resets.
        self.stats: dict[int, dict[str, float]] = {}
        self.tables_built_at: float | None = None
        self._tables_key: object = None
        self._rho: dict[int, list[float]] = {}
        self._rho_all: list[float] | None = None
        self._p_cache: dict[tuple, Callable[[float], float]] = {}
        self._kernels: dict[float, list[list[tuple[int, float]]]] = {}
        self.rebuild_ms: deque[float] = deque(maxlen=SELECT_CPU_SAMPLES)
        self.rebuilds = 0

    def _stat(self, tenant: int) -> dict[str, float]:
        stat = self.stats.get(tenant)
        if stat is None:
            stat = self.stats[tenant] = dict.fromkeys(
                ("opened", "events", "censored", "matured_negatives", "exposure_s"), 0.0
            )
        return stat

    def reset(self) -> None:
        """A cache reset: every open episode is censored (counted, no evidence kept) and the
        learned evidence is gone with the cache it described."""
        for tenant, episodes in self.open.items():
            self._stat(tenant)["censored"] += len(episodes)
        self.open.clear()
        self.events.clear()
        self.exposure.clear()
        self._inc = 1.0
        self._invalidate()

    def _invalidate(self) -> None:
        self._tables_key = None
        self.tables_built_at = None

    # --- recording ---

    def begin(self, tenant: int, chain: object, since: float | None = None) -> Episode:
        """The chain is at risk from `since` (now) unless it already is."""
        episodes = self.open.setdefault(tenant, {})
        episode = episodes.get(chain)
        if episode is None:
            episode = episodes[chain] = Episode(
                self.clock() if since is None else since, DEFAULT_STATE
            )
            self._stat(tenant)["opened"] += 1
        return episode

    def set_state(self, tenant: int, chain: object, state: str) -> None:
        if state in STATES:
            self.begin(tenant, chain).state = state

    def state_of(self, tenant: int, chain: object) -> str:
        """The state of the chain's open episode; DEFAULT_STATE for a chain not at risk."""
        episode = self.open.get(tenant, {}).get(chain)
        return DEFAULT_STATE if episode is None else episode.state

    def retag(self, tenant: int, chain: object, state: str) -> bool:
        """set_state for a chain that is at risk already; one that is not stays untouched (a
        state update must not open an episode for blocks the pool does not hold)."""
        episode = self.open.get(tenant, {}).get(chain)
        if episode is None or state not in STATES:
            return False
        episode.state = state
        return True

    def demand(self, tenant: int, chain: object) -> None:
        """A request asked for this chain (a hit, or a miss on a key the ledger remembers). The
        first demand per REUSE_MIN_AGE_S ends the episode with an event; a chain not at risk yet
        just starts one (its previous demand was not seen, so it has no age)."""
        now = self.clock()
        episodes = self.open.setdefault(tenant, {})
        episode = episodes.get(chain)
        if episode is None:
            self.begin(tenant, chain, now)
            return
        age = now - episode.start
        if age < REUSE_MIN_AGE_S:
            return
        self._close(tenant, episode, age, True)
        episode.start, episode.evicted_at = now, None
        self._stat(tenant)["opened"] += 1

    def evicted(self, tenant: int, chain: object, idle: float, at: float) -> None:
        self.begin(tenant, chain, at - idle).evicted_at = at

    def lost(self, tenant: int, chain: object, at: float, until: float) -> None:
        """The ledger dropped the record of an eviction at `at` (its window ended at `until`, or
        its capacity ran out): when it was the chain's latest, the episode is censored."""
        episode = self.open.get(tenant, {}).get(chain)
        if episode is None or episode.evicted_at != at:
            return
        del self.open[tenant][chain]
        self._close(tenant, episode, max(0.0, until - episode.start), False)

    def _close(self, tenant: int, episode: Episode, age: float, event: bool) -> None:
        self._inc /= 1.0 - 1.0 / EVIDENCE_FADE_OBS
        if self._inc > 1e9:
            for row in self.events.values():
                row[:] = [v / self._inc for v in row]
            for rows in self.exposure.values():
                for row in rows.values():
                    row[:] = [v / self._inc for v in row]
            self._inc = 1.0
        top = evidence_bin(age)
        seconds = self.exposure.setdefault(tenant, {}).get(episode.state)
        if seconds is None:
            seconds = self.exposure[tenant][episode.state] = [0.0] * EVIDENCE_BINS
        for i in range(top + 1):
            seconds[i] += self._inc * (min(age, EVIDENCE_HI[i]) - EVIDENCE_LO[i])
        if event:
            row = self.events.get(tenant)
            if row is None:
                row = self.events[tenant] = [0.0] * EVIDENCE_BINS
            row[top] += self._inc
        stat = self._stat(tenant)
        stat["events" if event else "censored"] += 1
        stat["exposure_s"] += age
        if age >= REUSE_WINDOW_S:
            stat["matured_negatives"] += 1  # a full window at risk without a demand

    # --- tables ---

    def _open_exposure(self, now: float) -> dict[int, dict[str, list[float]]]:
        """Seconds at risk per bin of the episodes still open, per tenant and state."""
        out: dict[int, dict[str, list[float]]] = {}
        for tenant, episodes in self.open.items():
            count: dict[str, list[int]] = {}
            part: dict[str, list[float]] = {}
            for episode in episodes.values():
                age = now - episode.start
                if age <= 0:
                    continue
                top = evidence_bin(age)
                c = count.setdefault(episode.state, [0] * EVIDENCE_BINS)
                p = part.setdefault(episode.state, [0.0] * EVIDENCE_BINS)
                c[top] += 1
                p[top] += age - EVIDENCE_LO[top]
            rows = {}
            for state, c in count.items():
                row, longer = part[state], 0
                for i in range(EVIDENCE_BINS - 1, -1, -1):
                    row[i] += longer * (EVIDENCE_HI[i] - EVIDENCE_LO[i]) if longer else 0.0
                    longer += c[i]
                rows[state] = row
            if rows:
                out[tenant] = rows
        return out

    def _kernel(self, h: float) -> list[list[tuple[int, float]]]:
        kernel = self._kernels.get(h)
        if kernel is None:
            reach = max(1, math.ceil(5 * h / EVIDENCE_STEP_LN))
            kernel = []
            for j in range(EVIDENCE_BINS):
                row = []
                for i in range(max(0, j - reach), min(EVIDENCE_BINS, j + reach + 1)):
                    z = (i - j) * EVIDENCE_STEP_LN / h
                    row.append((i, math.exp(-0.5 * z * z)))
                kernel.append(row)
            self._kernels.clear()
            self._kernels[h] = kernel
        return kernel

    @staticmethod
    def _smooth(kernel, num: list[float], den: list[float]) -> list[float]:
        out = []
        for row in kernel:
            n = sum(w * num[i] for i, w in row)
            d = sum(w * den[i] for i, w in row)
            out.append(n / d if d > 1e-300 and math.isfinite(n / d) else 1.0)
        return out

    def rebuild(self, curves: Mapping[str, ReturnCurve], knobs: Mapping) -> None:
        """Rebuild every tenant's hazard multiplier (the P tables are made from it on demand)."""
        started = time.perf_counter()
        now = self.clock()
        self._p_cache.clear()
        self._rho.clear()
        self._rho_all = None
        grids = {state: curve.grid() for state, curve in curves.items()}
        base = grids[DEFAULT_STATE]
        if knobs.get("learn", True):
            kernel = self._kernel(knobs["bandwidth_log"])
            m_pool, m_own = knobs["pseudo_pool"], knobs["pseudo_tenant"]
            opened = self._open_exposure(now)
            tenants = sorted({*self.events, *self.exposure, *opened})
            d_of: dict[int, list[float]] = {}
            e_of: dict[int, list[float]] = {}  # events the prior expects from the exposure
            for t in tenants:
                d_of[t] = [v / self._inc for v in self.events.get(t, [0.0] * EVIDENCE_BINS)]
                expect = [0.0] * EVIDENCE_BINS
                for rows, scale in ((self.exposure.get(t, {}), 1 / self._inc), (opened.get(t, {}), 1.0)):
                    for state, row in rows.items():
                        rate = grids.get(state, base).rate
                        for i in range(EVIDENCE_BINS):
                            expect[i] += scale * row[i] * rate[i]
                e_of[t] = expect
            n = EVIDENCE_BINS
            D = [sum(d_of[t][i] for t in tenants) for i in range(n)]
            E = [sum(e_of[t][i] for t in tenants) for i in range(n)]
            h0 = base.h0
            self._rho_all = self._smooth(
                kernel, [D[i] + m_pool * h0[i] for i in range(n)], [E[i] + m_pool * h0[i] for i in range(n)]
            )
            for t in tenants:
                pool = self._smooth(
                    kernel,
                    [max(0.0, D[i] - d_of[t][i]) + m_pool * h0[i] for i in range(n)],
                    [max(0.0, E[i] - e_of[t][i]) + m_pool * h0[i] for i in range(n)],
                )
                self._rho[t] = self._smooth(
                    kernel,
                    [d_of[t][i] + m_own * pool[i] * h0[i] for i in range(n)],
                    [e_of[t][i] + m_own * h0[i] for i in range(n)],
                )
        self.tables_built_at = now
        self.rebuilds += 1
        self.rebuild_ms.append((time.perf_counter() - started) * 1000.0)

    def p(
        self,
        tenant: int,
        curves: Mapping[str, ReturnCurve],
        knobs: Mapping,
        state: str = DEFAULT_STATE,
    ) -> Callable[[float], float]:
        """P(return within the curve's horizon | idle age) for a tenant's chain: a table lookup
        (the tables are rebuilt at most every refresh_s, by tick or by the first read after)."""
        curve = curves.get(state) or curves[DEFAULT_STATE]
        key = (
            tuple(id(c) for _, c in sorted(curves.items())),
            knobs.get("learn", True),
            knobs["bandwidth_log"],
            knobs["pseudo_pool"],
            knobs["pseudo_tenant"],
        )
        now = self.clock()
        if (
            key != self._tables_key
            or self.tables_built_at is None
            or now - self.tables_built_at >= knobs.get("refresh_s", 0.0)
        ):
            self.rebuild(curves, knobs)
            self._tables_key = key
        cached = self._p_cache.get((tenant, id(curve)))
        if cached is not None:
            return cached
        rho = self._rho.get(tenant, self._rho_all)
        if rho is None:
            cached = curve.p  # prior only: exactly the fitted curve
        else:
            cached = self._make_p(curve, rho)
        self._p_cache[tenant, id(curve)] = cached
        return cached

    @staticmethod
    def _make_p(curve: ReturnCurve, rho: list[float]) -> Callable[[float], float]:
        grid = curve.grid()
        cumulative = [0.0]
        for r, h in zip(rho, grid.h0):
            cumulative.append(cumulative[-1] + r * h)

        def hazard_to(u: float) -> float:
            j = max(0, bisect.bisect_right(EVIDENCE_LO, u) - 1)
            return cumulative[j] + rho[j] * (grid.ln_s_lo[j] - ln_survival(curve, u))

        def p(age: float) -> float:
            age = max(REUSE_MIN_AGE_S, age)
            gap = hazard_to(age + curve.horizon_s) - hazard_to(age)
            return min(1.0, max(0.0, -math.expm1(-max(0.0, gap))))

        return p

    def export(self) -> dict:
        now = self.clock()
        tenants = {}
        for tenant in sorted({*self.stats, *self.open}):
            stat = dict(self._stat(tenant))
            stat["open"] = len(self.open.get(tenant, ()))
            tenants[str(tenant)] = stat
        samples = sorted(self.rebuild_ms)
        return dict(
            tenants=tenants,
            opportunities=sum(s["opened"] for s in self.stats.values()),
            matured_negatives=sum(s["matured_negatives"] for s in self.stats.values()),
            table_age_s=None if self.tables_built_at is None else now - self.tables_built_at,
            rebuilds=self.rebuilds,
            rebuild_ms_p99=samples[min(len(samples) - 1, int(0.99 * len(samples)))] if samples else 0.0,
        )


class ReuseHistory:
    """What eviction cost, and how often idle chunks come back. Numbers only.

    Evicted-key-seen-again (the PARK retention metric): every evicted slot's key is remembered
    (the last REUSE_REMEMBER evictions, for REUSE_WINDOW_S). The first later miss on that key is
    counted for the tenant that owned it, by the op that saw it: probe (lookup, lookup_many,
    prefetch: none of them is demand), lease, or store; cross-tenant when the tenant that caused
    the eviction was another one. Once counted (or stored again) the entry is dropped, so a slot
    is counted at most once per eviction. Tokens are chunk_tokens spread over the groups of a
    chunk. This is not proven lost work: the request may never run or may hit another copy. A
    key that is not asked for within the window was not lost.

    p_return: per tenant and idle-age bucket, [returns, trials] with a return being a hit on a
    chunk idle that long, or a lost-reuse miss of a chunk evicted at that idle age, and a trial
    also being an eviction whose key went unasked for a window. Resident chunks that were never
    asked for are not trials (they are censored), so the curve is biased up; it ranks idle ages
    against each other, which is all evict_value needs.
    """

    def __init__(self, clock: Callable[[], float], tokens_per_slot: float = 0.0):
        self.clock = clock
        self.tokens_per_slot = tokens_per_slot
        # key -> (victim tenant, evictor tenant, evicted at, idle age bucket, chain)
        # Each also ends with the idle age, which the smooth evidence bins by (ln age).
        self.evicted: OrderedDict[bytes, tuple[int, int, float, int, object, float]] = (
            OrderedDict()
        )
        # Keys of pending records a probe has seen: the record stays pending, so a probe is
        # never a return. Counted once per record in slots[tenant, "probe"]; a record that
        # expires with its key only probed adds to probe_only_expired.
        self.probed: set[bytes] = set()
        self.probe_only_expired = 0
        self.slots: Counter[tuple[int, str]] = Counter()  # (tenant, counter) -> n
        self.tokens: Counter[tuple[int, str]] = Counter()  # (tenant, op) -> tokens
        self.curve: dict[int, list[list[int]]] = {}  # tenant (-1: everyone) -> buckets
        self.capacity_drops = (
            0  # records discarded by the cap before their window ended
        )
        self.expired_negatives = (
            0  # records that outlived the window unasked: trials, no return
        )
        # Independent observations per idle-age bucket: one per chain per second, since one
        # request touching a long chain is many slot hits but one return.
        self.support = [0] * (len(REUSE_EDGES_S) + 1)
        # pool_floor_mode smooth: survival evidence on independent at-risk episodes (the slot
        # counters above stay as telemetry and for pool_floor_mode p_return).
        self.episodes = SurvivalEvidence(clock)
        self._support_seen: set[tuple[object, int]] = set()
        self._support_second = -1
        self.epoch = 0  # bumped by reset(): what was learned or pending before is gone

    def reset(self) -> None:
        """A cache reset between arms: forget pending evicted keys and the learned p_return
        curve, so an eviction of the previous arm is never billed to the next one. The
        cumulative counters stay (they are monotonic); epoch tells a reader a reset happened."""
        self.evicted.clear()
        self.probed.clear()
        self.curve.clear()
        self.episodes.reset()
        self.support = [0] * len(self.support)
        self._support_seen.clear()
        self.epoch += 1

    @staticmethod
    def bucket(age: float) -> int:
        return bisect.bisect_right(REUSE_EDGES_S, age)

    def _row(self, tenant: int) -> list[list[int]]:
        row = self.curve.get(tenant)
        if row is None:
            row = self.curve[tenant] = [[0, 0] for _ in range(len(REUSE_EDGES_S) + 1)]
        return row

    def _count(
        self,
        tenant: int,
        bucket: int,
        returned: bool,
        chain: object = None,
        age: float = 1.0,
    ) -> None:
        second = int(self.clock())
        if second != self._support_second:
            self._support_seen.clear()
            self._support_second = second
        if chain is None or (chain, bucket) not in self._support_seen:
            self.support[bucket] += 1
            self._support_seen.add((chain, bucket))
        for who in (tenant, -1):
            cell = self._row(who)[bucket]
            cell[0] += returned
            cell[1] += 1
            if cell[1] > REUSE_HALVE_AT:
                cell[0] //= 2
                cell[1] //= 2

    def hit(self, tenant: int, idle: float, chain: object = None) -> None:
        """A slot of a resident chain was used. Slot telemetry only; the chain's demand (once per
        request, whatever its slot count) is `demand`."""
        if idle >= REUSE_MIN_AGE_S:
            self._count(tenant, self.bucket(idle), True, chain, idle)

    def demand(self, tenant: int, chain: object) -> None:
        self.episodes.demand(tenant, chain)

    def evict(
        self,
        key: bytes,
        tenant: int,
        evictor: int,
        idle: float,
        chain: object = None,
    ) -> None:
        now = self.clock()
        self.slots[tenant, "evicted"] += 1
        if evictor != tenant:
            self.slots[tenant, "evicted_cross"] += 1
        self.evicted.pop(key, None)
        self.probed.discard(key)
        self.evicted[key] = (tenant, evictor, now, self.bucket(idle), chain, idle)
        if chain is not None:
            self.episodes.evicted(tenant, chain, idle, now)
        self.drain()

    def drain(self) -> None:
        """Drop expired records (each a trial that did not return) and those past the cap,
        oldest first, at most REUSE_DRAIN_MAX per call; the rest wait for the next call."""
        now = self.clock()
        for _ in range(REUSE_DRAIN_MAX):
            if not self.evicted:
                return
            oldest = next(iter(self.evicted))
            owner, _, at, bucket, chain, idle = self.evicted[oldest]
            expired = now - at > REUSE_WINDOW_S
            if len(self.evicted) <= REUSE_REMEMBER and not expired:
                return
            del self.evicted[oldest]
            if oldest in self.probed:
                self.probed.discard(oldest)
                self.probe_only_expired += expired
            if expired:
                self.expired_negatives += 1
                self._count(owner, bucket, False, chain, idle)
            else:  # the cap dropped it before its window ended: neither return nor trial
                self.capacity_drops += 1
            if chain is not None:  # the ledger lost the chain: censored, never a non-return
                self.episodes.lost(
                    owner, chain, at, min(now, at + REUSE_WINDOW_S) if expired else now
                )

    def probe(self, key: bytes) -> None:
        """A speculative lookup missed on this key. If the ledger remembers its eviction, count
        that once per record and leave the record pending: only a lease or a store (a request
        that acts on the miss) is demand and a return."""
        self.drain()
        entry = self.evicted.get(key)
        if entry is None or key in self.probed:
            return
        tenant, evictor, at, _, _, _ = entry
        if self.clock() - at > REUSE_WINDOW_S:
            return
        self.probed.add(key)
        self.slots[tenant, "probe"] += 1
        if evictor != tenant:
            self.slots[tenant, "probe_cross"] += 1
        self.tokens[tenant, "probe"] += self.tokens_per_slot

    def miss(self, key: bytes, op: str) -> None:
        self.drain()
        entry = self.evicted.pop(key, None)
        if entry is None:
            return
        tenant, evictor, at, bucket, chain, idle = entry
        probed = key in self.probed
        self.probed.discard(key)
        if self.clock() - at > REUSE_WINDOW_S:
            self.probe_only_expired += probed
            self._count(tenant, bucket, False, chain, idle)
            if chain is not None:
                self.episodes.lost(tenant, chain, at, at + REUSE_WINDOW_S)
            return
        if chain is not None:
            self.episodes.demand(tenant, chain)
        self.slots[tenant, op] += 1
        if evictor != tenant:
            self.slots[tenant, op + "_cross"] += 1
        self.tokens[tenant, op] += self.tokens_per_slot
        self._count(tenant, bucket, True, chain, idle)

    def stored(self, key: bytes) -> None:
        """The key is back in the pool, written by a request that did not look first."""
        self.miss(key, "store")

    def p_return(self, tenant: int) -> Callable[[float], float | None]:
        """The chance a chain of this tenant idle `age` seconds is asked for again."""
        everyone = self._row(-1)
        if sum(cell[1] for cell in everyone) < REUSE_MIN_TRIALS:
            return lambda age: None
        own = self.curve.get(tenant)

        def p(age: float) -> float | None:
            b = self.bucket(age)
            if self.support[b] < REUSE_MIN_SUPPORT:
                return None  # too few independent chains: no ranking, plain LRU order
            r, n = everyone[b]
            prior = (r + 0.5) / (n + 1.0)  # the global curve, smoothed
            if own is None:
                return prior
            return (own[b][0] + REUSE_PRIOR * prior) / (own[b][1] + REUSE_PRIOR)

        return p

    def p_smooth(
        self,
        tenant: int,
        prior: "ReturnCurve | Mapping[str, ReturnCurve]",
        knobs: Mapping,
        state: str = DEFAULT_STATE,
    ) -> Callable[[float], float]:
        """The chance a chain of this tenant idle `age` seconds is asked for again, smooth in age:
        the fitted prior's hazard times the evidence multiplier of SurvivalEvidence (tenant
        shrunk to the pool without the tenant, the pool to the prior). knobs learn=false: the
        prior itself."""
        curves = {DEFAULT_STATE: prior} if isinstance(prior, ReturnCurve) else prior
        return self.episodes.p(tenant, curves, knobs, state)

    def export(self) -> dict:
        self.drain()
        tenants = sorted({t for t, _ in self.slots})
        oldest = next(iter(self.evicted.values()), None)
        names = ("evicted", "evicted_cross")
        names += tuple(n for op in REUSE_OPS for n in (op, op + "_cross"))
        return dict(
            window_s=REUSE_WINDOW_S,
            ops=list(REUSE_OPS),
            reuse_epoch=self.epoch,
            remembered=len(self.evicted),
            oldest_age_s=0.0 if oldest is None else max(0.0, self.clock() - oldest[2]),
            capacity_drops=self.capacity_drops,
            expired_negatives=self.expired_negatives,
            probe_only_expired=self.probe_only_expired,
            tenants=[
                [
                    t,
                    *(self.slots[t, name] for name in names),
                    *(self.tokens[t, op] for op in REUSE_OPS),
                ]
                for t in tenants
            ],
            curve={str(t): row for t, row in self.curve.items() if t == -1},
            episodes=self.episodes.export(),
        )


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
        # Eviction decisions that cut a chain's restore boundary (see _tail_end).
        self.tail_hist = [0] * (len(TAIL_LOSS_EDGES) + 1)
        self.tail_records: deque[dict] = deque(maxlen=TAIL_LOSS_RECORDS)
        self.tail_pending: OrderedDict[bytes, list] = OrderedDict()
        self.tail_events: list[tuple[str, dict]] = []  # for the owner's log, drained by tick
        self.clock = clock
        self.pin_cap = max(0.0, pin_cap)
        # Ownership, set when a slot is allocated: tenant, class, conversation tag, end token.
        self.tenant = [UNATTRIBUTED] * n
        self.cls = [INTERACTIVE] * n
        self.conv = [0] * n
        self.pos = [-1] * n
        self.stamp = [0] * n  # recency counter value at the last publish or touch
        self.used_at = [0.0] * n  # clock time of the same
        self.born = [0] * n  # recency counter value at the publish only: the order blocks were stored in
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
        self.n_quarantined = (
            0  # slots no longer usable (quarantined) or waiting on readers (dead)
        )
        self.n_dead = 0
        self.meter = PoolMeter(self)
        self.reuse = ReuseHistory(
            clock, chunk_tokens / max(1, len(self.group_ids)) if chunk_tokens else 0.0
        )
        # Live policy (op_set_policy, from the gateway). Off keeps plain oldest-first order.
        self.evict_value = False
        self.pool_share = True  # off: plain oldest-first across tenants
        self.pool_floor_mode = "window"
        self._active_window_s: float | None = None  # None: module ACTIVE_WINDOW_S
        self._min_share_tenants: int | None = None  # None: module MIN_SHARE_TENANTS
        # pool_floor_mode smooth (set_policy: pool_return_curve, pool_recompute_cost, pool_smooth)
        self.return_curve = load_return_curve(os.environ.get("SOM_POOL_RETURN_CURVE"))
        # One prior per chain state (all the same until set per state); return_curve is the
        # DEFAULT_STATE one and what a chain of unknown state gets.
        self.state_curves = dict.fromkeys(STATES, self.return_curve)
        self.fair_by = "R"  # which of fair_R / fair_k was set last: the other is derived
        self.select_ms: deque[float] = deque(maxlen=SELECT_CPU_SAMPLES)
        self.recompute_cost = load_recompute_cost()
        self.smooth = dict(SMOOTH_DEFAULTS)
        self.last_victim_log_value: float | None = (
            None  # ln value density of the last victim
        )
        # Tenants inside the active window at the last victim choice (the victim-active metric).
        self._floor_active: set[int] = set()
        # Smooth selection caches each tenant's chunk listing (see _plan_valid): tenant_ver bumps
        # whenever a slot of the tenant changes in a way the listing reads.
        self.tenant_ver: Counter[int] = Counter()
        # _chain_cache: per chain (tenant, conversation tag), its chunk listing; a change to the
        # chain drops the entry. tenant_chains: the chains each tenant holds. linked: slots holding another piece of the same block under
        # a different tenant or chain, whose chunks they are therefore part of.
        self.tenant_chains: dict[int, set[int]] = {}
        self.linked: dict[int, set[int]] = {}
        self._group_suffix = [g.to_bytes(4, "big") for g in self.group_ids]
        self._chain_cache: dict[tuple[int, int], tuple] = {}
        self._plans: dict[int, tuple[int, int | None, tuple[dict, dict], tuple]] = {}
        self._plan_basis: tuple | None = None
        self._affected: set[tuple[int, int]] = set()
        self._affected_tenants: set[int] = set()
        self._protected: set[bytes] = set()
        self._truncated: dict[int, tuple[str, ...]] = {}
        self._chain_latest: dict[tuple[int, int, int], tuple[int, float]] = {}
        self.value_scored = 0  # victim plans ranked by value
        self.value_reordered = (
            0  # of those, plans whose order differs from plain LRU order
        )

    def refresh_evidence(self) -> None:
        """Rebuild the return-evidence tables when they are older than refresh_s (the server's
        tick calls this, so eviction normally only looks tables up)."""
        if self.pool_floor_mode == "smooth":
            self.reuse.p_smooth(UNATTRIBUTED, self.state_curves, self.smooth)

    @property
    def active_window_s(self) -> float:
        return (
            ACTIVE_WINDOW_S if self._active_window_s is None else self._active_window_s
        )

    @property
    def min_share_tenants(self) -> int:
        return (
            MIN_SHARE_TENANTS
            if self._min_share_tenants is None
            else self._min_share_tenants
        )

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

    def _dirty(self, slot: int) -> None:
        """A slot changed in a way a chunk listing reads: the listing of its tenant and of its
        chain is stale, and so is that of any slot it shares a block with (linked)."""
        tenant = self.tenant[slot]
        self.tenant_ver[tenant] += 1
        self._chain_cache.pop((tenant, self.conv[slot]), None)
        if self.linked and slot in self.linked:
            for other in self.linked[slot]:
                self.tenant_ver[self.tenant[other]] += 1
                self._chain_cache.pop((self.tenant[other], self.conv[other]), None)

    def _siblings(self, slot: int) -> list[int]:
        """Other slots holding any group (or another copy) of this slot's block."""
        stem = self.key[slot][:-4]
        return [
            other
            for suffix in self._group_suffix
            for other in self.by_key.get(stem + suffix, ())
            if other != slot
        ]

    def _link(self, slot: int) -> None:
        """Record the siblings that belong to another tenant or chain: a chunk spans them, so a
        change to either side changes both listings."""
        mine = self.tenant[slot], self.conv[slot]
        for other in self._siblings(slot):
            if (self.tenant[other], self.conv[other]) != mine:
                self.linked.setdefault(slot, set()).add(other)
                self.linked.setdefault(other, set()).add(slot)
                self.tenant_ver[self.tenant[other]] += 1
                self._chain_cache.pop((self.tenant[other], self.conv[other]), None)

    def _unlink(self, slot: int) -> None:
        for other in self.linked.pop(slot, ()):
            self.tenant_ver[self.tenant[other]] += 1
            self._chain_cache.pop((self.tenant[other], self.conv[other]), None)
            peers = self.linked[other]
            peers.discard(slot)
            if not peers:
                del self.linked[other]

    def _hash_in(self, slot: int, key: bytes) -> None:
        self.meter.advance()
        self.key[slot] = key
        self.by_key.setdefault(key, []).append(slot)
        self._dirty(slot)
        self._link(slot)
        tenant, cls = self.tenant[slot], self.cls[slot]
        self.used[tenant] += 1
        self.class_used[cls] += 1
        if cls == BATCH:
            self.batch_used[tenant] += 1

    def _hash_out(self, slot: int) -> None:
        self.meter.advance()
        key = self.key[slot]
        self._dirty(slot)
        self._unlink(slot)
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
        self._dirty(slot)
        group = self.tenant[slot], self.conv[slot]
        writing = self.writing_chain.get(group)
        if writing is not None:
            writing.discard(slot)
            if not writing:
                del self.writing_chain[group]

    def _make_ready(self, slot: int) -> None:
        self._dirty(slot)
        self.phase[slot] = READY
        self._write_over(slot)
        self.lru[slot] = None
        self.recency += 1
        self.stamp[slot] = self.recency
        self.born[slot] = self.recency
        self.used_at[slot] = self.clock()
        self.tenant_lru.setdefault(self.tenant[slot], OrderedDict())[slot] = None
        if self.conv[slot]:
            self.chains.setdefault((self.tenant[slot], self.conv[slot]), set()).add(
                slot
            )
            self.tenant_chains.setdefault(self.tenant[slot], set()).add(self.conv[slot])
        if not self.pins[slot]:
            self.nevict += 1
        self.version += 1
        if not self._ready_copy(self.key[slot], slot):
            self._emit("stored", slot, self.key[slot])

    def _retire(self, slot: int) -> None:
        """Take a READY slot out of the index. A pinned slot waits for its readers."""
        self.meter.advance()
        key = self.key[slot]
        self._dirty(slot)
        del self.lru[slot]
        tenant = self.tenant[slot]
        del self.tenant_lru[tenant][slot]
        if not self.tenant_lru[tenant]:
            del self.tenant_lru[tenant]
        if self.conv[slot]:
            chain = self.chains[(tenant, self.conv[slot])]
            chain.discard(slot)
            if not chain:
                self._chain_gone(tenant, self.conv[slot])
        self._hash_out(slot)
        self.version += 1
        if not self.quiet and not self._ready_copy(key, slot):
            self._emit("removed", slot, key)
        if self.pins[slot]:
            self.meter.advance()
            self.phase[slot] = DEAD
            self.n_dead += 1
        else:
            self.nevict -= 1
            self._free(slot)

    def _chain_gone(self, tenant: int, conv: int) -> None:
        """The last READY slot of a chain left it."""
        del self.chains[(tenant, conv)]
        mine = self.tenant_chains[tenant]
        mine.discard(conv)
        if not mine:
            del self.tenant_chains[tenant]
        self._chain_cache.pop((tenant, conv), None)

    def _pin(self, rank: int, slot: int) -> None:
        self._dirty(slot)
        if not self.pins[slot]:
            self.npinned += 1
            self.tenant_pinned[self.tenant[slot]] += 1
            if self.phase[slot] == READY:
                self.nevict -= 1
        self.pins[slot] += 1
        self.rank_pins[rank][slot] += 1

    def _unpin(self, rank: int, slot: int) -> None:
        self._dirty(slot)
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
            self.meter.advance()
            self.n_dead -= 1
            self._free(slot)
        elif self.phase[slot] == READY:
            self.nevict += 1

    def _touch(self, slot: int) -> None:
        self._dirty(slot)
        chain = (self.tenant[slot], self.conv[slot] or ~slot)
        self.reuse.hit(self.tenant[slot], self.clock() - self.used_at[slot], chain)
        self.reuse.demand(self.tenant[slot], chain)
        self.lru.move_to_end(slot)
        self.tenant_lru[self.tenant[slot]].move_to_end(slot)
        self.recency += 1
        self.stamp[slot] = self.recency
        self.used_at[slot] = self.clock()

    def _retag(self, slot: int, conv: int) -> None:
        """Make a READY slot a block of another conversation of the same tenant (a prefix
        that several conversations share belongs to whichever used it last)."""
        tenant, old = self.tenant[slot], self.conv[slot]
        self._dirty(slot)
        self._unlink(slot)
        if old:
            chain = self.chains[(tenant, old)]
            chain.discard(slot)
            if not chain:
                self._chain_gone(tenant, old)
        self.conv[slot] = conv
        self.chains.setdefault((tenant, conv), set()).add(slot)
        self.tenant_chains.setdefault(tenant, set()).add(conv)
        self._dirty(slot)
        self._link(slot)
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

    def _chunk(self, pieces: list[int], chain_stamp: int | None = None) -> Chunk:
        first = min(pieces)
        return Chunk(
            chain_stamp=chain_stamp,
            stamp=min(self.stamp[p] for p in pieces),
            id=first,
            tenant=self.tenant[first],
            cls=self.cls[first],
            chain=self.conv[first],
            pos=self.pos[first],
            slots=len(pieces),
            pieces=tuple(pieces),
            tail=not self.tail_groups
            or {int.from_bytes(self.key[p][-4:], "big") for p in pieces}
            >= set(self.group_ids),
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
        window: int = CHAIN_WINDOW,
        limit: int = 1 << 62,
    ) -> Iterable[Chunk]:
        """The tenant's evictable chunks: its oldest `window` prefix chains, each whole
        and tail first. A chain is never left with a block beyond a hole: from the tail down,
        the first block that must stay (pinned, protected, of another class than the pick
        takes, or below a write in flight) keeps every block under it as well."""
        done: set[int] = set()
        seen_chains: set[int] = set()
        yielded = scanned = total = 0
        order = list(self.tenant_lru.get(tenant, ()))
        for position, slot in enumerate(order):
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
            chain_chunks: list[Chunk] = []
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
                chain_chunks.append(self._chunk(pieces, self.stamp[slot]))
            # limit is hard: a chain that does not fit is cut (tail first, as it would go anyway).
            chain_chunks = chain_chunks[: max(0, limit - total)]
            yield from chain_chunks
            yielded += bool(chain_chunks)
            total += len(chain_chunks)
            if yielded >= window or scanned >= CHAIN_SCAN or total >= limit:
                if any(
                    s not in done and self.conv[s] not in seen_chains
                    for s in order[position + 1 :]
                ):  # chains were left unconsidered
                    why = (
                        "window"
                        if yielded >= window
                        else "scan"
                        if scanned >= CHAIN_SCAN
                        else "limit"
                    )
                    self.counts["chain_truncated_" + why] += 1
                return

    def _active(self, requester: int | None = None) -> set[int]:
        now = self.clock()
        active = {
            t
            for t, seen in self.last_seen.items()
            if now - seen <= self.active_window_s
        }
        if requester is not None:
            active.add(requester)
        return active

    def return_weights(self, requester: int | None = None) -> dict[int, float]:
        """pool_floor_mode p_return: each seen tenant's estimated chance of returning at its
        current idle age (ReuseHistory.p_return: its own curve, smoothed toward the pooled
        one), 1 for a tenant touched within REUSE_MIN_AGE_S and for the requester. Where
        ReuseHistory has too little support for that age the tenant is judged by the window:
        1 inside it, 0 outside.

        Only tenants that hold slots or have current demand (touched within REUSE_MIN_AGE_S, or
        the requester) are weighed: a tenant that holds nothing and is idle has no floor to
        protect, and would otherwise shrink everyone's floor forever."""
        now = self.clock()
        weight: dict[int, float] = {}
        if self.pool_floor_mode == "smooth":
            for tenant in {
                *self.last_seen,
                *([] if requester is None else [requester]),
            }:
                idle = max(0.0, now - self.last_seen.get(tenant, now))
                p = self.reuse.p_smooth(tenant, self.state_curves, self.smooth)(idle)
                # Expected useful resident demand: the chance of returning times whether
                # there is anything to protect (1 - exp(-slots held): 0 for none, smooth in
                # between). The requester is current demand and needs no residents.
                held = 1.0 if tenant == requester else -math.expm1(-self.used.get(tenant, 0))
                weight[tenant] = p * held
            return weight
        for tenant, seen in self.last_seen.items():
            idle = max(0.0, now - seen)
            if idle > REUSE_MIN_AGE_S and self.used.get(tenant, 0) <= 0:
                continue
            if idle <= REUSE_MIN_AGE_S:
                p = 1.0
            else:
                p = self.reuse.p_return(tenant)(idle)
                if p is None:
                    p = 1.0 if idle <= self.active_window_s else 0.0
            weight[tenant] = min(1.0, max(0.0, p))
        if requester is not None:
            weight[requester] = 1.0
        return weight

    def smooth_floors(self, requester: int | None = None) -> dict[int, float]:
        """Per-tenant floor in slots under pool_floor_mode smooth (see smooth_floors())."""
        return smooth_floors(
            self.return_weights(requester),
            self.slots,
            self.min_share_tenants,
            self.no_floor,
        )

    def _listed(
        self,
        tenant: int,
        batch_only: bool,
        taken: set[int],
        protected: set[bytes],
        writing: tuple[int, int],
    ) -> Iterable[Chunk]:
        """_chunks_of as smooth selection reads it; a first listing (nothing taken) also records
        which chain_truncated_* counters it raised, to raise them again on a cache hit."""
        names = [f"chain_truncated_{w}" for w in ("window", "scan", "limit")]
        before = [self.counts[n] for n in names]
        yield from self._chunks_of(
            tenant,
            batch_only,
            taken,
            protected,
            writing,
            EVICT_VALUE_CHAINS,
            EVICT_VALUE_CHUNKS,
        )
        if not taken:
            self._truncated[tenant] = tuple(
                n for n, b in zip(names, before) if self.counts[n] > b
            )

    def _plan_cache(
        self, protected: set[bytes], requester: int, conv: int
    ) -> dict[int, tuple[dict, dict]]:
        """The still-valid cached listings (tenant -> (chains, density)).

        Cached listings are built without a protected set. The protected keys that name a slot
        make the chains of those slots (and of any slot sharing their block) affected: a tenant
        holding one is listed afresh this call, its unaffected chains still from the chain cache,
        and is not stored. A listing also reads the cost model (a change drops all of them) and,
        for the requester, its conversation (the chain being written)."""
        basis = (tuple(sorted(self.recompute_cost.items())), self.chunk_tokens)
        if basis != self._plan_basis:
            self._plans.clear()
            self._chain_cache.clear()
            self._plan_basis = basis
        affected: set[tuple[int, int]] = set()
        for key in protected:
            for slot in self.by_key.get(key, ()):
                affected.add((self.tenant[slot], self.conv[slot]))
                for other in self.linked.get(slot, ()):
                    affected.add((self.tenant[other], self.conv[other]))
        self._affected = affected
        self._affected_tenants = {tenant for tenant, _ in affected}
        valid: dict[int, tuple[dict, dict]] = {}
        for tenant, (ver, wconv, plan, truncated) in list(self._plans.items()):
            if ver != self.tenant_ver[tenant] or wconv != (
                conv if tenant == requester else None
            ):
                del self._plans[tenant]
            elif self.used.get(tenant, 0) > 0 and tenant not in self._affected_tenants:
                valid[tenant] = plan
                for name in truncated:
                    self.counts[name] += 1
        return valid

    def _chain_entry(
        self,
        tenant: int,
        conv: int,
        protected: set[bytes],
        writing_here: bool,
        cost_ms: Callable[[Chunk], float],
        span_ms: Callable[[int, int], float],
    ) -> tuple:
        """(writing_here, chunks, density, newest used_at, oldest stamp, entangled) of one chain:
        what _chunks_of yields for it alone, tail first. entangled: a chunk of it holds a slot
        of another chain, so the chains are not independent and the tenant is listed whole.
        Cached unless the chain is affected by the protected set."""
        key = tenant, conv
        affected = key in self._affected
        entry = None if affected else self._chain_cache.get(key)
        if entry is not None and entry[0] == writing_here:
            return entry
        slots = self.chains[key]
        members = sorted(slots, key=lambda s: (-self.pos[s], self.stamp[s]))
        ceiling = self._write_ceiling(tenant, conv, key if writing_here else (0, 0))
        oldest = min(self.stamp[s] for s in slots)
        blocked = entangled = False
        done: set[int] = set()
        chunks: list[Chunk] = []
        newest = 0.0
        for member in members:
            if member in done:
                continue
            pieces = self._evictable_pieces(member, protected if affected else _NOTHING)
            if blocked or pieces is None or self.pos[member] <= ceiling:
                blocked = True
                continue
            if not done.isdisjoint(pieces):
                continue
            done.update(pieces)
            if not entangled:
                entangled = any(
                    self.conv[p] != conv or self.tenant[p] != tenant for p in pieces
                )
            chunks.append(self._chunk(pieces, oldest))
            newest = max(newest, *(self.used_at[p] for p in pieces))
        dens = chain_density(tenant, chunks, cost_ms, span_ms) if chunks else {}
        entry = writing_here, chunks, dens, newest, oldest, entangled
        if not affected:
            self._chain_cache[key] = entry
        return entry

    def _build_plan(
        self,
        tenant: int,
        requester: int,
        conv: int,
        cost_ms: Callable[[Chunk], float],
        span_ms: Callable[[int, int], float],
    ) -> tuple[dict, dict] | None:
        """The tenant's first listing from per-chain entries, with _chunks_of's window and limit
        applied across them in its order (chains by their oldest slot). None when the tenant
        holds a slot with no conversation tag or chains that share chunks: _chunks_of lists
        those whole."""
        convs = self.tenant_chains.get(tenant)
        if not convs:
            return None
        if len(self.tenant_lru.get(tenant, ())) != sum(
            len(self.chains[tenant, c]) for c in convs
        ):
            return None  # slots with no conversation tag
        entries = []
        for c in convs:
            entry = self._chain_entry(
                tenant, c, self._protected, (tenant, c) == (requester, conv), cost_ms, span_ms
            )
            if entry[5]:
                return None
            entries.append((entry[4], c, entry))
        entries.sort(key=lambda item: item[0])
        lists: dict[object, list[Chunk]] = {}
        dens: dict[tuple[int, int], float] = {}
        ver = self.tenant_ver[tenant]
        scanned = yielded = total = 0
        why = ""
        for i, (_, c, entry) in enumerate(entries):
            scanned += 1
            chunks = entry[1]
            if chunks:
                kept = chunks[: max(0, EVICT_VALUE_CHUNKS - total)]  # the limit is hard
                if kept:
                    lists[c] = kept
                    if len(kept) == len(chunks):
                        dens.update(entry[2])
                        newest = entry[3]
                    else:
                        dens.update(chain_density(tenant, kept, cost_ms, span_ms))
                        newest = max(self.used_at[p] for k in kept for p in k.members)
                    self._chain_latest[tenant, kept[0].id, len(kept)] = ver, newest
                    yielded += 1
                    total += len(kept)
            if (
                yielded >= EVICT_VALUE_CHAINS
                or scanned >= CHAIN_SCAN
                or total >= EVICT_VALUE_CHUNKS
            ):
                if i + 1 < len(entries):  # chains were left unconsidered
                    why = (
                        "window"
                        if yielded >= EVICT_VALUE_CHAINS
                        else "scan"
                        if scanned >= CHAIN_SCAN
                        else "limit"
                    )
                    self.counts["chain_truncated_" + why] += 1
                break
        self._truncated[tenant] = ("chain_truncated_" + why,) if why else ()
        return lists, dens

    def _plans_keep(
        self, plan_cache: dict[int, tuple[dict, dict]], requester: int, conv: int
    ) -> None:
        for tenant, plan in plan_cache.items():
            if tenant not in self._plans and tenant not in self._affected_tenants:
                self._plans[tenant] = (
                    self.tenant_ver[tenant],
                    conv if tenant == requester else None,
                    plan,
                    self._truncated.pop(tenant, ()),
                )

    def _log_select_timing(
        self, elapsed, plan_cache, hits, n, requester, conv, partial, chosen
    ) -> None:
        """One SOM_POOL_TIMING line: candidates are the chunks listed across tenants (cached or
        built), tenants_scanned those tenants, tenants_cached the ones answered from the cache.
        mono_ns is time.monotonic_ns() at the end, the clock of the step log's *_ns fields."""
        candidates = sum(
            len(listed) for lists, _ in plan_cache.values() for listed in lists.values()
        )
        print(
            "SOM_POOL_TIMING side=owner op=select "
            f"ms={elapsed * 1e3:.3f} slots_requested={n} "
            f"slots_chosen={0 if chosen is None else sum(c.slots for _, c, _ in chosen)} "
            f"candidates={candidates} tenants_scanned={len(plan_cache)} "
            f"tenants_cached={hits} tenants_holding={len(self.used)} "
            f"requester={requester} conv={conv} partial={int(partial)} "
            f"mode=smooth seq={self.seq} mono_ns={time.monotonic_ns()}",
            flush=True,
        )

    def _victims_smooth(
        self,
        n: int,
        protected: set[bytes],
        requester: int,
        partial: bool,
        conv: int,
    ) -> list[tuple[str, int]] | None:
        now = self.clock()
        curves: dict[tuple[int, str], Callable[[float], float]] = {}

        def chain_p(tenant: int, chunks: list[Chunk]) -> float:
            # The episode key of a chain without a conversation tag is its slot's (~slot).
            first = chunks[0]
            state = self.reuse.episodes.state_of(
                tenant, (tenant, first.chain or ~first.id)
            )
            if (tenant, state) not in curves:
                curves[tenant, state] = self.reuse.p_smooth(
                    tenant, self.state_curves, self.smooth, state
                )
            # the chain's newest touch over all its chunks (min of the chunks' ages)
            ver = self.tenant_ver[tenant]
            # (a chain's chunks, at one version, are a prefix of the same tail-first order: the
            # count says how far the request's blocked-below-a-write cut reaches)
            memo = self._chain_latest.get((tenant, first.id, len(chunks)))
            if memo is None or memo[0] != ver:
                newest = max(self.used_at[s] for c in chunks for s in c.members)
                if len(self._chain_latest) > 8 * self.slots:
                    self._chain_latest.clear()
                memo = self._chain_latest[tenant, first.id, len(chunks)] = (ver, newest)
            return curves[tenant, state](max(0.0, now - memo[1]))

        tokens = float(self.chunk_tokens or 1)
        started = time.perf_counter()
        plan_cache = self._plan_cache(protected, requester, conv)
        self._protected = protected
        hits = len(plan_cache)
        cost_ms = lambda c: recompute_ms(self.recompute_cost, c.pos, tokens)  # noqa: E731
        span_ms = lambda a, b: recompute_ms(self.recompute_cost, b, float(b - a))  # noqa: E731
        chosen = select_victims_smooth(
            n,
            self.used,
            self.batch_used,
            self.slots,
            self.smooth_floors(requester),
            lambda tenant, batch_only, taken: self._listed(
                tenant, batch_only, taken, protected, (requester, conv)
            ),
            chain_p,
            cost_ms,
            partial,
            self.smooth,
            span_ms,
            plan_cache,
            lambda tenant: self._build_plan(tenant, requester, conv, cost_ms, span_ms),
        )
        self._plans_keep(plan_cache, requester, conv)
        elapsed = time.perf_counter() - started
        self.select_ms.append(elapsed * 1000.0)
        if POOL_TIMING_SAMPLE and timing_sampled():
            self._log_select_timing(
                elapsed, plan_cache, hits, n, requester, conv, partial, chosen
            )
        if chosen is None:
            return None
        victims: list[tuple[str, int]] = []
        listed: set[int] = set()
        for reason, chunk, log_value in chosen:
            self.last_victim_log_value = log_value
            for slot in chunk.members:
                if slot not in listed:
                    listed.add(slot)
                    victims.append((reason, slot))
        return victims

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
        if self.pool_floor_mode == "smooth" and self.pool_share:
            self._floor_active = self._active(requester)
            return self._victims_smooth(n, protected, requester, partial, conv)
        oldest = {t: self.stamp[next(iter(lru))] for t, lru in self.tenant_lru.items()}

        def chunks_of(tenant: int, batch_only: bool, taken: set[int]):
            if self.evict_value and self.pool_share:
                return self._chunks_of(
                    tenant,
                    batch_only,
                    taken,
                    protected,
                    (requester, conv),
                    EVICT_VALUE_CHAINS,
                    EVICT_VALUE_CHUNKS,
                )
            return self._chunks_of(
                tenant, batch_only, taken, protected, (requester, conv)
            )

        def by_value(chunks: Iterable[Chunk]) -> list[Chunk]:
            chunks = list(chunks)
            if not chunks:
                return chunks
            now = self.clock()
            ordered = order_by_value(
                chunks,
                lambda c: now - max(self.used_at[s] for s in c.members),
                self.reuse.p_return(chunks[0].tenant),
                self.chunk_tokens,
            )
            # How often does value order differ from what plain LRU order would have done?
            self.value_scored += 1
            plain = order_chunks(chunks)
            if [c.members for c in ordered] != [c.members for c in plain]:
                self.value_reordered += 1
            return ordered

        self._floor_active = self._active(requester)
        weight = (
            self.return_weights(requester)
            if self.pool_floor_mode == "p_return"
            else None
        )
        chosen = select_victims(
            n,
            self.used,
            self.batch_used,
            {t: oldest.get(t, 0) for t in self.used},
            self.slots,
            self._floor_active,
            requester,
            chunks_of,
            partial,
            self.no_floor,
            by_value if self.evict_value and self.pool_share else order_chunks,
            self.pool_share,
            self.min_share_tenants,
            weight,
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

    # --- restore-boundary accounting (counters and records only: it decides nothing) ---

    def _restore_state(self, slots: Iterable[int]) -> tuple[int, frozenset[int], frozenset[int]] | None:
        """(usable restore boundary in tokens, endpoint positions, stranded slots) of a chain's
        READY slots, read the way the connector does (and gw_exact.host_tokens, which pool_tail_test
        checks it against). A block is a stem (the key without its group) at a position; the
        chain links stems in store order, and a different stem at a linked position is a branch
        that drops the later positions it linked before. The full-attention groups must be
        complete at every chunk from the first (no gap, not even one chunk wide: a partial block
        cannot bridge a missing aligned chunk). A chunk of the run is an endpoint when the tail
        groups are there too. A partial block (a position inside a chunk) is an endpoint when
        every group is there and its chunk is the run's next one or earlier; the newest such
        partial or the last chunk endpoint, whichever is later, is the boundary (0: none).
        Stranded slots lie above it. None when a position is unknown or chunk_tokens is not set."""
        step = self.chunk_tokens
        if not step:
            return None
        tail = sum(1 << g for g in self.tail_groups)
        full = sum(1 << g for g in self.group_ids if g not in self.tail_groups)
        masks: dict[bytes, int] = {}
        chain: dict[int, bytes] = {}
        slots = sorted(slots, key=self.born.__getitem__)
        for slot in slots:
            position, key = self.pos[slot], self.key[slot]
            if position < 0 or key is None:
                return None
            stem = key[:-4]
            masks[stem] = masks.get(stem, 0) | 1 << int.from_bytes(key[-4:], "big")
            if position == 0:
                continue
            before = chain.get(position)
            if before is not None and before != stem:
                for later in [p for p in chain if p > position]:
                    del chain[later]
            chain[position] = stem
        endpoints: set[int] = set()
        end = restorable = 0
        while full and (stem := chain.get(end + step)) is not None:
            mask = masks[stem]
            if mask & full != full:
                break
            end += step
            if mask & tail == tail:
                restorable = end
                endpoints.add(end)
        boundary = restorable
        newest = True
        for position in reversed(list(chain)) if full else ():
            if not position % step or position - position % step > end:
                continue
            mask = masks[chain[position]]
            if mask & full == full and mask & tail == tail:
                endpoints.add(position)
                if newest:
                    boundary, newest = max(position, restorable), False
        stranded = frozenset(s for s in slots if self.pos[s] > boundary)
        return boundary, frozenset(endpoints), stranded

    def _tail_begin(self, victims: list[tuple[str, int]]) -> dict | None:
        """Before a decision's victims are retired: the restore state of each chain they touch."""
        try:
            by_chain: dict[tuple[int, int], set[int]] = {}
            for _, slot in victims:
                if self.conv[slot]:
                    by_chain.setdefault((self.tenant[slot], self.conv[slot]), set()).add(slot)
            self.counts["tail_loss_chains_skipped"] += max(0, len(by_chain) - TAIL_LOSS_CHAINS)
            watch = {}
            for chain in list(by_chain)[:TAIL_LOSS_CHAINS]:
                state = self._restore_state(self.chains[chain])
                if state is None:
                    self.counts["tail_loss_unknown_layout"] += 1
                else:
                    watch[chain] = (by_chain[chain], state, {s: self.key[s] for s in by_chain[chain]})
            return watch
        except Exception:
            self.counts["tail_loss_errors"] += 1
            return None

    def _tail_end(self, watch: dict | None, victims: list[tuple[str, int]], requester: int, op: str) -> None:
        """After the victims are retired: what each touched chain lost. Counters always; a record
        for every decision that cut a boundary or stranded a slot, and one in TAIL_LOSS_SAMPLE
        of the others. Removed keys of a recorded decision are remembered to join a later
        re-store (_tail_seen)."""
        if not watch:
            return
        try:
            reason = victims[0][0] if victims else ""
            now = self.clock()
            for (tenant, conv), (gone, before, keys) in watch.items():
                after = self._restore_state(self.chains.get((tenant, conv), ()))
                if after is None:
                    self.counts["tail_loss_unknown_layout"] += 1
                    continue
                (b0, ends0, strand0), (b1, ends1, strand1) = before, after
                loss = max(0, b0 - b1)
                removed_endpoints = len(ends0 - ends1)
                created = len(strand1 - strand0)
                reclaimed = len(strand0 & gone)
                self.counts["tail_loss_decisions"] += 1
                self.counts["endpoint_removals"] += removed_endpoints
                self.counts["stranded_slots_created"] += created
                self.counts["stranded_slots_reclaimed"] += reclaimed
                if loss:
                    self.counts["tail_loss_chains"] += 1
                    self.counts["tail_loss_tokens"] += loss
                    self.tail_hist[bisect.bisect_right(TAIL_LOSS_EDGES, loss)] += 1
                    if b1 == 0:
                        self.counts["tail_loss_full_misses"] += 1
                interesting = bool(loss or created)
                if not interesting and self.counts["tail_loss_decisions"] % TAIL_LOSS_SAMPLE:
                    continue
                record = dict(
                    t=round(now, 3), tenant=tenant, conv=conv, op=op, requester=requester,
                    reason=reason, victims=len(gone), endpoints_removed=removed_endpoints,
                    boundary_before=b0, boundary_after=b1, loss=loss,
                    stranded_created=created, stranded_reclaimed=reclaimed, restored=0,
                )  # fmt: skip
                self.tail_records.append(record)
                self._tail_event("loss", record)
                if interesting:
                    for key in keys.values():
                        self.tail_pending[key] = [now, tenant, conv, record, False]
                        self.tail_pending.move_to_end(key)
                    while len(self.tail_pending) > TAIL_LOSS_PENDING:
                        self.tail_pending.popitem(last=False)
        except Exception:
            self.counts["tail_loss_errors"] += 1

    def _tail_event(self, kind: str, record: dict) -> None:
        if len(self.tail_events) < TAIL_LOSS_EVENTS:
            self.tail_events.append((kind, dict(record)))
        else:
            self.counts["tail_loss_events_dropped"] += 1

    def _tail_seen(self, key: bytes, op: str) -> None:
        """A key a recorded decision removed was asked for again. op store: it was recomputed and
        put back (restore_after_tail_loss, with the seconds since its removal). That counts
        removed keys stored again, not engine restores: whether an engine restored the
        conversation from the pool afterwards is a separate measurement (the per-attempt engine
        join). lease or probe:
        a restore the removal denied (tail_loss_missed, once per key)."""
        entry = self.tail_pending.get(key) if self.tail_pending else None
        if entry is None:
            return
        at, _, _, record, missed = entry
        age = self.clock() - at
        if age > REUSE_WINDOW_S:
            del self.tail_pending[key]
            return
        if op != "store":
            if not missed:
                entry[4] = True
                self.counts["tail_loss_missed"] += 1
                record["missed"] = record.get("missed", 0) + 1
            return
        del self.tail_pending[key]
        self.counts["restore_after_tail_loss"] += 1
        self.counts["restore_after_tail_loss_s"] += age
        record["restored"] += 1
        if record["restored"] == 1:
            record["first_restore_s"] = round(age, 3)
            self._tail_event("restore", record)

    def _evicted(self, reason: str, slot: int, requester: int) -> None:
        self.counts["evictions_taken"] += 1
        age = max(0.0, self.clock() - self.used_at[slot])
        self.evict_age_s = (
            age
            if self.evict_age_s is None
            else self.evict_age_s + EVICT_AGE_ALPHA * (age - self.evict_age_s)
        )
        self.counts["evict_" + reason] += 1
        # Active: inside the active window, the same definition under both floor modes.
        self.counts[
            "evict_victim_active"
            if self.tenant[slot] in self._floor_active
            else "evict_victim_inactive"
        ] += 1
        self.reuse.evict(
            self.key[slot],
            self.tenant[slot],
            requester,
            age,
            (self.tenant[slot], self.conv[slot] or ~slot),
        )
        if reason == "batch_cap":
            self.meter.event("batch_cap")
        if self.tenant[slot] != requester:
            self.counts["evict_cross_tenant"] += 1
            self.meter.displaced(self.tenant[slot], reason)

    # --- ops. Each takes the calling rank first. ---

    def op_lookup(self, rank, key, touch=False):
        slot = self._best(key)
        if slot < 0:
            self.reuse.probe(key)
            self._tail_seen(key, "probe")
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
        tenant, _, conv, state = self._owner_state(owner)
        self.meter.advance()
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
                self.reuse.miss(keys[len(replies)], "lease")
                self._tail_seen(keys[len(replies)], "lease")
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
        if state is not None and conv:  # after the touches: they may have restarted the episode
            self.reuse.episodes.retag(tenant, (tenant, conv), state)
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
        """(tenant, class, conversation tag) from a request's owner, [tenant, class, tag] or
        [tenant, class, tag, state]; anything malformed is the shared unattributed tenant, never
        an error."""
        return self._owner_state(owner)[:3]

    def _owner_state(self, owner) -> tuple[int, int, int, str | None]:
        """_owner plus the chain state the optional fourth element names (None: no state sent)."""
        try:
            if len(owner) in (3, 4):
                tenant, cls, conv, *rest = owner
                if (
                    all(type(v) is int for v in (tenant, cls, conv, *rest))
                    and 0 <= tenant < TENANT_MAX
                    and 0 <= cls <= BATCH
                    and 0 <= conv < 1 << 63
                    and all(0 <= v < len(STATES) for v in rest)
                ):
                    return tenant, cls, conv, STATES[rest[0]] if rest else None
        except (TypeError, ValueError):
            pass
        return UNATTRIBUTED, INTERACTIVE, 0, None

    def op_set_state(self, rank, tenant, conv, state):
        """The gateway's word on how a conversation's last response ended: state is an index into
        STATES. Applies to the chain's open episode only; returns whether one was open."""
        tenant, _, conv, name = self._owner_state([tenant, INTERACTIVE, conv, state])
        if not conv or name is None:
            return False
        return self.reuse.episodes.retag(tenant, (tenant, conv), name)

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
        tenant, cls, conv, state = self._owner_state(owner)
        self.meter.advance()
        self.last_seen[tenant] = self.clock()
        keep = set(protected) | set(keys)
        slots: list[int] = []
        evicted: list[bytes] = []
        deficit = len(keys) - len(reserved) - len(self.free)
        if deficit > 0:
            victims = self._victims(deficit, keep, tenant, partial=True, conv=conv)
            watch = self._tail_begin(victims)
            for reason, victim in victims:
                evicted.append(self.key[victim])
                self._evicted(reason, victim, tenant)
                self._retire(victim)
            self._tail_end(watch, victims, tenant, "alloc")
        for i, key in enumerate(keys):
            if reserved:
                slot = reserved.pop()
                if self.phase[slot] != RESERVED or self.writer[slot] != rank:
                    raise RuntimeError("shared pool: reserved slot is not ours")
            elif self.free:
                slot = self.free.pop()
            else:
                break
            self.reuse.stored(key)
            self._tail_seen(key, "store")
            chain = (tenant, conv or ~slot)
            self.reuse.episodes.begin(tenant, chain)
            if state is not None:
                self.reuse.episodes.set_state(tenant, chain, state)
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
        if len(slots) < len(keys):
            self.meter.event("blocked")
        return [slots, [self.gen[s] for s in slots], evicted]

    def op_publish(self, rank, items):
        """WRITING -> READY once the GPU->host copy finished. items are [slot, key, gen]."""
        for slot, key, gen in items:
            self._own_write(rank, slot, key, gen)
            self._make_ready(slot)
            self.counts["writes"] += 1
        if items:
            self.meter.event("stored", len(items))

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
        self.meter.advance()
        self.phase[slot] = QUARANTINED
        self.n_quarantined += 1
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
        self.meter.advance()
        self.last_seen[tenant] = self.clock()
        victims = self._victims(n, set(protected), tenant, conv=conv)
        if victims is None:
            self.meter.event("blocked")
            return None
        taken = []
        watch = self._tail_begin(victims)
        for reason, slot in victims:
            key = self.key[slot]
            self._evicted(reason, slot, tenant)
            self._retire(slot)
            if len(taken) < n:
                self.free.pop()  # _retire put exactly this slot last
                self.phase[slot], self.writer[slot] = RESERVED, rank
                taken.append([key, slot])
        self._tail_end(watch, victims, tenant, "evict")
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
        self.meter.advance()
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

    def op_set_policy(self, rank, policy):
        """The gateway's live knobs for the pool: evict_value (bool), pool_share (bool; off is
        plain oldest-first across tenants), pool_active_window_s (30..86400), pool_min_share_tenants
        (1..64), pool_floor_mode (window | p_return | smooth) and, for smooth, pool_return_curve
        (ReturnCurve params), pool_recompute_cost (token_ms, pair_ms) and pool_smooth (SMOOTH_RANGES
        knobs). Unknown names, wrong types and
        out-of-range values are ignored; returns what is in force."""
        if isinstance(policy, dict):
            self._apply_policy(policy)
        by_state = (
            dict(pool_return_curve_states={s: c.params() for s, c in self.state_curves.items()})
            if any(c is not self.return_curve for c in self.state_curves.values())
            else {}
        )
        return dict(
            evict_value=self.evict_value,
            pool_share=self.pool_share,
            pool_active_window_s=self.active_window_s,
            pool_min_share_tenants=self.min_share_tenants,
            pool_floor_mode=self.pool_floor_mode,
            pool_return_curve=self.return_curve.params(),
            pool_recompute_cost=dict(self.recompute_cost),
            pool_smooth=dict(self.smooth),
            **by_state,
        )

    def _apply_policy(self, policy: dict) -> None:
        self.meter.advance()  # integrate with the old window and floor first
        if type(policy.get("evict_value")) is bool:
            self.evict_value = policy["evict_value"]
        if type(policy.get("pool_share")) is bool:
            self.pool_share = policy["pool_share"]
        window = policy.get("pool_active_window_s")
        if type(window) in (int, float) and 30 <= window <= 86400:  # NaN fails
            self._active_window_s = float(window)
        tenants = policy.get("pool_min_share_tenants")
        if type(tenants) is int and 1 <= tenants <= 64:
            self._min_share_tenants = tenants
        if policy.get("pool_floor_mode") in FLOOR_MODES:
            self.pool_floor_mode = policy["pool_floor_mode"]
        raw_curve = policy.get("pool_return_curve")
        if isinstance(raw_curve, dict) and set(raw_curve) & set(STATES):
            for state, params in raw_curve.items():  # a prior curve per chain state
                curve = ReturnCurve.parse(params) if state in STATES else None
                if curve is not None:
                    self.state_curves[state] = curve
            self.return_curve = self.state_curves[DEFAULT_STATE]
        else:
            curve = ReturnCurve.parse(raw_curve)
            if curve is not None:
                self.return_curve = curve
                self.state_curves = dict.fromkeys(STATES, curve)
        cost = policy.get("pool_recompute_cost")
        if isinstance(cost, dict):
            for name in self.recompute_cost:
                if _finite(cost.get(name), 0.0, 1e6):
                    self.recompute_cost[name] = float(cost[name])
        smooth = policy.get("pool_smooth")
        if isinstance(smooth, dict):
            for name, (lo, hi) in SMOOTH_RANGES.items():
                if name not in ("fair_R", "fair_k") and _finite(smooth.get(name), lo, hi):
                    self.smooth[name] = float(smooth[name])
            if type(smooth.get("learn")) is bool:
                self.smooth["learn"] = smooth["learn"]
            if _finite(smooth.get("fair_R"), *SMOOTH_RANGES["fair_R"]):  # R wins over k
                self.smooth["fair_R"], self.fair_by = float(smooth["fair_R"]), "R"
            elif _finite(smooth.get("fair_k"), *SMOOTH_RANGES["fair_k"]):
                self.smooth["fair_k"], self.fair_by = float(smooth["fair_k"]), "k"
            clip = self.smooth["fair_clip"]
            if self.fair_by == "R":
                self.smooth["fair_k"] = fair_k_from_R(self.smooth["fair_R"], clip)
            else:
                self.smooth["fair_R"] = fair_R_from_k(self.smooth["fair_k"], clip)

    def op_reset(self, rank, drop_ready):
        """Forget what this rank holds: pins, reservations, unpublished writes.

        drop_ready also retires the READY blocks this rank wrote (a cache reset). That is the
        arm boundary for the reuse history too (pending evicted keys, learned p_return); a
        rank that only reconnects (no drop_ready) leaves it alone.
        """
        if drop_ready:
            self.reuse.reset()
            self.tail_pending.clear()
            self.meter.advance()  # integrate the old arm's activity before forgetting it
            self.last_seen.clear()  # owners of a previous arm must not shrink the next one's floor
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

    def op_meter(self, rank):
        """Cumulative per-tenant slot-seconds (see PoolMeter). Read-only; tenant numbers only."""
        fairness = self.fairness()
        return dict(
            self.meter.export(),
            reuse=self.reuse.export(),
            evict_value=self.evict_value,
            pool_share=self.pool_share,
            pool_floor_mode=self.pool_floor_mode,
            # `floor` / `tenants_active` above are the METER's: window-based, they define the
            # excess counters. The floor eviction actually uses is eviction_floor (slots), from
            # eviction_n_active tenants, and follows pool_floor_mode.
            meter_floor_basis="window",
            eviction_floor=fairness["pool_floor_slots"],
            eviction_n_active=fairness["pool_n_active"],
            floor_p_return={
                str(t): w for t, w in self.return_weights().items() if t != UNATTRIBUTED
            },
            evict_value_scored=self.value_scored,
            evict_value_reordered=self.value_reordered,
            floor_smooth_slots={
                str(t): round(f, 3)
                for t, f in self.smooth_floors().items()
                if t != UNATTRIBUTED
            }
            if self.pool_floor_mode == "smooth"
            else {},
            floor_weights=(
                {str(t): w for t, w in self.return_weights().items() if t != UNATTRIBUTED}
                if self.pool_floor_mode == "smooth"
                else {}
            ),
            pool_select_ms_p99=percentile(self.select_ms, 0.99),
            pool_select_calls=len(self.select_ms),
            chain_truncated={
                k[len("chain_truncated_") :]: v
                for k, v in self.counts.items()
                if k.startswith("chain_truncated_")
            },
            evict_victim_log_value=self.last_victim_log_value,
            evictions_by_reason={
                k[len("evict_") :]: v
                for k, v in self.counts.items()
                if k.startswith("evict_") and k in EVICT_REASON_COUNTS
            },
        )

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
                self.n_quarantined += 1
                self.held[rank].append(slot)
                self.counts["quarantined"] += 1

    def release_held(self, rank: int) -> int:
        slots, self.held[rank] = self.held[rank], []
        self.meter.advance()
        self.n_quarantined -= len(slots)
        for slot in slots:
            self._free(slot)
        return len(slots)

    def fairness(self) -> dict[str, int]:
        """Who holds what, without naming anyone: counts of tenants, not tenants."""
        active = self._active()
        floor = share_floor(self.slots, len(active), self.min_share_tenants)
        n_eff, floor_eff = float(len(active)), float(floor)
        if self.pool_floor_mode == "p_return":  # the floor eviction is using
            n_eff = sum(self.return_weights().values())
            floor_eff = max(1.0, self.slots / max(n_eff, self.min_share_tenants))
        elif (
            self.pool_floor_mode == "smooth"
        ):  # a tenant's own floor is its weight x this
            n_eff = sum(self.return_weights().values())
            floor_eff = self.slots / soft_max_tenants(n_eff, self.min_share_tenants)
        held = [self.used[t] for t in active if t in self.used]
        return dict(
            tenants=len(self.used),
            tenants_active=len(active),
            tenants_over_share=sum(1 for n in held if n > floor),
            share_floor_slots=floor,
            pool_n_active=n_eff,
            pool_floor_slots=floor_eff,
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
            tail_loss_hist=list(self.tail_hist),
            tail_loss_edges=list(TAIL_LOSS_EDGES),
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
        assert self.n_quarantined == phase.count(QUARANTINED)
        assert self.n_dead == phase.count(DEAD)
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
        self.index.refresh_evidence()
        events, self.index.tail_events = self.index.tail_events, []
        for kind, record in events:
            print(f"SOM_POOL_TAIL{kind.upper()} {json.dumps(record, separators=(',', ':'))}", flush=True)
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
        if link.role == "observer" and name not in ("residency", "counts", "meter"):
            raise RuntimeError("observers are read-only")
        if name == "counts":
            return self._counts()
        if name == "meter":
            return dict(self.index.op_meter(link.rank), epoch=self.epoch)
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


# SOM_POOL_TIMING_SAMPLE=<fraction>: log that share of owner victim selections and client
# evict/alloc calls whatever their duration (SOM_POOL_TIMING lines), so latency below the slow
# threshold shows too. 0 (default): off, and the hot paths pay one float test.
POOL_TIMING_SAMPLE = float(os.environ.get("SOM_POOL_TIMING_SAMPLE") or 0)
# (rank, epoch, it) of the scheduler step now being built, set by the scheduler while sampling is
# on; `it` is the step_log row the step's calls belong to (when it schedules any token).
timing_step: tuple[int, int, int] | None = None


def timing_sampled(fraction: float | None = None) -> bool:
    fraction = POOL_TIMING_SAMPLE if fraction is None else fraction
    return fraction > 0 and (fraction >= 1 or random.random() < fraction)


SLOW_CALL_S = 0.05  # a call slower than this is counted and named (PoolClient.call)
SLOW_PRINT_S = 1.0  # at most one SOM_POOL_SLOW line per this many seconds
LATENCY_BASE_S = 16e-6
LATENCY_BUCKETS = 24  # base * 2**i up to about two minutes


class CallLatency:
    """Count, total, max and power-of-two buckets of one op's call times."""

    __slots__ = ("n", "total", "max", "buckets")

    def __init__(self):
        self.n = 0
        self.total = self.max = 0.0
        self.buckets = [0] * LATENCY_BUCKETS

    def add(self, seconds: float) -> None:
        self.n += 1
        self.total += seconds
        self.max = max(self.max, seconds)
        index = (
            0
            if seconds <= LATENCY_BASE_S
            else min(LATENCY_BUCKETS - 1, math.ceil(math.log2(seconds / LATENCY_BASE_S)))
        )
        self.buckets[index] += 1

    def quantile(self, q: float) -> float:
        """The upper edge of the bucket holding the q-th call, at most the max."""
        rank = max(1, math.ceil(q * self.n))
        seen = 0
        for index, count in enumerate(self.buckets):
            seen += count
            if seen >= rank:
                return min(LATENCY_BASE_S * 2.0**index, self.max)
        return self.max

    def summary(self) -> dict:
        ms = 1e3
        return dict(
            n=self.n,
            p50_ms=round(self.quantile(0.5) * ms, 3),
            p99_ms=round(self.quantile(0.99) * ms, 3),
            max_ms=round(self.max * ms, 3),
        )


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
        self.clock = time.monotonic
        # Call time by op name (a batch is its ops joined with "+"), since the last
        # take_latency(); slow calls (over SLOW_CALL_S) are counted since the start.
        self.latency: dict[str, CallLatency] = {}
        self.slow_calls = 0
        self.slow_recent: list[list] = []  # [op, ms], the last few
        self._slow_printed = -SLOW_PRINT_S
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
        started = self.clock()
        try:
            self.sock.sendall(FRAME.pack(len(body)) + body)
            reply = self._frame()
        except OSError:
            reply = None
        if reply is None:
            self.lost = True
            raise OwnerLost("shared pool owner closed the connection")
        self._time_call(ops, started)
        if POOL_TIMING_SAMPLE and timing_sampled():
            self._log_call_timing(ops, started)
        results, self.free_slots, self.evictable_slots = reply
        self.calls += 1
        for result in results:
            if isinstance(result, dict) and "err" in result:
                raise RuntimeError("shared pool owner: " + result["err"])
        return results

    def _time_call(self, ops, started: float) -> None:
        now = self.clock()
        elapsed = now - started
        name = "+".join(str(op[0]) for op in ops)
        stats = self.latency.get(name)
        if stats is None:
            stats = self.latency[name] = CallLatency()
        stats.add(elapsed)
        if elapsed > SLOW_CALL_S:
            self.slow_calls += 1
            self.slow_recent = [
                *self.slow_recent[-15:],
                [name, round(elapsed * 1e3, 1)],
            ]
            if now - self._slow_printed >= SLOW_PRINT_S:
                self._slow_printed = now
                print(
                    f"SOM_POOL_SLOW op={name} ms={elapsed * 1e3:.1f} "
                    f"rank={self.rank} slow_calls={self.slow_calls}",
                    flush=True,
                )

    def _log_call_timing(self, ops, started: float) -> None:
        """A sampled evict/alloc call: ms is the whole round trip (send, owner, reply). tenant and
        conv are the request's owner tag; rank/epoch/it name the scheduler step (timing_step);
        mono_ns is the end of the call on the step log's clock."""
        for op in ops:
            name = str(op[0])
            if name not in ("evict", "alloc"):
                continue
            wanted = op[1] if name == "evict" else len(op[1])
            owner = op[3] if name == "evict" else op[4]
            tenant, conv = (
                (owner[0], owner[2])
                if isinstance(owner, (list, tuple)) and len(owner) >= 3
                else (-1, -1)
            )
            step = timing_step or (self.rank, -1, -1)
            print(
                f"SOM_POOL_TIMING side=client op={name} batch={'+'.join(str(o[0]) for o in ops)} "
                f"ms={(self.clock() - started) * 1e3:.3f} "
                f"wanted={wanted} tenant={tenant} conv={conv} "
                f"rank={step[0]} epoch={step[1]} it={step[2]} "
                f"mono_ns={time.monotonic_ns()}",
                flush=True,
            )

    def take_latency(self) -> dict[str, dict]:
        """Per-op n, p50_ms, p99_ms, max_ms since the last call; starts a new window."""
        report = {name: stats.summary() for name, stats in self.latency.items()}
        self.latency = {}
        return report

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
