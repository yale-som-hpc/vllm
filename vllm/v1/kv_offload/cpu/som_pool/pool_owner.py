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
read-only residency snapshot for a future KV-event router.

Frames are a 4-byte big-endian length and a msgpack body. A request is a list of ops
[name, *args]; the reply is [results, free_slots, evictable_slots]. A result is the
op's value, or {"err": text}. The owner is not restartable: its index is its only copy,
so a second `serve` on the same directory refuses and a client never reconnects.
"""

import ctypes
import mmap
import os
import platform
import selectors
import signal
import socket
import struct
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

import msgspec

FREE, WRITING, READY, DEAD, RESERVED, QUARANTINED = range(6)
MISSING = -1
KEY_MAX = 64
FRAME = struct.Struct(">I")
MAX_FRAME = 1 << 28
TICK_S = 0.5
OBSERVER = -1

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


class PoolIndex:
    """The block index. Single-threaded; the server calls it, nothing else does."""

    def __init__(self, region_bytes: int, width: int, layout: bytes, groups: int):
        self.slots = region_bytes // width
        if self.slots < 1 or width <= 0:
            raise ValueError("shared pool region smaller than one chunk")
        self.width, self.layout, self.groups = width, layout, groups
        n = self.slots
        self.phase = [FREE] * n
        self.key: list[bytes | None] = [None] * n
        self.writer = [-1] * n
        self.gen = [0] * n
        self.pins = [0] * n
        self.rank_pins: dict[int, Counter[int]] = {0: Counter(), 1: Counter()}
        self.by_key: dict[bytes, list[int]] = {}
        self.free = list(range(n - 1, -1, -1))
        self.lru: OrderedDict[int, None] = OrderedDict()  # oldest first
        self.nevict = 0
        self.nwriting = 0
        self.version = 0  # bumps on every change to the set of READY keys
        # WRITING slots of ranks whose engine died, by rank, held until the worker exits.
        self.held: dict[int, list[int]] = {0: [], 1: []}
        self.counts: Counter[str] = Counter()

    # --- primitives ---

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

    def _hash_out(self, slot: int) -> None:
        key = self.key[slot]
        copies = self.by_key[key]
        copies.remove(slot)
        if not copies:
            del self.by_key[key]
        self.key[slot] = None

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

    def _make_ready(self, slot: int) -> None:
        self.phase[slot] = READY
        self.nwriting -= 1
        self.lru[slot] = None
        if not self.pins[slot]:
            self.nevict += 1
        self.version += 1

    def _retire(self, slot: int) -> None:
        """Take a READY slot out of the index. A pinned slot waits for its readers."""
        del self.lru[slot]
        self._hash_out(slot)
        self.version += 1
        if self.pins[slot]:
            self.phase[slot] = DEAD
        else:
            self.nevict -= 1
            self._free(slot)

    def _pin(self, rank: int, slot: int) -> None:
        if self.phase[slot] == READY and not self.pins[slot]:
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
        if self.phase[slot] == DEAD:
            self._free(slot)
        elif self.phase[slot] == READY:
            self.nevict += 1

    def _touch(self, slot: int) -> None:
        self.lru.move_to_end(slot)

    def _own_write(self, rank: int, slot: int, key: bytes, gen: int) -> None:
        self._check(slot, key, gen)
        if self.phase[slot] != WRITING or self.writer[slot] != rank:
            raise RuntimeError("shared pool: slot is not a write this rank owns")

    def _pieces(self, slot: int) -> list[int] | None:
        """READY slots of the same block hash, the given one first; None if it is not READY."""
        if self.phase[slot] != READY:
            return None
        stem = self.key[slot][:-4]
        pieces = [slot]
        for group in range(self.groups):
            sibling = self._best(stem + group.to_bytes(4, "big"))
            if sibling >= 0 and sibling != slot and self.phase[sibling] == READY:
                pieces.append(sibling)
        return pieces

    def _victims(self, n: int, protected: set[bytes]) -> list[int] | None:
        """At least n slots of whole prefix chunks, oldest first; None if not available."""
        chosen: list[int] = []
        seen: set[int] = set()
        for slot in self.lru:
            if len(chosen) >= n:
                break
            if slot in seen:
                continue
            pieces = self._pieces(slot)
            if pieces is None:
                continue
            if any(self.pins[s] or self.key[s] in protected for s in pieces):
                continue
            chosen.extend(pieces)
            seen.update(pieces)
        return chosen if len(chosen) >= n else None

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

    def op_lease(self, rank, key):
        """Look up key and, if a READY copy exists, pin it for this rank and make it MRU."""
        slot = self._best(key)
        if slot < 0:
            return [MISSING, -1, 0, -1]
        if self.phase[slot] == READY:
            self._pin(rank, slot)
            self._touch(slot)
        return [self.phase[slot], slot, self.gen[slot], self.writer[slot]]

    def op_alloc(self, rank, keys, reserved, protected):
        """A WRITING slot per key, invisible to lookup. Returns [slots, gens, evicted keys].

        Slots reserved for this rank go first, then free slots, then whole LRU chunks
        (never one holding a key of this call or in protected). Fewer slots than keys
        come back only when everything left is pinned or being written.
        """
        keep = set(protected) | set(keys)
        slots: list[int] = []
        evicted: list[bytes] = []
        for key in keys:
            if not 0 < len(key) <= KEY_MAX:
                raise ValueError("bad pool key")
            if reserved:
                slot = reserved.pop()
                if self.phase[slot] != RESERVED or self.writer[slot] != rank:
                    raise RuntimeError("shared pool: reserved slot is not ours")
            else:
                if not self.free:
                    victims = self._victims(1, keep)
                    if victims is None:
                        break
                    for victim in victims:
                        evicted.append(self.key[victim])
                        self._retire(victim)
                        self.counts["evictions_taken"] += 1
                slot = self.free.pop()
            self.phase[slot], self.pins[slot], self.writer[slot] = WRITING, 0, rank
            self.gen[slot] += 1
            self._hash_in(slot, key)
            self.nwriting += 1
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
        self.nwriting -= 1
        self._free(slot)

    def op_quarantine(self, rank, slot, key, gen):
        """Hide a write a failed copy may still land on; the slot is never reused."""
        self._own_write(rank, slot, key, gen)
        self._hash_out(slot)
        self.nwriting -= 1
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

    def op_evict(self, rank, n, protected):
        """Take at least n LRU slots for this rank, whole prefix chunks at a time.

        All or nothing. The first n slots wait as RESERVED for this rank's next
        alloc, so the peer cannot take them in between; the rest are freed.
        Returns [[key, slot], ...] for the reserved ones, or None.
        """
        if n <= 0:
            return []
        victims = self._victims(n, set(protected))
        if victims is None:
            return None
        taken = []
        for slot in victims:
            key = self.key[slot]
            self._retire(slot)
            self.counts["evictions_taken"] += 1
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

    def op_touch(self, rank, keys):
        """Make keys' READY copies most recent, in order: the last key ends MRU."""
        for key in keys:
            slot = self._best(key)
            if slot >= 0 and self.phase[slot] == READY:
                self._touch(slot)

    def op_reset(self, rank, drop_ready):
        """Forget what this rank holds: pins, reservations, unpublished writes.

        drop_ready also retires the READY blocks this rank wrote (a cache reset).
        """
        for slot in list(self.rank_pins[rank]):
            self._unpin_all(rank, slot)
        for slot in range(self.slots):
            if self.writer[slot] != rank:
                continue
            if self.phase[slot] == RESERVED:
                self._free(slot)
            elif self.phase[slot] == WRITING:
                self._hash_out(slot)
                self.nwriting -= 1
                self._free(slot)
            elif drop_ready and self.phase[slot] == READY:
                self._retire(slot)

    def op_release_pins(self, rank):
        """Drop every pin and reservation of this rank. Its writes stay (see drop_rank)."""
        for slot in list(self.rank_pins[rank]):
            self._unpin_all(rank, slot)
        for slot in range(self.slots):
            if self.phase[slot] == RESERVED and self.writer[slot] == rank:
                self._free(slot)

    def _unpin_all(self, rank: int, slot: int) -> None:
        for _ in range(self.rank_pins[rank][slot]):
            self._unpin(rank, slot)

    def op_counts(self, rank):
        return self.snapshot()

    def op_residency(self, rank, limit=1 << 20):
        """READY blocks, oldest first, with the rank that wrote each: [version, [[key, writer]...]]."""
        blocks = [[self.key[s], self.writer[s]] for s in list(self.lru)[:limit]]
        return [self.version, blocks]

    # --- not ops ---

    def drop_rank(self, rank: int) -> None:
        """The rank's scheduler is gone: release its pins, hold its writes for its worker."""
        self.op_release_pins(rank)
        for slot in range(self.slots):
            if self.writer[slot] == rank and self.phase[slot] == WRITING:
                self._hash_out(slot)
                self.nwriting -= 1
                self.phase[slot] = QUARANTINED
                self.held[rank].append(slot)
                self.counts["quarantined"] += 1

    def release_held(self, rank: int) -> int:
        slots, self.held[rank] = self.held[rank], []
        for slot in slots:
            self._free(slot)
        return len(slots)

    def snapshot(self) -> dict[str, int]:
        return dict(
            self.counts,
            resident_bytes=len(self.lru) * self.width,
            capacity_bytes=self.slots * self.width,
            free_slots=len(self.free),
            evictable_slots=self.nevict,
            pending=self.nwriting,
            pinned_slots=sum(1 for p in self.pins if p),
            width=self.width,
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


class _Link:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buffer = bytearray()
        self.rank: int | None = None  # None until attached
        self.role = ""


class Server:
    """The owner's event loop."""

    def __init__(self, directory: Path, sock_path: str, alive=pid_alive):
        self.directory = Path(directory)
        self.region = self.directory / "region"
        self.sock_path = sock_path
        self.alive = alive
        self.index: PoolIndex | None = None
        self.workers: dict[int, set[int]] = {0: set(), 1: set()}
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
        old = os.umask(0o177)
        try:
            self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.listener.bind(self.sock_path)
        finally:
            os.umask(old)
        self.listener.listen(8)
        self.sel.register(self.listener, selectors.EVENT_READ, "listen")
        self.sel.register(self.wake_r, selectors.EVENT_READ, "wake")

    def stop(self) -> None:
        self.stopping = True
        try:
            self.wake_w.send(b"x")
        except OSError:
            pass

    def serve_forever(self) -> None:
        while not self.stopping:
            for event, _ in self.sel.select(TICK_S):
                tag = event.data
                if tag == "listen":
                    self._accept()
                elif tag == "wake":
                    self.wake_r.recv(64)
                else:
                    self._readable(tag)
            self.tick()
        for link in list(self.links.values()):
            self._close(link)
        self.listener.close()
        try:
            os.unlink(self.sock_path)
        except OSError:
            pass

    def tick(self) -> None:
        """Free the writes of a dead rank once its worker processes are gone."""
        if self.index is None:
            return
        for rank in (0, 1):
            if self.index.held[rank] and self._worker_gone(rank):
                freed = self.index.release_held(rank)
                print(
                    f"SOM_POOL_OWNER released {freed} quarantined slots of rank {rank}",
                    flush=True,
                )

    def _worker_gone(self, rank: int) -> bool:
        pids = self.workers[rank]
        return bool(pids) and not any(self.alive(pid) for pid in pids)

    def _accept(self) -> None:
        sock, _ = self.listener.accept()
        link = _Link(sock)
        self.links[sock.fileno()] = link
        self.sel.register(sock, selectors.EVENT_READ, link)

    def _readable(self, link: _Link) -> None:
        try:
            data = link.sock.recv(1 << 20)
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
                link.sock.sendall(FRAME.pack(len(reply)) + reply)
            except OSError:
                self._close(link)
                return

    def _close(self, link: _Link) -> None:
        if self.links.pop(link.sock.fileno(), None) is None:
            return
        self.sel.unregister(link.sock)
        link.sock.close()
        if link.role == "sched" and self.index is not None:
            self.index.drop_rank(link.rank)
            self.attached[link.rank] = False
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
        return _encode(
            [results, len(index.free) if index else 0, index.nevict if index else 0]
        )

    def _op(self, link: _Link, name: str, args: list):
        if name == "attach":
            return self._attach(link, *args)
        if link.role == "":
            raise RuntimeError("attach first")
        if link.role == "worker":
            raise RuntimeError("workers do not use the index")
        if self.index is None:
            if name == "residency":
                return [0, []]
            raise RuntimeError("index not initialized")
        if link.role == "observer" and name not in ("residency", "counts"):
            raise RuntimeError("observers are read-only")
        return getattr(self.index, "op_" + name)(link.rank, *args)

    def _attach(self, link: _Link, role, rank, width=0, layout=b"", groups=1, pid=0):
        if link.role:
            raise RuntimeError("already attached")
        if role == "observer":
            link.role, link.rank = role, OBSERVER
            return dict(epoch=self.epoch)
        if rank not in (0, 1):
            raise ValueError("invalid rank")
        if role == "worker":
            self.workers[rank].add(int(pid))
            link.role, link.rank = role, rank
            return dict(epoch=self.epoch, prefaulted=self.prefaulted)
        if role != "sched":
            raise ValueError("invalid role")
        if self.attached[rank]:
            raise RuntimeError("a scheduler is already attached for this rank")
        if self.index is None:
            self.index = PoolIndex(self.region.stat().st_size, width, layout, groups)
        elif (width, layout, groups) != (
            self.index.width,
            self.index.layout,
            self.index.groups,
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
    ):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(sock_path)
        self.rank, self.role = rank, role
        self.lost = False
        self.free_slots = self.evictable_slots = 0
        self.calls = 0
        (self.info,) = self.call(["attach", role, rank, width, layout, groups, pid])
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
