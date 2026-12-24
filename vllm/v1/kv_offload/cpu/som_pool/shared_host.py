"""Node-wide KV host tier: one tmpfs region and one block index shared by both ranks.

Two independent engine processes map the same region file. A fixed-size index in a
second mmap'd file maps block key -> slot, with a global LRU, per-slot read pins and
a free list. Every index operation holds an flock on a lock file (plus a thread mutex,
because flock locks belong to the open file, not the thread). Operations are a few
microseconds; the multi-megabyte block copies run outside the lock.

Slot life: FREE -> WRITING (hashed, not in LRU, invisible to restore) -> READY (in LRU,
readable, evictable only at pins == 0) -> FREE. A slot removed while pinned becomes DEAD
and is freed by its last reader.

The primary-tier pool (SOM_SHARED_PRIMARY=1) does not use this index: its index is owned
by one process (pool_owner.py). Only layout_parts, fingerprint, shared_dir and create are
shared with it. Slot s lives at region offset s * width.
"""

import fcntl
import hashlib
import json
import mmap
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from zlib import crc32

import numpy as np

from vllm.v1.kv_offload.cpu.som_pool.spill_store import PageState

MAGIC = 0x534F4D5348415245  # "SOMSHARE"
VERSION = 1
KEY_MAX = 64
DIGEST = 32
HEADER = 4096
FINGERPRINT_AT = 128

FREE, WRITING, READY, DEAD, RESERVED, QUARANTINED = range(6)
MISSING = -1
# A peer that holds the index lock this long is hung or died mid-operation: fail loudly.
LOCK_TIMEOUT_S = 30.0

# Header int64 fields.
H_MAGIC, H_VERSION, H_SLOTS, H_WIDTH, H_BUCKETS = range(5)
H_FREE, H_MRU, H_LRU, H_READY, H_WRITING = range(5, 10)
H_NFREE, H_NEVICT = 10, 11  # free slots; READY slots with no pins (evictable)


def fingerprint(parts: dict) -> bytes:
    """Digest of everything that must match for two ranks to exchange KV bytes."""
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    ).digest()


def shared_dir() -> Path:
    """The job's shared-memory directory (created at job start), checked before use.

    Fork change: the parent (SOM_SHARED_PARENT, default /dev/shm) and the job id
    (SOM_JOB_ID, default SLURM_JOB_ID) were hard-coded to the Slurm job layout.
    """
    root = Path(os.environ["SOM_SHARED_DIR"]).resolve(strict=True)
    job = os.environ.get("SOM_JOB_ID") or os.environ["SLURM_JOB_ID"]
    if (
        not job.isdigit()
        or root.parent != Path(os.environ.get("SOM_SHARED_PARENT", "/dev/shm"))
        or root.name != f"som-{job}.shared"
    ):
        raise ValueError("requires job-local shared host directory")
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("unsafe shared host permissions")
    return root


def layout_parts(config, width: int, mode: str) -> dict:
    """Everything two engines must share to exchange KV bytes (duck-typed vLLM OffloadingConfig)."""
    groups = [
        (g.group_id, g.tokens_per_block, len(g.layer_names), list(g.layer_names))
        for g in config.groups
    ]
    return dict(
        mode=mode,
        checkpoint=Path(os.environ["SOM_MODEL"]).name,
        model=config.model.name,
        dtype=config.model.dtype,
        kv=os.environ.get("SOM_KV"),
        state=os.environ.get("SOM_STATE"),
        width=width,
        tokens_per_hash=config.cache.tokens_per_hash,
        blocks_per_chunk=config.cache.blocks_per_chunk,
        tp=config.parallel.tp_size,
        pp=config.parallel.pp_size,
        groups=groups,
        hash_seed=os.environ.get("PYTHONHASHSEED"),
        draft_no_offload=os.environ.get("SOM_DRAFT_NO_OFFLOAD"),
    )


def _layout(slots: int) -> tuple[int, dict[str, int], int]:
    buckets = 1 << (2 * slots - 1).bit_length()
    sizes = [("buckets", 4 * buckets)]
    sizes += [
        (name, 4 * slots)
        for name in ("state", "pins", "prev", "next", "hnext", "writer", "keylen")
    ]
    sizes += [("keys", KEY_MAX * slots), ("digest", DIGEST * slots)]
    offsets, position = {}, HEADER
    for name, size in sizes:
        offsets[name] = position
        position += -(-size // 64) * 64
    return buckets, offsets, position


class _Backed:
    """Set-like view for SpillLRU: is a readable shared copy present?"""

    def __init__(self, store: "SharedStore"):
        self._store = store

    def __contains__(self, key: bytes) -> bool:
        return self._store.has(key)


class SharedStore:
    """One rank's handle on the node-wide tier. Same interface as spill_store.Victims."""

    def __init__(
        self,
        root: Path,
        rank: int,
        width: int,
        layout: bytes,
        *,
        fast_digest: bool = False,
        map_region: bool = True,
        lock_timeout: float = LOCK_TIMEOUT_S,
    ):
        """map_region=False attaches the index only: a pool manager never touches the bytes."""
        if len(layout) != 32 or width <= 0:
            raise ValueError("invalid shared host sizing")
        self.rank = rank
        self.width = width
        self.fast_digest = fast_digest
        self.lock_timeout = lock_timeout
        self.counts: Counter[str] = Counter()
        self._mutex = Lock()
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shared")
        region_fd = os.open(root / "region", os.O_RDWR)
        size = os.fstat(region_fd).st_size
        self.slots = size // width
        if self.slots < 1:
            raise ValueError("shared host region smaller than one block")
        self._region = mmap.mmap(region_fd, self.slots * width) if map_region else None
        os.close(region_fd)
        self._lock_fd = os.open(root / "lock", os.O_RDWR | os.O_CREAT, 0o600)
        buckets, offsets, total = _layout(self.slots)
        index_fd = os.open(root / "index", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            with self._locked():
                fresh = os.fstat(index_fd).st_size == 0
                if fresh:
                    os.ftruncate(index_fd, total)
                elif os.fstat(index_fd).st_size != total:
                    raise ValueError("shared host index size mismatch")
                self._index = mmap.mmap(index_fd, total)
                self._map(buckets, offsets)
                if fresh:
                    self._init(buckets, layout)
                else:
                    self._check(buckets, layout)
        finally:
            os.close(index_fd)

    def _map(self, buckets: int, offsets: dict[str, int]) -> None:
        n = self.slots

        def column(name: str, count: int, dtype=np.int32):
            return np.frombuffer(
                self._index, dtype=dtype, count=count, offset=offsets[name]
            )

        self.hdr = np.frombuffer(self._index, dtype=np.int64, count=16)
        self.buckets = column("buckets", buckets)
        self.phase = column("state", n)
        self.pins = column("pins", n)
        self.prev = column("prev", n)
        self.next = column("next", n)
        self.hnext = column("hnext", n)
        self.writer = column("writer", n)
        self.keylen = column("keylen", n)
        self.keys = column("keys", n * KEY_MAX, np.uint8).reshape(n, KEY_MAX)
        self.digest = column("digest", n * DIGEST, np.uint8).reshape(n, DIGEST)
        self._views = [
            self.hdr,
            self.buckets,
            self.phase,
            self.pins,
            self.prev,
            self.next,
            self.hnext,
            self.writer,
            self.keylen,
            self.keys,
            self.digest,
        ]
        self._slot_view = (
            memoryview(self._region).cast("B") if self._region is not None else None
        )

    def _init(self, buckets: int, layout: bytes) -> None:
        n = self.slots
        self.hdr[:] = 0
        self.hdr[[H_MAGIC, H_VERSION, H_SLOTS, H_WIDTH, H_BUCKETS]] = (
            MAGIC,
            VERSION,
            n,
            self.width,
            buckets,
        )
        self.hdr[[H_FREE, H_MRU, H_LRU]] = (0, -1, -1)
        self.hdr[H_NFREE] = n
        self._index[FINGERPRINT_AT : FINGERPRINT_AT + 32] = layout
        self.buckets[:] = -1
        self.next[:] = np.arange(1, n + 1, dtype=np.int32)
        self.next[n - 1] = -1
        self.prev[:] = -1
        self.hnext[:] = -1

    def _check(self, buckets: int, layout: bytes) -> None:
        h = self.hdr
        if (
            h[H_MAGIC] != MAGIC
            or h[H_VERSION] != VERSION
            or (h[H_SLOTS], h[H_WIDTH], h[H_BUCKETS])
            != (self.slots, self.width, buckets)
            or bytes(self._index[FINGERPRINT_AT : FINGERPRINT_AT + 32]) != layout
        ):
            raise ValueError(
                "shared host layout mismatch: ranks differ in model, KV dtype, "
                "block size or group layout"
            )

    def _flock(self) -> None:
        """Take the file lock, giving up after lock_timeout. The kernel drops a dead holder's lock."""
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            pass
        deadline = time.monotonic() + self.lock_timeout
        while True:
            time.sleep(0.0002)
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"shared host index lock held for over {self.lock_timeout:.0f}s: "
                        "the peer engine is hung"
                    ) from None

    @contextmanager
    def _locked(self):
        with self._mutex:
            self._flock()
            try:
                yield
            finally:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)

    # --- index primitives; callers hold the lock ---

    def _find(self, key: bytes) -> int:
        slot = int(self.buckets[crc32(key) & (len(self.buckets) - 1)])
        n = len(key)
        while slot >= 0:
            if self.keylen[slot] == n and self.keys[slot, :n].tobytes() == key:
                return slot
            slot = int(self.hnext[slot])
        return -1

    def _hash_in(self, slot: int, key: bytes) -> None:
        bucket = crc32(key) & (len(self.buckets) - 1)
        self.keys[slot, : len(key)] = np.frombuffer(key, dtype=np.uint8)
        self.keylen[slot] = len(key)
        self.hnext[slot] = self.buckets[bucket]
        self.buckets[bucket] = slot

    def _hash_out(self, slot: int) -> None:
        key = self.keys[slot, : int(self.keylen[slot])].tobytes()
        bucket = crc32(key) & (len(self.buckets) - 1)
        current = int(self.buckets[bucket])
        if current == slot:
            self.buckets[bucket] = self.hnext[slot]
            return
        while self.hnext[current] != slot:
            current = int(self.hnext[current])
        self.hnext[current] = self.hnext[slot]

    def _lru_push(self, slot: int) -> None:
        head = int(self.hdr[H_MRU])
        self.prev[slot], self.next[slot] = -1, head
        if head >= 0:
            self.prev[head] = slot
        else:
            self.hdr[H_LRU] = slot
        self.hdr[H_MRU] = slot

    def _lru_pull(self, slot: int) -> None:
        before, after = int(self.prev[slot]), int(self.next[slot])
        if before >= 0:
            self.next[before] = after
        else:
            self.hdr[H_MRU] = after
        if after >= 0:
            self.prev[after] = before
        else:
            self.hdr[H_LRU] = before

    def _release(self, slot: int) -> None:
        self.phase[slot] = FREE
        self.keylen[slot] = 0
        self.next[slot] = self.hdr[H_FREE]
        self.hdr[H_FREE] = slot
        self.hdr[H_NFREE] += 1

    def _pop_free(self) -> int:
        slot = int(self.hdr[H_FREE])
        self.hdr[H_FREE] = self.next[slot]
        self.hdr[H_NFREE] -= 1
        return slot

    def _make_ready(self, slot: int) -> None:
        self.phase[slot] = READY
        self.hdr[H_WRITING] -= 1
        self.hdr[H_READY] += 1
        self._lru_push(slot)
        if not self.pins[slot]:
            self.hdr[H_NEVICT] += 1

    def _retire(self, slot: int) -> None:
        """Remove a READY slot from the index. A pinned slot waits for its readers."""
        self._lru_pull(slot)
        self._hash_out(slot)
        self.hdr[H_READY] -= 1
        if self.pins[slot]:
            self.phase[slot] = DEAD
        else:
            self.hdr[H_NEVICT] -= 1
            self._release(slot)

    def _allocate(self) -> int:
        if self.hdr[H_FREE] >= 0:
            return self._pop_free()
        slot = int(self.hdr[H_LRU])
        while slot >= 0 and self.pins[slot]:
            slot = int(self.prev[slot])
        if slot < 0:
            return -1
        self._retire(slot)  # Unpinned, so this frees it.
        self.counts["retired"] += 1
        return self._pop_free()

    def _pin(self, slot: int) -> None:
        if self.phase[slot] == READY and not self.pins[slot]:
            self.hdr[H_NEVICT] -= 1
        self.pins[slot] += 1

    def _unpin(self, slot: int) -> None:
        self.pins[slot] -= 1
        if self.pins[slot]:
            return
        if self.phase[slot] == DEAD:
            self._release(slot)
        elif self.phase[slot] == READY:
            self.hdr[H_NEVICT] += 1

    # --- Victims interface ---

    def snapshot(self) -> dict[str, int]:
        with self._locked():
            return dict(
                self.counts,
                resident_bytes=int(self.hdr[H_READY]) * self.width,
                capacity_bytes=self.slots * self.width,
                free_slots=int(self.hdr[H_NFREE]),
                evictable_slots=int(self.hdr[H_NEVICT]),
                pending=int(self.hdr[H_WRITING]),
                width=self.width,
            )

    def backed(self) -> _Backed:
        return _Backed(self)

    def has(self, key: bytes) -> bool:
        return self.state_owner(key)[0] is PageState.PUBLISHED

    def state(self, key: bytes) -> PageState:
        return self.state_owner(key)[0]

    def state_owner(self, key: bytes) -> tuple[PageState, int]:
        with self._locked():
            slot = self._find(key)
            if slot < 0:
                return PageState.MISSING, -1
            owner = int(self.writer[slot])
            if self.phase[slot] == READY:
                return PageState.PUBLISHED, owner
            return PageState.PENDING, owner

    def offer(self, key: bytes, source: memoryview) -> None:
        """Copy a victim into a free or LRU slot. It is invisible until published."""
        if source.nbytes != self.width or not 0 < len(key) <= KEY_MAX:
            raise ValueError("bad victim")
        with self._locked():
            self.counts["evictions"] += 1
            slot = self._find(key)
            if slot >= 0:
                if self.phase[slot] == READY:
                    self._lru_pull(slot)
                    self._lru_push(slot)
                self.counts["duplicates"] += 1
                return
            slot = self._allocate()
            if slot < 0:
                self.counts["dropped"] += 1
                return
            self.phase[slot], self.pins[slot], self.writer[slot] = WRITING, 0, self.rank
            self._hash_in(slot, key)
            self.hdr[H_WRITING] += 1
        try:
            self._slot_view[slot * self.width : (slot + 1) * self.width] = source
        except (ValueError, TypeError, BufferError):
            self._abort(slot)
            return
        self._writer.submit(self._publish, slot)

    def _abort(self, slot: int) -> None:
        with self._locked():
            self._hash_out(slot)
            self.hdr[H_WRITING] -= 1
            self._release(slot)
            self.counts["write_errors"] += 1

    def _checksum(self, data) -> bytes:
        if self.fast_digest:
            from blake3 import blake3

            return blake3(data, max_threads=1).digest()
        return crc32(data).to_bytes(4, "big").ljust(DIGEST, b"\0")

    def _publish(self, slot: int) -> None:
        try:
            view = self._slot_view[slot * self.width : (slot + 1) * self.width]
            digest = self._checksum(view)
        except Exception:
            self._abort(slot)
            raise
        with self._locked():
            self.digest[slot] = np.frombuffer(digest.ljust(DIGEST, b"\0"), np.uint8)
            self._make_ready(slot)
            self.counts["writes"] += 1
            self.counts["written_bytes"] += self.width

    def restore(self, key: bytes, dest: memoryview) -> bool:
        """Copy a READY block into an unpublished primary slot, pinned against eviction."""
        if dest.nbytes != self.width or dest.readonly:
            raise ValueError("invalid restore target")
        with self._locked():
            slot = self._find(key)
            if slot < 0 or self.phase[slot] != READY:
                return False
            self._pin(slot)
            self._lru_pull(slot)
            self._lru_push(slot)
            owner = int(self.writer[slot])
            expected = bytes(self.digest[slot])
        ok = False
        try:
            dest[:] = self._slot_view[slot * self.width : (slot + 1) * self.width]
            ok = self._checksum(dest).ljust(DIGEST, b"\0") == expected
        finally:
            with self._locked():
                self._unpin(slot)
                if not ok and self.phase[slot] == READY:
                    self._retire(slot)
                if ok:
                    side = "own" if owner == self.rank else "peer"
                    self.counts[f"restored_{side}"] += 1
                    self.counts["restored_bytes"] += self.width
                else:
                    self.counts["read_errors"] += 1
        return ok

    def drain(self) -> None:
        self._writer.submit(lambda: None).result()

    def reset(self) -> None:
        """Drop this rank's published blocks. The peer's blocks stay valid under the same salt."""
        self.drain()
        with self._locked():
            for slot in range(self.slots):
                if self.phase[slot] == READY and self.writer[slot] == self.rank:
                    self._retire(slot)

    def close(self) -> None:
        """Detach only. The job removes the shared directory."""
        self.drain()
        self._writer.shutdown()
        self._views.clear()
        names = "hdr buckets phase pins prev next hnext writer keylen keys digest"
        for name in names.split():
            delattr(self, name)
        if self._region is not None:
            self._slot_view.release()
            self._region.close()
        self._index.close()
        os.close(self._lock_fd)


def create(root: Path, gib: int) -> None:
    """Make the job's shared directory and sparse region. Run once by the deployment's job script before the engines start."""
    root.mkdir(mode=0o700)
    with (root / "region").open("xb") as region:
        region.truncate(gib << 30)


if __name__ == "__main__":
    import sys

    create(Path(sys.argv[1]), int(sys.argv[2]))
