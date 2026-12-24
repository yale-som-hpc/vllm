"""Bounded, job-private cache of immutable CPU eviction snapshots."""

import os
from mmap import mmap
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import perf_counter_ns, thread_time_ns
from zlib import crc32

from lz4 import block


def storage_bytes(field: str) -> int | None:
    """Linux storage-layer accounting for this one thread, when available."""
    try:
        for line in Path("/proc/thread-self/io").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def measurement(
    kind: str, start_ns: int, cpu_ns: int, before: int | None
) -> dict[str, int]:
    elapsed = perf_counter_ns() - start_ns
    cpu = thread_time_ns() - cpu_ns
    after = storage_bytes(kind + "_bytes")
    result = {kind + "_wall_ns": elapsed, kind + "_cpu_ns": cpu}
    if before is not None and after is not None and after >= before:
        result[kind + "_io_samples"] = 1
        result[kind + "_io_bytes"] = after - before
    return result


class PageState(Enum):
    MISSING = auto()
    PENDING = auto()
    PUBLISHED = auto()


@dataclass(frozen=True)
class Page:
    path: Path
    length: int
    checksum: int | bytes
    compressed: bool

    @property
    def cost(self) -> int:
        return (self.length + 4095) & ~4095


def encode(data: bytes | mmap) -> tuple[bytes | mmap, bool]:
    """Skip full-page compression when spaced samples show little redundancy."""
    if len(data) >= 1 << 20:
        sample = b"".join(
            data[i : i + 16384] for i in range(0, len(data), len(data) // 16)
        )
        if len(block.compress(sample, store_size=False)) >= len(sample) * 0.98:
            return data, False
    packed = block.compress(data, mode="fast", acceleration=4, store_size=False)
    return (packed, True) if len(packed) < len(data) * 0.98 else (data, False)


class Victims:
    """One writer owns file creation and retirement. The index publishes only closed files."""

    def __init__(self, root: Path, limit: int, width: int, staging: int = 3 << 30):
        if limit % 4096 or not 0 < width <= min(staging, limit):
            raise ValueError("invalid spill sizing")
        self.direct = os.getenv("SOM_DIRECT") == "1"
        self.aligned = os.getenv("SOM_ALIGNED_STAGE") == "1"
        if self.aligned and (
            not self.direct or width % 4096 or os.getenv("SOM_CODEC") == "1"
        ):
            raise ValueError("aligned staging requires whole direct pages and no probe")
        self.spares: list[mmap] = []
        self.fast_digest = os.getenv("SOM_FAST_DIGEST") == "1"
        self.root = root
        self.sync_drop = os.getenv("SOM_SYNC_DROP") == "1"
        if self.sync_drop and not all(
            hasattr(os, n)
            for n in ("fdatasync", "posix_fadvise", "POSIX_FADV_DONTNEED")
        ):
            raise ValueError("per-file sync and discard unavailable")
        if self.direct and (self.sync_drop or not hasattr(os, "O_DIRECT")):
            raise ValueError("direct mode needs O_DIRECT without sync-drop")
        root.mkdir(mode=0o700)
        self.discard_evictions = os.getenv("SOM_SPILL_DROP") == "1"
        self.limit = limit
        self.width = width
        self.lock = Lock()
        self.space = BoundedSemaphore(staging // width)
        self.pages: OrderedDict[bytes, Page] = OrderedDict()
        self.pending: set[bytes] = set()
        self.orphans: dict[Path, int] = {}
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spill")
        self.used = 0
        self.serial = 0
        self.counts: Counter[str] = Counter()

    def snapshot(self) -> dict[str, int]:
        with self.lock:
            return dict(
                self.counts,
                resident_bytes=self.used,
                unavailable_bytes=sum(self.orphans.values()),
                pending=len(self.pending),
                width=self.width,
                spare_bytes=len(self.spares) * self.width,
            )

    def backed(self) -> set[bytes]:
        """Read-ready copies at the time of the eviction decision."""
        with self.lock:
            return set(self.pages)

    def has(self, key: bytes) -> bool:
        return self.state(key) is PageState.PUBLISHED

    def state(self, key: bytes) -> PageState:
        with self.lock:
            if key in self.pages:
                return PageState.PUBLISHED
            if key in self.pending:
                return PageState.PENDING
            return PageState.MISSING

    def offer(self, key: bytes, source: memoryview) -> None:
        """Called only after victim selection, before the primary reuses the slot."""
        if source.nbytes != self.width:
            raise ValueError("bad victim size")
        with self.lock:
            self.counts["evictions"] += 1
            if self.discard_evictions:
                self.counts["control_discards"] += 1
                return
            if key in self.pending or key in self.pages:
                if key in self.pages:
                    self.pages.move_to_end(key)
                self.counts["duplicates"] += 1
                return
            if not self.space.acquire(blocking=False):
                self.counts["dropped"] += 1
                return
            self.pending.add(key)
        # Every in-flight copy owns a semaphore permit. Spares are retired
        # before releasing it and always used before growing the pool.
        buffer = None
        start = perf_counter_ns()
        try:
            if self.aligned:
                with self.lock:
                    if self.spares:
                        buffer = self.spares.pop()
                        self.counts["stage_reuses"] += 1
                if buffer is None:
                    buffer = mmap(-1, self.width)
                buffer[:] = source
            else:
                buffer = bytes(source)
            with self.lock:
                self.counts["stage_copy_ns"] += perf_counter_ns() - start
            self.writer.submit(self._save, key, buffer)
        except (MemoryError, RuntimeError, OSError, BufferError, ValueError, TypeError):
            self._finish(key, True, buffer)

    def _finish(self, key: bytes, failed: bool, buffer: bytes | mmap | None) -> None:
        with self.lock:
            if isinstance(buffer, mmap):
                if len(self.spares) < 8:
                    self.spares.append(buffer)
                else:
                    buffer.close()
            self.pending.remove(key)
            self.counts["write_errors"] += int(failed)
            self.space.release()

    def _room(self, cost: int) -> None:
        while True:
            with self.lock:
                if self.used + cost <= self.limit:
                    return
                if not self.pages:
                    raise OSError("spill capacity unavailable")
                old_key, old = self.pages.popitem(last=False)
            try:
                old.path.unlink(missing_ok=True)
            except OSError:
                with self.lock:
                    self.pages[old_key] = old
                raise
            with self.lock:
                self.used -= old.cost
                self.counts["retired"] += 1

    def _discard(self, path: Path, cost: int, *, accounted: bool) -> None:
        # A failed unlink cannot turn a corrupt page back into a hit or
        # grant free capacity. Charge it until a successful reset.
        try:
            path.unlink(missing_ok=True)
        except OSError:
            with self.lock:
                self.orphans[path] = cost
                self.counts["unlink_errors"] += 1
                if not accounted:
                    self.used += cost
        else:
            if accounted:
                with self.lock:
                    self.used -= cost

    def _checksum(self, data: bytes | memoryview | mmap) -> int | bytes:
        if self.fast_digest:
            from blake3 import blake3

            return blake3(data, max_threads=1).digest()
        return crc32(data)

    def _buffered_save(self, file, payload: bytes | mmap) -> int:
        sync_ns = 0
        if file.write(payload) != len(payload):
            raise OSError("short write")
        file.flush()
        if self.sync_drop:
            # Only this eviction-owned private file. Never sync a filesystem.
            sync_start = perf_counter_ns()
            os.fdatasync(file.fileno())
            sync_ns = perf_counter_ns() - sync_start
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return sync_ns

    def _save(self, key: bytes, data: bytes | mmap) -> None:
        self.serial += 1
        path = self.root / str(self.serial)
        failed = True
        created = 0
        try:
            if os.getenv("SOM_CODEC") == "1" and isinstance(data, bytes):
                from codec_probe import sample

                sample(key, data)
            before = storage_bytes("write_bytes")
            stamp, cpu = perf_counter_ns(), thread_time_ns()
            payload, compressed = encode(data)
            codec_ns = perf_counter_ns() - stamp
            check_start = perf_counter_ns()
            page = Page(path, len(payload), self._checksum(data), compressed)
            check_ns = perf_counter_ns() - check_start
            sync_ns = 0
            self._room(page.cost)
            if self.direct:
                from direct_pages import opener, write_page

                with open(path, "xb", buffering=0, opener=opener) as file:
                    created = page.cost
                    write_page(file, payload, page.cost)
            else:
                with path.open("xb") as stream:
                    created = page.cost
                    sync_ns = self._buffered_save(stream, payload)
            costs = measurement("write", stamp, cpu, before)
            with self.lock:
                self.counts.update(costs)
                self.counts["codec_wall_ns"] += codec_ns
                self.counts["write_checksum_ns"] += check_ns
                self.counts["sync_ns"] += sync_ns
                self.counts["synced"] += int(self.sync_drop)
                self.pages[key] = page
                self.used += page.cost
                self.counts.update(
                    writes=1,
                    raw_bytes=len(data),
                    written_bytes=page.length,
                    compressed=int(compressed),
                )
            failed = False
        except (OSError, MemoryError, block.LZ4BlockError):
            if created:
                self._discard(path, created, accounted=False)
        finally:
            self._finish(key, failed, data)

    def read(self, key: bytes) -> bytes | None:
        buffer = bytearray(self.width)
        return bytes(buffer) if self.restore(key, memoryview(buffer)) else None

    def _buffered_read(self, page: Page, dest: memoryview) -> None:
        with page.path.open("rb", buffering=0) as file:
            if os.fstat(file.fileno()).st_size != page.length:
                raise OSError("wrong size")
            if page.compressed:
                raw = block.decompress(
                    file.read(page.length), uncompressed_size=self.width
                )
                if len(raw) != self.width:
                    raise OSError("invalid frame")
                dest[:] = raw
            elif file.readinto(dest) != self.width:
                raise OSError("short read")
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def _fill(self, page: Page, dest: memoryview) -> None:
        if self.direct:
            from direct_pages import opener, read_page

            with open(page.path, "rb", buffering=0, opener=opener) as file:
                read_page(file, page.length, dest, page.compressed)
        else:
            self._buffered_read(page, dest)
        check_start = perf_counter_ns()
        if self._checksum(dest) != page.checksum:
            raise OSError("invalid checksum")
        check_ns = perf_counter_ns() - check_start
        with self.lock:
            self.counts["read_checksum_ns"] += check_ns

    def restore(self, key: bytes, dest: memoryview) -> bool:
        """Fill an unpublished primary slot. Discard its contents unless this returns true."""
        if dest.nbytes != self.width or dest.readonly:
            raise ValueError("invalid restore target")
        with self.lock:
            page = self.pages.get(key)
            if page is None:
                return False
            self.pages.move_to_end(key)
        before = storage_bytes("read_bytes")
        stamp, cpu = perf_counter_ns(), thread_time_ns()
        try:
            self._fill(page, dest)
        except (OSError, MemoryError, block.LZ4BlockError):
            with self.lock:
                self.counts["read_errors"] += 1
                if self.pages.get(key) == page:
                    del self.pages[key]
                else:
                    return False
            self._discard(page.path, page.cost, accounted=True)
            return False
        costs = measurement("read", stamp, cpu, before)
        with self.lock:
            self.counts.update(costs)
            # Retain the copy as a cheap next RAM victim. Reclaiming it
            # immediately would force another entire prefix write.
            if self.pages.get(key) == page:
                self.pages.move_to_end(key)
            self.counts.update(
                reads=1, read_bytes=page.length, restored_bytes=self.width
            )
        return True

    def drain(self) -> None:
        self.writer.submit(lambda: None).result()

    def reset(self) -> None:
        """Remove all disk state after the caller stops issuing reads and evictions."""
        self.drain()
        while self.spares:
            self.spares.pop().close()
        for path in self.orphans:
            path.unlink(missing_ok=True)
        self.orphans.clear()
        for item in self.pages.values():
            item.path.unlink(missing_ok=True)
        self.pages.clear()
        self.used = 0

    def close(self) -> None:
        try:
            self.reset()
        finally:
            self.writer.shutdown()
        self.root.rmdir()
