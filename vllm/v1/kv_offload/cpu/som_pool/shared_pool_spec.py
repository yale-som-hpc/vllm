"""Offloading spec whose CPU tier is one node-wide region (SOM_SHARED_PRIMARY=1).

The region is /dev/shm/som-$JOB.shared/region, created at its final size and prefaulted
by the index owner (pool_owner.py), which the deployment's job script starts. Both engines map it as the stock per-rank
region of a single worker would be mapped: chunk c is the row at byte c * row_bytes, so the
chunk ids the managers agree on through the owner address the same bytes in both engines,
and the GPU<->host copies run straight against the shared pages. Each worker pins the whole
mapping for DMA and tells the owner its pid, which the owner uses to know when a dead
engine's half-written slots can no longer be written.
"""

import json
import os
from pathlib import Path

from vllm.v1.kv_offload.cpu.som_pool import shared_pool_patch
import vllm
from vllm.v1.kv_offload.cpu.som_pool.pool_owner import PoolClient
from vllm.v1.kv_offload.cpu.som_pool.shared_host import fingerprint, layout_parts, shared_dir
from vllm.v1.kv_offload.cpu.som_pool.shared_pool import SharedPoolManager
from vllm.v1.kv_offload.cpu.endpoints import local as local_endpoint
from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker

PREFAULT_STEP_BYTES = 1 << 30
# cudaHostRegister ranges, in GiB. The stock endpoint allows 64; a smaller range
# keeps one driver call short and a failure's rollback cheap.
PIN_GIB = int(os.environ.get("SOM_POOL_PIN_GIB", "16"))


def owner_socket() -> str:
    """The index owner's socket, which must be this job's own in its stage directory."""
    stage = Path(os.environ["SOM_STAGE"]).resolve(strict=True)
    path = Path(os.environ["SOM_POOL_SOCK"])
    if (
        path.parent.resolve(strict=True) != stage
        or not path.is_socket()
        or path.stat().st_uid != os.getuid()
    ):
        raise ValueError("SOM_POOL_SOCK must be the job's own owner socket")
    return str(path)


class SharedPoolSpec(CPUOffloadingSpec):
    def __init__(self, config):
        super().__init__(config)
        if not shared_pool_patch.environment_ok(dict(os.environ)):
            raise ValueError("SOM_SHARED_PRIMARY needs the shared primary environment")
        shared_pool_patch.verify(Path(vllm.__file__).resolve().parent)
        if (
            config.parallel.world_size != 1
            or self.replicated_layout
            or self.async_init
            or self.extra_config.get("store_threshold")
        ):
            raise ValueError("the shared pool serves one single-GPU engine per rank")
        self.rank = int(os.environ["SOM_RANK"])
        if self.rank not in (0, 1):
            raise ValueError("invalid rank")
        self.region_path = shared_dir() / "region"
        self.owner_socket = owner_socket()
        self._worker_link: PoolClient | None = None
        # One chunk is one row; kv_bytes_per_chunk is that row, rounded to pages.
        self.row_bytes = self.kv_bytes_per_chunk
        size = self.region_path.stat().st_size
        if (
            int(self.extra_config["cpu_bytes_to_use"]) != size
            or self.num_chunks != size // self.row_bytes
            or self.num_chunks < 1
        ):
            raise ValueError("shared region size disagrees with the offload sizing")

    def get_manager(self, offloading_parent=None):
        if self._manager is None:
            ids = [g.group_id for g in self.config.groups]
            groups = 1 + max(ids)
            client = PoolClient(
                self.owner_socket,
                "sched",
                self.rank,
                width=self.row_bytes,
                layout=fingerprint(layout_parts(self.config, self.row_bytes, "pool")),
                groups=groups,
                **self.group_report(),
            )
            if client.info["slots"] != self.num_chunks:
                raise ValueError("shared index disagrees with the offload sizing")
            self._manager = SharedPoolManager(
                client,
                groups,
                offloading_parent,
                num_chunks=self.num_chunks,
                **self._cpu_manager_kwargs(),
            )
        return self._manager

    def group_report(self) -> dict:
        """What the owner needs to tell the gateway which blocks make a restorable prefix:
        the KV groups the engines really offload (the config lists only those; ids keep the
        model's numbering, so there are gaps where a group is not offloaded), those of them
        stored only for the tail of a request (sliding window), and the tokens one chunk
        covers (0 when groups differ, and the gateway infers it)."""
        groups = self.config.groups
        tokens = {g.tokens_per_block * self.blocks_per_chunk for g in groups}
        return dict(
            group_ids=[g.group_id for g in groups],
            tail_groups=[
                g.group_id
                for g in groups
                if getattr(g, "sliding_window_size_in_chunks", None) is not None
            ],
            chunk_tokens=tokens.pop() if len(tokens) == 1 else 0,
        )

    def layout_report(self, kv_caches) -> dict:
        """Bytes each KV group's chunk really uses of the row it occupies."""
        per_group = []
        for group, refs in zip(self.config.groups, kv_caches.group_data_refs):
            used = sum(ref.page_size_bytes for ref in refs) * self.blocks_per_chunk
            per_group.append(
                dict(
                    group=group.group_id,
                    tensors=len(refs),
                    used=used,
                    waste=round(1 - used / self.row_bytes, 4),
                )
            )
        return dict(
            row_bytes=self.row_bytes,
            tensors=len(kv_caches.tensors),
            slots=self.num_chunks,
            groups=per_group,
        )

    def create_worker(self, kv_caches):
        local_endpoint.MAX_HOST_REGISTER_CHUNK_BYTES = PIN_GIB << 30
        self._worker_link = PoolClient(
            self.owner_socket, "worker", self.rank, pid=os.getpid()
        )
        region = SharedOffloadRegion(
            engine_id=self.config.engine_id,
            num_chunks=self.num_chunks,
            rank=0,
            kv_bytes_per_chunk=self.row_bytes,
            cpu_page_size=self.cpu_page_size_per_worker,
            barrier=None,
            num_segments=1,
            unlink_owner=False,
            join_only=True,
            populate=False,
            mmap_path=str(self.region_path),
            registrar=self._runtime,
        )
        try:
            if not self._worker_link.info["prefaulted"]:
                # tmpfs pages are allocated on first touch. The owner normally
                # faults them in, NUMA-interleaved, before any engine starts; if
                # it was told not to, do it here, each engine from its own half,
                # so a full /dev/shm fails now and not as SIGBUS during serving.
                for offset, length in region.prefault_ranges((self.rank, 2)):
                    for start in range(offset, offset + length, PREFAULT_STEP_BYTES):
                        region.prefault(
                            start, min(PREFAULT_STEP_BYTES, offset + length - start)
                        )
            endpoint = LocalCPUEndpoint(
                kv_caches=kv_caches,
                blocks_per_chunk=self.blocks_per_chunk,
                num_cpu_chunks=self.num_chunks,
                mmap_region=region,
                runtime=self._runtime,
            )
        except Exception:
            region.abort_startup_cleanup()
            raise
        if not region.is_pinned:
            # The stock endpoint falls back to pageable copies. A pool the DMA
            # engine cannot read directly would silently benchmark the wrong thing.
            endpoint.abort_startup_cleanup()
            raise RuntimeError("cudaHostRegister of the shared KV region failed")
        print(
            "SOM_POOL_LAYOUT " + json.dumps(self.layout_report(kv_caches)), flush=True
        )
        try:
            return CPUOffloadingWorker(endpoint=endpoint)
        except Exception:
            endpoint.abort_startup_cleanup()
            raise
