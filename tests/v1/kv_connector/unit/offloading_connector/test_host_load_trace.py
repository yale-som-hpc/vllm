# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The connector scheduler's host-KV restore timings (SOM_STEP_LOG; metrics/host_load_trace.py)."""

from tests.v1.kv_connector.unit.offloading_connector.test_scheduler import (
    _make_partial_tail_scheduler,
    _make_real_partial_tail_request,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import StoreTrigger
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.outputs import KVConnectorOutput


def test_no_trace_without_the_step_log(monkeypatch):
    monkeypatch.delenv("SOM_STEP_LOG", raising=False)
    assert _make_partial_tail_scheduler().host_load_trace is None


def test_a_load_and_a_sibling_wait_are_traced(monkeypatch, tmp_path):
    monkeypatch.setenv("SOM_STEP_LOG", str(tmp_path / "step.jsonl"))
    manager = CPUOffloadingManager(num_chunks=8)
    scheduler = _make_partial_tail_scheduler(manager=manager)
    trace = scheduler.host_load_trace
    assert trace is not None

    first = _make_real_partial_tail_request(scheduler, "first")
    second = _make_real_partial_tail_request(scheduler, "second")
    first_state = scheduler._req_status[first.request_id]
    first_state.num_locally_computed_tokens = 16
    boundary_keys = [
        first_state.register_boundary_key(group_config.group_idx, 28)
        for group_config in scheduler.config.kv_group_configs
    ]
    stored = manager.prepare_store(
        boundary_keys, first_state.make_req_context(), trigger=StoreTrigger.ON_COMPUTE
    )
    manager.complete_store(
        stored.keys_to_store,
        first_state.make_req_context(),
        trigger=StoreTrigger.ON_COMPUTE,
    )

    assert scheduler.get_num_new_matched_tokens(first, 16) == (12, True)
    scheduler.update_state_after_alloc(
        first,
        KVCacheBlocks(
            (
                [KVCacheBlock(11), KVCacheBlock(12)],
                [KVCacheBlock(0, is_null=True), KVCacheBlock(21)],
            )
        ),
        num_external_tokens=12,
    )
    # The second request wants a chunk the first is loading.
    assert scheduler.get_num_new_matched_tokens(second, 16) == (None, False)

    assert trace.take_step() == dict(
        host_load_blocks=3,  # the null block is not a transfer
        host_load_bytes=12 * scheduler.config.kv_bytes_per_token,
        host_load_done_blocks=0,
        host_loads_inflight=1,
    )

    meta = scheduler.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(meta, OffloadingConnectorMetadata)
    [load_job_id] = meta.load_jobs
    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={load_job_id: 1}
            )
        )
    )
    step = trace.take_step()
    assert step["host_load_done_blocks"] == 3 and step["host_loads_inflight"] == 0

    fields, finish_ns = trace.take_request(first.request_id)
    assert finish_ns is not None
    assert fields["host_commit_calls"] >= 1 and fields["host_loads"] == 1
    assert fields["host_load_req_blocks"] == 3 and fields["host_transfer_ns"] >= 0
    assert fields["host_polls_sibling_loading"] == 0

    fields, _ = trace.take_request(second.request_id)
    assert fields["host_polls_sibling_loading"] == 1
    assert fields["host_loads"] == 0
