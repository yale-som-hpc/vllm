# SOM branch `som-v3`

Yale SOM's serving fork of vLLM, used to serve Qwen4-35B-A3B on 2×H100. It is upstream vLLM
commit `9cd47f570248f5dcf3d61c6c0ba80e62ef72ea86` (`0.36.0rc1.dev460+g9cd47f570`) plus six
changes, one commit each, all prefixed `som:`. Earlier versions of these changes were applied
as runtime patches that rewrote the installed `vllm` package at job start; this branch carries
them as ordinary commits so a deployment can install one build.

**Default behaviour is stock vLLM.** Every change is switched on by a `SOM_*` environment
variable. With the variables unset, each code path is upstream's (see "Guards" below). The
branch edits Python only; there is no CUDA/C++ change.

## Changes

| Change | Files | Switch |
|---|---|---|
| Block-128 FP8 for dense projections, the DFlash2 drafter MLP, and the drafter's own lm_head copy | `model_loader/utils.py`, `v1/worker/gpu/spec_decode/dflash/utils.py` (hooks); `layers/quantization/som_dense_fp8.py` (new) | `SOM_DENSE_FP8=qkvz,attn`, `SOM_DRAFT_FP8=mlp`, `SOM_LMHEAD_FP8=draft` (`1` variants also accepted) |
| MXFP4 routed experts through the Humming MoE backend (FP8 block-128 checkpoint weights are re-quantized to MXFP4 at load) | `layers/quantization/fp8.py` (hook); `som_mx4.py`, `som_fq4.py` (new) | `SOM_EXPERT_MX4=1`; `SOM_MX4_ACT` (`fp8` default, or `bf16`), `SOM_MX4_SCALE` (`mse` recommended), `SOM_MX4_KEEP_FP8=<layers>` |
| Drafter KV groups excluded from CPU KV offload | `kv_connector/v1/offloading/config.py`, `kv_connector/v1/offloading_connector.py` | `SOM_DRAFT_NO_OFFLOAD=1` |
| DFlash2 drafter group non-prefix-cacheable (allows `--prefix-match-unit 64`), plus a KV geometry log line | `v1/core/single_type_kv_cache_manager.py`, `v1/core/kv_cache_utils.py` | `SOM_PREFIX_DRAFT_COLD=1`; the log needs `SOM_PREFIX_UNIT` |
| Cohort overflow policy: an HBM-resident token budget; overflow is stored to the host tier | `kv_connector/v1/offloading/scheduler.py`, `v1/core/kv_cache_manager.py` (hooks); `v1/core/som_cohort.py` (new) | `SOM_COHORT=<token budget>` (e.g. `3800000`); `SOM_BRANCH_COHORT`; `SOM_SHARED_PRIMARY=1` makes it store everything |
| Node-wide shared primary CPU KV tier: one shared-memory region serving both GPU ranks | `v1/kv_offload/cpu/som_pool/*` (new package; no upstream file edited) | selected only by `--kv-transfer-config` (below) |

`som_pool` verifies at startup (`shared_pool_patch.verify`) that the upstream files it
subclasses still hash to the pinned versions, so rebasing the branch onto a newer vLLM
means re-reviewing the plugin and updating those hashes.

### Guards

Each switch is off by default, and the unset-variable path is upstream's:

- `som_mx4.apply`: returns `False` unless `SOM_EXPERT_MX4=1`.
- `som_dense_fp8`: inert when none of its three variables is set.
- `som_cohort`: with `SOM_COHORT` unset or `0` the module installs `Disabled`, whose hooks do
  what upstream did (free the request, return keys unchanged, never defer).
- `offloading/config.py`: `som_draft_no_offload()`; `som_draft_group` and
  `som_offloading_group_ids` return upstream's values unless `SOM_DRAFT_NO_OFFLOAD=1`.
  `offloading_connector.py`: `get_loaded_kv_cache_group_ids` calls `super()` unless it is set.
- `DFlashSlidingWindowManager.prefix_cacheable`: calls `super()` unless `SOM_PREFIX_DRAFT_COLD=1`.
- `SOM_PREFIX_GEOMETRY` log: emitted only when `SOM_PREFIX_UNIT` is set.
- `som_pool`: active only when `--kv-transfer-config` names `SharedPoolSpec`.

### Differences from the earlier runtime patches

- `som_pool.*` modules used to be top-level modules on `PYTHONPATH`; their imports are now
  absolute (`vllm.v1.kv_offload.cpu.som_pool.*`).
- `shared_host.shared_dir()` used a fixed `/dev/shm` and `SLURM_JOB_ID`. It now reads
  `SOM_SHARED_PARENT` (default `/dev/shm`) and `SOM_JOB_ID` (default `SLURM_JOB_ID`); the
  directory must still be named `som-<job>.shared` and be mode 0700.
- `shared_pool_patch.environment_ok` no longer requires a specific Slurm job name, and its
  `main()` no longer checks for a job-private venv.
- Not carried over: a manager-only cohort variant (`SOM_HBM_ONLY=1`), `SOM_PREFIX_DRAFT_REWARM`,
  and a disk tier. `spill_store.py` still lazy-imports `direct_pages` / `codec_probe`; those
  branches run only with `SOM_DIRECT=1` or `SOM_CODEC=1`, which the shared primary tier never
  sets.

## Using the shared primary tier

A deployment must provide three things outside vLLM. Set
`SOM_SHARED_PRIMARY=1 SOM_SHARED_HOST=1 SOM_SHARED_HOST_GIB=<64|96|128|160|192|256>`, with
`SOM_HOST_GIB`, `SOM_DISK_GIB`, `SOM_LAZY`, `SOM_EP` unset/0 and `SOM_TP=1`:

1. The shared-memory region: `python -m vllm.v1.kv_offload.cpu.som_pool.shared_host $SOM_SHARED_DIR <GiB>`
   (`$SOM_SHARED_DIR` is `<SOM_SHARED_PARENT>/som-<job>.shared`; the job id is `SOM_JOB_ID`).
2. The pool owner process, started before any engine and kept running; it owns the block
   index of the region:
   `python -m vllm.v1.kv_offload.cpu.som_pool.pool_owner serve $SOM_SHARED_DIR $SOM_POOL_SOCK`
   (`$SOM_POOL_SOCK` must be a socket directly inside `$SOM_STAGE`).
3. One engine per GPU, each started with `SOM_RANK=0|1`, the same `SOM_MODEL`, `SOM_KV`,
   `SOM_STATE`, and this `--kv-transfer-config`:

```json
{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
 "kv_connector_extra_config": {
   "cpu_bytes_to_use": "<SOM_SHARED_HOST_GIB << 30>",
   "spec_name": "SharedPoolSpec",
   "spec_module_path": "vllm.v1.kv_offload.cpu.som_pool.shared_pool_spec",
   "async_init": false}}
```

Runtime dependencies beyond stock vLLM: `numpy`, `msgspec`, `lz4`, `blake3`.

Cache-aware pool (tenant fairness and residency events): a request's
`kv_transfer_params["som_cache"] = [tenant, class, conversation]` (integers; the gateway adds it) is
read by `SharedPoolManager` and sent to the owner with `alloc`, `evict`, `lease_many` and `touch`,
which record who owns each slot and evict by fair share; without it a request is tenant 0. The
owner also serves a change stream on `<pool socket minus .sock>.events.sock`, and caps commit
leases at `SOM_POOL_PIN_CAP` (default 0.40) of the tier, shared among tenants. The engine side
needs no new setting.

## Reference configuration

Environment: `SOM_DENSE_FP8=qkvz,attn SOM_DRAFT_FP8=mlp SOM_LMHEAD_FP8=draft
SOM_EXPERT_MX4=1 SOM_MX4_SCALE=mse SOM_DRAFT_NO_OFFLOAD=1 SOM_PREFIX_UNIT=64
SOM_PREFIX_DRAFT_COLD=1 SOM_COHORT=3800000 SOM_SHARED_HOST=1 SOM_SHARED_PRIMARY=1
SOM_SHARED_HOST_GIB=192`, plus these stock vLLM options at this commit: DFlash2 speculative
config, `--kv-cache-dtype nvfp4`, `--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint`,
`--mamba-ssm-cache-dtype bfloat16`, `--attention-config.indexer_kv_dtype fp8`,
`--hf-overrides '{"aux_hidden_state":"hc_mix"}'`.

## Build

Every changed file is Python, so the precompiled path applies. The branch is based on exactly
the commit the pinned wheel was built from, so its compiled extensions match.

```bash
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION='https://wheels.vllm.ai/9cd47f570248f5dcf3d61c6c0ba80e62ef72ea86/vllm-0.36.0rc1.dev460%2Bg9cd47f570-cp311-abi3-manylinux_2_28_x86_64.whl' \
uv pip install -e .
```

For a wheel instead of an editable install, run `uv build --wheel` with the same two
variables set. Neither build path has been run on a GPU or Linux build host; the Python was
checked by `py_compile` and by comparison with the earlier runtime patches' output.
