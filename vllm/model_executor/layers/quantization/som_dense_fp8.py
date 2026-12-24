"""Serve BF16 projections as block-128 FP8: SOM_DENSE_FP8=qkvz|qkvz,attn, SOM_DRAFT_FP8=1|mlp, SOM_LMHEAD_FP8=1|draft.

The checkpoint keeps GDN `in_proj_qkvz` and the full-attention `qkv_proj` / `index_qk_proj` in BF16.
At weight-load time each selected layer's BF16 weight is rounded to FP8 E4M3 with one fp32 scale per
128x128 block (amax/448), the same format the checkpoint's own FP8 linears use, and the layer's quant
method is swapped for a real `Fp8LinearMethod` built from the target model's FP8 config. The pin then
picks the GEMM exactly as it does for the checkpoint's FP8 linears (`init_fp8_linear_kernel`): on H100
with the default settings FlashInfer swapAB below M=32 and DeepGEMM from M=32, else CUTLASS or Triton.
The BF16 weight is freed. Router gate, in_proj_ba, shared experts, HC weights, lm_head and the MTP/draft
models keep BF16 unless one of the other two knobs selects them:

SOM_DRAFT_FP8=1: the DFlash2 drafter's qkv_proj, o_proj, gate_up_proj, down_proj, context `fc` and conv
`kernel_projection` (the candidate selector's hidden_projection and codebooks, norms and the shared lm_head stay).
The target verifies every token, so output is unchanged and only acceptance can move. A quantized qkv_proj turns
off the drafter's fused one-GEMM context K/V projection (the pin falls back to one projection per layer).
SOM_DRAFT_FP8=mlp: only gate_up_proj, down_proj and `fc`. Measured on H100, FP8 speeds those (1.4x, 1.13-1.26x, 1.12-1.36x)
and slows qkv_proj (0.94x) and kernel_projection (0.88x); qkv/o stay BF16, so the fused context K/V GEMM stays.

SOM_LMHEAD_FP8=1: the target's lm_head. EVAL-GATED: this changes the target's logits, and so sampled and
greedy output, not only speed. The drafter shares this module (dflash/utils.py), so the one converted weight serves
the target logits and the draft candidate logits; the head is converted once, at target load, before the
draft is built. Block-128 rather than per-channel because the pin's block path (FlashInfer swapAB below M=32,
DeepGEMM from M=32) is the one dense_fp8_check.py already measures, and a scale per 128 columns of K bounds
rounding error better than one scale per row. Needs head_dtype bfloat16 (the default): the pin's float32 head
path reads `lm_head.weight` directly. Incompatible with SOM_DRAFT_VOCAB, which copies BF16 head rows.
SOM_LMHEAD_FP8=draft: the target keeps its BF16 head (target logits are bit-identical to the champion); the
DFlash2 drafter gets its own block-128 FP8 copy, used for its candidate logits (`compute_candidates`, qwen3_dflash2.py)
and `compute_logits` (qwen3_dflash.py). Installed at the end of dflash/utils.py `load_dflash_model`, which replaces the
shared head with the copy. Costs about 0.5 GB of extra HBM per replica (248320 x 2048 FP8 plus scales; the BF16 weight is
shared with the target, not copied). The target verifies every token, so only acceptance can move. Needs the draft in
the target's dtype and not prefill_context_kv_only (which frees draft weights the target does not hold).

`apply` is called from model_loader/utils.py `process_weights_after_loading`, before each module's own quant
method runs. Prints one running-total `SOM_DENSE_FP8 {...}` line per converted layer.
"""

from contextlib import contextmanager
from copy import copy
import json
import os

import torch

BLOCK = 128
FP8_MAX = 448.0  # largest finite float8_e4m3fn
MODES = {
    "qkvz": ("in_proj_qkvz",),
    "qkvz,attn": ("in_proj_qkvz", "qkv_proj", "index_qk_proj"),
}
TARGET_MODELS = (
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpForCausalLM",
)  # the served target; MTP and DFlash are other classes
DRAFT_MODELS = ("DFlash2Qwen3ForCausalLM",)
DRAFT_LEAVES = (
    "qkv_proj",
    "o_proj",
    "gate_up_proj",
    "down_proj",
    "fc",
    "kernel_projection",
)
DRAFT_MLP_LEAVES = ("gate_up_proj", "down_proj", "fc")
DRAFT_MODES = {"1": DRAFT_LEAVES, "mlp": DRAFT_MLP_LEAVES}
HEAD_LEAF = "lm_head"
ROW_CHUNK = 16 * BLOCK


def mode() -> str:
    value = os.environ.get("SOM_DENSE_FP8", "")
    if value not in MODES:
        raise RuntimeError(
            f"SOM_DENSE_FP8 must be one of {sorted(MODES)}, got {value!r}"
        )
    return value


def draft_enabled() -> bool:
    return os.environ.get("SOM_DRAFT_FP8", "") in DRAFT_MODES


def draft_leaves() -> tuple[str, ...]:
    return DRAFT_MODES.get(os.environ.get("SOM_DRAFT_FP8", ""), ())


def lmhead_enabled() -> bool:
    return os.environ.get("SOM_LMHEAD_FP8") == "1"


def draft_head_enabled() -> bool:
    return os.environ.get("SOM_LMHEAD_FP8") == "draft"


def quantize_block(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16/fp32 [N, K] -> (float8_e4m3fn [N, K], fp32 scales [N/128, K/128]); dequant is fp8 * scale."""
    n, k = weight.shape
    if n % BLOCK or k % BLOCK:
        raise ValueError(
            f"weight {tuple(weight.shape)} is not a whole number of {BLOCK} blocks"
        )
    quantized = torch.empty(n, k, dtype=torch.float8_e4m3fn, device=weight.device)
    scales = torch.empty(
        n // BLOCK, k // BLOCK, dtype=torch.float32, device=weight.device
    )
    for start in range(0, n, ROW_CHUNK):
        rows = weight[start : start + ROW_CHUNK].float()
        blocks = rows.reshape(rows.shape[0] // BLOCK, BLOCK, k // BLOCK, BLOCK)
        scale = (blocks.abs().amax(dim=(1, 3)) / FP8_MAX).clamp_min(
            torch.finfo(torch.float32).tiny
        )
        scaled = blocks / scale[:, None, :, None]
        quantized[start : start + ROW_CHUNK] = (
            scaled.clamp(-FP8_MAX, FP8_MAX).reshape(rows.shape).to(torch.float8_e4m3fn)
        )
        scales[start // BLOCK : (start + rows.shape[0]) // BLOCK] = scale
    return quantized, scales


def dequantize_block(quantized: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp32 [N, K] from `quantize_block` output."""
    n, k = quantized.shape
    blocks = quantized.float().reshape(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    return (blocks * scales[:, None, :, None]).reshape(n, k)


def storage_bytes(*tensors: torch.Tensor) -> int:
    """Bytes of the distinct storages behind `tensors`."""
    seen = {}
    for t in tensors:
        storage = t.untyped_storage()
        seen[storage.data_ptr()] = storage.nbytes()
    return sum(seen.values())


def fp8_config(vllm_config):
    """The target's own FP8 block config when it has one, else the same format built by hand."""
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    config = getattr(vllm_config, "quant_config", None)
    if isinstance(config, Fp8Config) and list(config.weight_block_size or []) == [
        BLOCK,
        BLOCK,
    ]:
        return copy(config)
    return Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[BLOCK, BLOCK],
    )


@contextmanager
def default_dtype(dtype):
    """`Fp8LinearMethod.__init__` takes its kernel out_dtype from the default dtype, which the server's loader sets to the model dtype."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@contextmanager
def forced_kernel(kernel_class):
    """Make `Fp8LinearMethod.create_weights` pick `kernel_class` (used to compare kernel backends)."""
    from vllm.model_executor.layers.quantization import fp8

    if kernel_class is None:
        yield
        return
    original = fp8.init_fp8_linear_kernel

    def force(**kwargs):
        return original(**kwargs, force_kernel=kernel_class)

    fp8.init_fp8_linear_kernel = force
    try:
        yield
    finally:
        fp8.init_fp8_linear_kernel = original


def convert(layer: torch.nn.Module, vllm_config, force_kernel=None) -> tuple[int, int]:
    """Replace `layer.weight` (BF16 [N, K]) with FP8 parameters and a Fp8LinearMethod. Returns (before, after) bytes.

    The new method's `process_weights_after_loading` has not run: the loader loop runs it next.
    """
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod

    weight = layer.weight.data
    n, k = weight.shape
    quantized, scales = quantize_block(weight)
    before = storage_bytes(weight)
    kept = {
        name: getattr(layer, name)
        for name in (
            "logical_widths",
            "input_size_per_partition",
            "output_size_per_partition",
        )
        if hasattr(layer, name)
    }
    del layer.weight
    del weight
    # The shapes were checked above; the pin's TP validation would need an initialized process group.
    layer.allow_fp8_block_shape_mismatch = True
    try:
        with (
            set_current_vllm_config(vllm_config),
            forced_kernel(force_kernel),
            torch.device(quantized.device),
            default_dtype(torch.bfloat16),
        ):
            method = Fp8LinearMethod(fp8_config(vllm_config))
            method.create_weights(
                layer, k, [n], k, n, torch.bfloat16, weight_loader=None
            )
    finally:
        del layer.allow_fp8_block_shape_mismatch
    for name, value in kept.items():
        setattr(layer, name, value)
    layer.weight.data = quantized
    layer.weight_scale_inv.data = scales
    layer.quant_method = method
    return before, storage_bytes(quantized, scales)


class Counter:
    def __init__(self):
        self.layers = 0
        self.skipped = 0
        self.by_leaf: dict[str, int] = {}
        self.kernels: dict[str, int] = {}
        self.before = 0
        self.after = 0
        self.allocated_start = torch.cuda.memory_allocated()

    def report(self) -> dict:
        return dict(
            mode=os.environ.get("SOM_DENSE_FP8", ""),
            draft=os.environ.get("SOM_DRAFT_FP8", "") if draft_enabled() else "",
            lm_head=lmhead_enabled(),
            draft_lm_head=draft_head_enabled(),
            pid=os.getpid(),
            layers=self.layers,
            by_leaf=dict(sorted(self.by_leaf.items())),
            kernels=dict(sorted(self.kernels.items())),
            skipped_layers=self.skipped,
            weight_bytes_before=self.before,
            weight_bytes_after=self.after,
            cuda_allocated_delta=torch.cuda.memory_allocated() - self.allocated_start,
        )


_COUNTER: Counter | None = None


def unquantized_bf16(module) -> bool:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    weight = getattr(module, "weight", None)
    return (
        isinstance(getattr(module, "quant_method", None), UnquantizedLinearMethod)
        and weight is not None
        and weight.dim() == 2
        and weight.dtype == torch.bfloat16
    )


def selected(model, name: str, module) -> str | None:
    """The counter key when `module` is a BF16 dense projection an enabled knob converts, else None.

    Target dense projections are keyed by leaf, drafter ones as `draft.<leaf>`.
    """
    leaf = name.rsplit(".", 1)[-1]
    kind = type(model).__name__
    if kind in TARGET_MODELS:
        if any(x in name for x in ("mtp", "draft", "visual")):
            return None
        if os.environ.get("SOM_DENSE_FP8") and leaf in MODES[mode()]:
            return leaf if unquantized_bf16(module) else None
        if lmhead_enabled() and leaf == HEAD_LEAF:
            return leaf if selected_head(module) else None
    elif kind in DRAFT_MODELS and leaf in draft_leaves():
        return f"draft.{leaf}" if unquantized_bf16(module) else None
    return None


def selected_head(module, vllm_config=None) -> bool:
    """The target's tied-or-not BF16 head, which carries an embedding quant method, not a linear one."""
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    weight = getattr(module, "weight", None)
    if (
        not isinstance(module, ParallelLMHead)
        or not isinstance(module.quant_method, UnquantizedEmbeddingMethod)
        or weight is None
        or weight.dim() != 2
        or weight.dtype != torch.bfloat16
    ):
        return False
    head_dtype = (vllm_config or get_current_vllm_config()).model_config.head_dtype
    if head_dtype != torch.bfloat16:
        raise RuntimeError(f"SOM_LMHEAD_FP8 needs a bfloat16 head, got {head_dtype}")
    return True


def separate_head(head):
    """A shallow copy of `head` with its own parameter table, so converting it leaves `head` untouched.

    The copy's weight is a new Parameter over the same storage: no BF16 is duplicated, and
    `convert` only drops the copy's reference.
    """
    clone = copy(head)
    clone._parameters = dict(head._parameters)
    clone._buffers = dict(head._buffers)
    clone._modules = dict(head._modules)
    clone._parameters["weight"] = torch.nn.Parameter(
        head.weight.data, requires_grad=False
    )
    return clone


def attach_draft_head(model, target_head, vllm_config) -> bool:
    """SOM_LMHEAD_FP8=draft: give the drafter its own FP8 copy of the target's BF16 head. True: attached.

    Called at the end of `load_dflash_model`, after the drafter shared `target_head`. The target's head is
    not modified.
    """
    global _COUNTER
    from vllm.config import set_current_vllm_config

    if not draft_head_enabled():
        return False
    if model.lm_head is not target_head:
        raise RuntimeError(
            "SOM_LMHEAD_FP8=draft needs the drafter to share the target head"
        )
    if not selected_head(target_head, vllm_config):
        raise RuntimeError("SOM_LMHEAD_FP8=draft needs a BF16 target ParallelLMHead")
    speculative = vllm_config.speculative_config
    if speculative.draft_model_config.dtype != vllm_config.model_config.dtype:
        raise RuntimeError("SOM_LMHEAD_FP8=draft needs the draft in the target's dtype")
    if getattr(speculative, "prefill_context_kv_only", False):
        raise RuntimeError(
            "SOM_LMHEAD_FP8=draft is incompatible with prefill_context_kv_only"
        )
    n, k = target_head.weight.shape
    if n % BLOCK or k % BLOCK:
        raise RuntimeError(
            f"SOM_LMHEAD_FP8=draft head {n}x{k} is not a whole number of blocks"
        )
    clone = separate_head(target_head)
    before, after = convert(clone, vllm_config)
    with set_current_vllm_config(vllm_config):
        clone.quant_method.process_weights_after_loading(clone)
    model.lm_head = clone
    if _COUNTER is None:
        _COUNTER = Counter()
    _COUNTER.layers += 1
    _COUNTER.by_leaf["draft.lm_head"] = _COUNTER.by_leaf.get("draft.lm_head", 0) + 1
    kernel = type(clone.quant_method.fp8_linear).__name__
    _COUNTER.kernels[kernel] = _COUNTER.kernels.get(kernel, 0) + 1
    # `before` is storage shared with the target: not extra memory.
    _COUNTER.before += before
    _COUNTER.after += after
    print("SOM_DENSE_FP8 " + json.dumps(_COUNTER.report(), sort_keys=True), flush=True)
    return True


def apply(model, name: str, module) -> bool:
    """Called before each module's quant method runs in process_weights_after_loading. True: converted."""
    global _COUNTER
    from vllm.config import get_current_vllm_config

    leaf = selected(model, name, module)
    if leaf is None:
        return False
    if _COUNTER is None:
        _COUNTER = Counter()
    n, k = module.weight.shape
    if n % BLOCK or k % BLOCK:
        _COUNTER.skipped += 1
        print(f"SOM_DENSE_FP8 skip {name} shape {n}x{k}", flush=True)
        return False
    before, after = convert(module, get_current_vllm_config())
    _COUNTER.layers += 1
    _COUNTER.by_leaf[leaf] = _COUNTER.by_leaf.get(leaf, 0) + 1
    kernel = type(module.quant_method.fp8_linear).__name__
    _COUNTER.kernels[kernel] = _COUNTER.kernels.get(kernel, 0) + 1
    _COUNTER.before += before
    _COUNTER.after += after
    # The last line of a pid is its running total.
    print("SOM_DENSE_FP8 " + json.dumps(_COUNTER.report(), sort_keys=True), flush=True)
    return True
