"""Serve routed experts as real MXFP4 through the pin's Humming MoE backend (SOM_EXPERT_MX4=1).

At weight-load time each routed-expert layer's FP8 block-128 weights go FP8 -> fp32 -> MXFP4 (E2M1 values,
power-of-two E8M0 scale per 32 along K, same rounding as `mxfp4` in som_fq4.py), then through the Humming
indexed W4A8 path (MXFP4 weights x FP8 block-128 activations, the default), or with
SOM_MX4_ACT=bf16 the indexed W4A16 path (BF16 activations, activation key None, as the bench's
`humming_indexed_w4a16`). SOM_MX4_ACT=fp8 (default) is the W4A8 path. The FP8
expert parameters are deleted so their storage is freed (`replace_parameter` would keep it). Shared
experts, attention and the drafter/MTP experts stay as they were.

With SOM_MX4_CACHE_DIR set the encoded tensors are cached on disk (som_mx4_cache.py).

`apply` is hooked into Fp8MoEMethod.process_weights_after_loading (som_fq4.py supplies the rounding). Prints one running-total
`SOM_MX4 {...}` line per converted layer.
"""

import json
import os

import torch

try:
    import fq4
except ImportError:  # installed beside this file inside vllm
    from vllm.model_executor.layers.quantization import som_fq4 as fq4
from vllm.model_executor.layers.quantization import som_mx4_cache as cache

GROUP = 32
EXPERT_CHUNK = 8
# SOM_MX4_ACT value -> (backend label, quant_utils activation key name).
ACTIVATIONS = {
    "fp8": ("humming_indexed_w4a8", "kFp8Dynamic128Sym"),
    "bf16": ("humming_indexed_w4a16", None),
}


def act_mode() -> str:
    mode = os.environ.get("SOM_MX4_ACT") or "fp8"
    if mode not in ACTIVATIONS:
        raise RuntimeError(f"SOM_MX4_ACT must be fp8 or bf16, got {mode!r}")
    return mode


def mxfp4_encode(x: torch.Tensor):
    """fp32 [..., N, K] -> (packed uint8 [..., N, K/2], E8M0 uint8 [..., N, K/32], dequant bf16).

    Same scale rule (SOM_MX4_SCALE) and rounding as fq4.fake_quant(scheme="mxfp4"). Low nibble is the even-K element,
    nibble = sign<<3 | E2M1 magnitude index. The bf16 dequant is exact (one mantissa bit times 2^k).
    """
    g = fq4._groups(x, GROUP)
    scale = fq4.mxfp4_scale(g, fq4.scale_mode())
    q = fq4.e2m1_round(g / scale)
    index = torch.bucketize(q.abs(), q.new_tensor(fq4.E2M1_MIDPOINTS))
    code = (index + 8 * (q < 0)).to(torch.uint8).reshape(*x.shape[:-1], -1, 2)
    packed = code[..., 0] | (code[..., 1] << 4)
    exponent = (torch.log2(scale).round() + 127).clamp(0, 254).to(torch.uint8)
    dequant = (q * scale).reshape(x.shape).to(torch.bfloat16)
    return packed.contiguous(), exponent.squeeze(-1).contiguous(), dequant


def encode_experts(weight: torch.Tensor, scale: torch.Tensor):
    """FP8 block-128 [E, N, K] + scales -> (packed [E, N, K/2], E8M0 [E, N, K/32]), chunked over experts."""
    packed, exponent = [], []
    for start in range(0, weight.shape[0], EXPERT_CHUNK):
        sel = slice(start, start + EXPERT_CHUNK)
        p, e, _ = mxfp4_encode(fq4.dequant_fp8_block(weight[sel], scale[sel]))
        packed.append(p)
        exponent.append(e)
    return torch.cat(packed), torch.cat(exponent)


def storage_bytes(*tensors: torch.Tensor) -> int:
    """Bytes of the distinct storages behind `tensors`."""
    seen = {}
    for t in tensors:
        storage = t.untyped_storage()
        seen[storage.data_ptr()] = storage.nbytes()
    return sum(seen.values())


class Counter:
    def __init__(self):
        self.layers = 0
        self.tensors = 0
        self.skipped = 0
        self.kept_fp8: list[int] = []
        self.before = 0
        self.after = 0
        self.allocated_start = torch.cuda.memory_allocated()

    def report(self) -> dict:
        return dict(
            backend=ACTIVATIONS[act_mode()][0],
            act=act_mode(),
            pid=os.getpid(),
            layers=self.layers,
            tensors=self.tensors,
            skipped_layers=self.skipped,
            scale=fq4.scale_mode(),
            keep_fp8=sorted(self.kept_fp8),
            weight_bytes_before=self.before,
            weight_bytes_after=self.after,
            cuda_allocated_delta=torch.cuda.memory_allocated() - self.allocated_start,
        )


_COUNTER: Counter | None = None


def skipped(layer) -> bool:
    name = str(getattr(layer, "layer_name", ""))
    return "mtp" in name or "draft" in name


def check_layer(method, layer) -> None:
    name = str(getattr(layer, "layer_name", ""))
    if (
        not method.block_quant
        or list(method.weight_block_size) != [fq4.BLOCK, fq4.BLOCK]
        or layer.w13_weight.dtype != torch.float8_e4m3fn
    ):
        raise RuntimeError(f"SOM_EXPERT_MX4 needs FP8 block-128 experts: {name}")
    if getattr(layer.expert_map_manager, "num_fused_shared_experts", 0):
        raise RuntimeError(
            f"SOM_EXPERT_MX4 does not handle fused shared experts: {name}"
        )
    if method.moe.moe_parallel_config.use_ep:
        # Humming picks the grouped GEMM under EP; this arm benchmarked and wires only the indexed one.
        raise RuntimeError(f"SOM_EXPERT_MX4 supports no expert parallelism: {name}")
    if method.is_monolithic:
        raise RuntimeError(f"SOM_EXPERT_MX4 needs a modular FP8 MoE kernel: {name}")


def humming_parts():
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
    from vllm.model_executor.layers.quantization.utils import quant_utils

    key_name = ACTIVATIONS[act_mode()][1]
    act_key = getattr(quant_utils, key_name) if key_name else None
    return Mxfp4MoeBackend.HUMMING, HummingIndexedExperts, act_key


def convert(method, layer) -> tuple[int, int, int]:
    """Replace the layer's FP8 experts and kernel with Humming MXFP4. Returns (tensors, before, after)."""
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        convert_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_kernel,
        make_mxfp4_moe_quant_config,
    )

    backend, experts_cls, act_key = humming_parts()
    scale_name = method.weight_scale_name
    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    s13 = getattr(layer, f"w13_{scale_name}").data
    s2 = getattr(layer, f"w2_{scale_name}").data
    tensors = w13.shape[0] + w2.shape[0]
    before = storage_bytes(w13, w2, s13, s2)
    p13, e13, p2, e2 = cache.cached_encode(
        str(getattr(layer, "layer_name", "")),
        dict(scale=fq4.scale_mode(), group=GROUP),
        w13,
        s13,
        w2,
        s2,
        encode_experts,
    )
    # Drop the FP8 parameters first: replace_parameter copies a smaller tensor into the old storage.
    for name in ("w13_weight", "w2_weight", f"w13_{scale_name}", f"w2_{scale_name}"):
        delattr(layer, name)
    del w13, w2, s13, s2
    for name, value in (
        ("w13_weight", p13),
        ("w2_weight", p2),
        ("w13_weight_scale", e13),
        ("w2_weight_scale", e2),
    ):
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    convert_weight_to_mxfp4_moe_kernel_format(
        backend,
        experts_cls,
        layer,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale,
        layer.w2_weight_scale,
        activation_quant_key=act_key,
        requested_activation_key=act_key,
    )  # installs the Humming-format parameters on `layer`
    del p13, p2, e13, e2
    quant_config = make_mxfp4_moe_quant_config(
        backend,
        layer.w13_weight_scale,
        layer.w2_weight_scale,
        gemm1_alpha=getattr(layer, "swiglu_alpha", None),
        gemm1_beta=getattr(layer, "swiglu_beta", None),
        swiglu_limit=getattr(layer, "swiglu_limit", None),
        layer=layer,
        moe_config=method.moe,
        activation_key=act_key,
    )
    method.moe_quant_config = quant_config
    method.moe_kernel = make_mxfp4_moe_kernel(
        moe_quant_config=quant_config,
        moe_config=method.moe,
        experts_cls=experts_cls,
        mxfp4_backend=backend,
        routing_tables=layer._expert_routing_tables(),
    )
    method.moe_kernel.fused_experts.keep_constants(layer)
    method.moe_kernel.fused_experts.process_weights_after_loading(layer)
    method.accepts_quantized_input = False  # Humming quantizes the activations itself
    after = storage_bytes(
        layer.w13_weight.data,
        layer.w2_weight.data,
        layer.w13_weight_scale.data,
        layer.w2_weight_scale.data,
    )
    return tensors, before, after


_METHOD_CLASSES: dict[type, type] = {}


def mx4_method_class(base: type) -> type:
    """A subclass of the layer's FP8 MoE method class that answers every later query as MXFP4.

    The FP8 scale parameters are gone after conversion, so the FP8 accessors would raise (DeepGEMM warmup
    calls get_fused_moe_quant_config on every layer) and any rebuild would reinstall an FP8 kernel.
    """
    if base not in _METHOD_CLASSES:

        def get_fused_moe_quant_config(self, layer):
            return self.moe_quant_config

        def dequantize_weight(self, layer):
            raise RuntimeError("SOM_EXPERT_MX4 layers hold MXFP4 weights, not FP8")

        def process_weights_after_loading(self, layer):
            """Already converted: a repeat call must not rebuild an FP8 kernel from MXFP4 tensors."""

        _METHOD_CLASSES[base] = type(
            "Mx4" + base.__name__,
            (base,),
            dict(
                get_fused_moe_quant_config=get_fused_moe_quant_config,
                dequantize_weight=dequantize_weight,
                process_weights_after_loading=process_weights_after_loading,
                _init_moe_kernel=lambda self, layer: None,
                supports_eplb=property(lambda self: False),
                som_mx4=True,
            ),
        )
    return _METHOD_CLASSES[base]


def adopt(method) -> None:
    """Swap `method`'s class in place, so every holder of it (layer.quant_method, the MoE runner) agrees."""
    method.__class__ = mx4_method_class(type(method))


def apply(method, layer) -> bool:
    """Called at the top of Fp8MoEMethod.process_weights_after_loading. True: the layer is fully converted."""
    global _COUNTER
    # Fork guard: off unless SOM_EXPERT_MX4=1; unset keeps upstream behaviour.
    if os.environ.get("SOM_EXPERT_MX4") != "1":
        return False
    if _COUNTER is None:
        _COUNTER = Counter()
    if skipped(layer):
        _COUNTER.skipped += 1
        print(f"SOM_MX4 skip {getattr(layer, 'layer_name', '')}", flush=True)
        return False
    index = fq4.layer_index(str(getattr(layer, "layer_name", "")))
    if index in fq4.keep_fp8_layers():
        _COUNTER.kept_fp8.append(index)
        print(f"SOM_MX4 keep FP8 {getattr(layer, 'layer_name', '')}", flush=True)
        return False
    check_layer(method, layer)
    tensors, before, after = convert(method, layer)
    adopt(method)
    torch.cuda.empty_cache()
    _COUNTER.layers += 1
    _COUNTER.tensors += tensors
    _COUNTER.before += before
    _COUNTER.after += after
    # The last line of a pid is its running total.
    print("SOM_MX4 " + json.dumps(_COUNTER.report(), sort_keys=True), flush=True)
    return True
