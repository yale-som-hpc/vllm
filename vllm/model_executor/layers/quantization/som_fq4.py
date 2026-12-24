"""Fake-quantize routed-expert weights to 4 bits and store them back as FP8 block-128 (SOM_EXPERT_FQ4).

Accuracy experiment only: weights go FP8 -> fp32 (block scales) -> 4-bit round to nearest even ->
fp32 -> FP8 block-128, so the existing FP8 MoE kernels run unchanged and only numerics change.
Schemes (all group along K, the last dim):
  mxfp4    E2M1 values, shared power-of-two (E8M0) scale per 32. SOM_MX4_SCALE=ceil (default): the
           smallest power of two with amax/scale <= 6, so nothing clips; =mse: best of ceil, ceil-1,
           ceil-2 by block squared error (see mxfp4_scale). SOM_MX4_KEEP_FP8=<layers> leaves those
           layers FP8.
  nvfp4    E2M1 values, FP8 E4M3 scale per 16 times one fp32 scale per expert tensor (amax/(6*448)).
  int4g128 symmetric int4 in [-7, 7], fp32 scale amax/7 per 128.
Needs only torch. `apply` is hooked into Fp8MoEMethod.process_weights_after_loading. Stdlib-only imports besides torch.
"""

import json
import os
import re

import torch

SCHEMES = {"mxfp4": 32, "nvfp4": 16, "int4g128": 128}
BLOCK = 128
FP8_MAX = 448.0
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints between neighbouring E2M1 values. Ties go to the even mantissa code, i.e. up only when
# the lower neighbour's code is odd (0.75, 1.75, 3.5).
E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
E2M1_TIES_UP = (0.75, 1.75, 3.5)
EXPERT_CHUNK = 8
# SOM_MX4_SCALE: how the per-32 E8M0 scale is chosen. ceil never clips; mse is MSE-optimal scale search.
SCALE_MODES = ("ceil", "mse")
MSE_CANDIDATES = 3  # exponents ceil, ceil-1, ceil-2


def e2m1_round(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest E2M1 value (ties to even code). Magnitudes above 6 saturate."""
    grid = x.new_tensor(E2M1)
    magnitude = x.abs().clamp(max=6.0)
    index = torch.bucketize(magnitude, x.new_tensor(E2M1_MIDPOINTS))  # ties round down
    index = index + torch.isin(magnitude, x.new_tensor(E2M1_TIES_UP)).long()
    return grid[index] * torch.sign(x)


def _groups(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.shape[-1] % size:
        raise ValueError(f"K={x.shape[-1]} is not a multiple of group size {size}")
    return x.reshape(*x.shape[:-1], x.shape[-1] // size, size)


def _safe(scale: torch.Tensor) -> torch.Tensor:
    return torch.where(scale > 0, scale, torch.ones_like(scale))


def scale_mode() -> str:
    mode = os.environ.get("SOM_MX4_SCALE") or "ceil"
    if mode not in SCALE_MODES:
        raise RuntimeError(f"SOM_MX4_SCALE must be ceil or mse, got {mode!r}")
    return mode


def keep_fp8_layers() -> frozenset[int]:
    """Layer indices from SOM_MX4_KEEP_FP8 (comma list) that stay FP8 instead of 4-bit."""
    text = os.environ.get("SOM_MX4_KEEP_FP8") or ""
    try:
        return frozenset(int(part) for part in text.split(",") if part.strip())
    except ValueError:
        raise RuntimeError(
            f"SOM_MX4_KEEP_FP8 must be comma-separated layer indices, got {text!r}"
        ) from None


def layer_index(name: str) -> int | None:
    found = re.search(r"layers\.(\d+)\.", name)
    return int(found.group(1)) if found else None


def mxfp4_scale(g: torch.Tensor, mode: str) -> torch.Tensor:
    """E8M0 (power-of-two) scale per group of 32 for `g` [..., groups, 32]; shape [..., groups, 1].

    ceil: smallest power of two with amax/scale <= 6, so nothing clips (OCP MX reference rule).
    mse: per group, the best of exponents ceil, ceil-1, ceil-2 by squared error after E2M1 rounding;
    smaller scales clip the largest values but resolve the rest better (MSE-optimal scale selection,
    the usual MXFP4 PTQ refinement of the amax rule). Ties go to the larger scale.
    """
    if mode not in SCALE_MODES:
        raise ValueError(f"scale mode must be one of {', '.join(SCALE_MODES)}")
    amax = g.abs().amax(-1, keepdim=True)
    best = torch.exp2(torch.ceil(torch.log2(_safe(amax) / 6.0)))
    if mode == "mse":
        best_error = (e2m1_round(g / best) * best - g).pow(2).sum(-1, keepdim=True)
        for drop in range(1, MSE_CANDIDATES):
            scale = torch.exp2(torch.ceil(torch.log2(_safe(amax) / 6.0)) - drop)
            error = (e2m1_round(g / scale) * scale - g).pow(2).sum(-1, keepdim=True)
            better = error < best_error
            best = torch.where(better, scale, best)
            best_error = torch.where(better, error, best_error)
    return torch.where(amax > 0, best, torch.ones_like(best))


def fake_quant(x: torch.Tensor, scheme: str, scale: str | None = None) -> torch.Tensor:
    """4-bit round trip of fp32 `x` [..., N, K]; the last two dims are one expert tensor.

    `scale` overrides SOM_MX4_SCALE for mxfp4 (the checks compare both on the same weights).
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {', '.join(SCHEMES)}")
    if x.dtype != torch.float32:
        raise ValueError("fake_quant takes fp32")
    g = _groups(x, SCHEMES[scheme])
    amax = g.abs().amax(-1, keepdim=True)
    if scheme == "mxfp4":
        step = mxfp4_scale(g, scale or scale_mode())
        out = e2m1_round(g / step) * step
    elif scheme == "nvfp4":
        tensor_amax = x.abs().amax((-2, -1), keepdim=True).unsqueeze(-1)
        tensor_scale = _safe(tensor_amax / (6.0 * FP8_MAX))
        group_scale = (amax / 6.0 / tensor_scale).to(torch.float8_e4m3fn).float()
        scale = _safe(group_scale) * tensor_scale
        out = e2m1_round(g / scale) * scale
    else:
        scale = _safe(amax / 7.0)
        out = torch.round(g / scale).clamp(-7, 7) * scale
    return out.reshape(x.shape)


def block_scales_to_elements(scale: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Expand [.., ceil(N/128), ceil(K/128)] block scales to [.., N, K]."""
    expanded = scale.repeat_interleave(BLOCK, -2).repeat_interleave(BLOCK, -1)
    return expanded[..., :rows, :cols]


def dequant_fp8_block(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return weight.float() * block_scales_to_elements(
        scale.float(), weight.shape[-2], weight.shape[-1]
    )


def quant_fp8_block(x: torch.Tensor, old_scale: torch.Tensor):
    """FP8 E4M3 128x128 block quantization of fp32 `x` [.., N, K]; returns (fp8, scale)."""
    rows, cols = x.shape[-2:]
    if rows % BLOCK or cols % BLOCK:
        raise ValueError(f"expert tensor {rows}x{cols} is not 128-aligned")
    blocks = x.reshape(*x.shape[:-2], rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
    amax = blocks.abs().amax((-3, -1))
    scale = torch.where(amax > 0, amax / FP8_MAX, old_scale.float())
    elements = block_scales_to_elements(scale, rows, cols)
    return (x / elements).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale


def _norm_ratio(error: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Frobenius relative error per expert tensor [E]."""
    top = error.pow(2).sum((-2, -1)).sqrt()
    bottom = reference.pow(2).sum((-2, -1)).sqrt()
    return top / bottom.clamp(min=1e-30)


def roundtrip(weight: torch.Tensor, scale: torch.Tensor, scheme: str):
    """FP8 weight + block scales -> 4-bit -> FP8 block. Returns (fp8, scale, errors).

    errors holds per-expert-tensor relative errors: `fq4` (4-bit vs original), `requant` (extra
    FP8 re-quantization vs the 4-bit values) and `total` (stored result vs original).
    """
    original = dequant_fp8_block(weight, scale)
    four_bit = fake_quant(original, scheme)
    stored, new_scale = quant_fp8_block(four_bit, scale)
    final = dequant_fp8_block(stored, new_scale)
    errors = dict(
        fq4=_norm_ratio(four_bit - original, original),
        requant=_norm_ratio(final - four_bit, four_bit),
        total=_norm_ratio(final - original, original),
    )
    return stored, new_scale, errors


class Counter:
    def __init__(self, scheme: str):
        self.scheme = scheme
        self.layers = 0
        self.tensors = 0
        self.skipped = 0
        self.kept_fp8: list[int] = []
        self.sums = dict(fq4=0.0, requant=0.0, total=0.0)
        self.maxes = dict(fq4=0.0, requant=0.0, total=0.0)

    def add(self, errors: dict[str, torch.Tensor]) -> None:
        for key, values in errors.items():
            self.sums[key] += float(values.sum())
            self.maxes[key] = max(self.maxes[key], float(values.max()))

    def report(self) -> dict:
        n = max(self.tensors, 1)
        return dict(
            scheme=self.scheme,
            pid=os.getpid(),
            layers=self.layers,
            tensors=self.tensors,
            skipped_layers=self.skipped,
            scale=scale_mode(),
            keep_fp8=sorted(self.kept_fp8),
            rel_err_mean=self.sums["fq4"] / n,
            rel_err_max=self.maxes["fq4"],
            fp8_requant_rel_err_mean=self.sums["requant"] / n,
            fp8_requant_rel_err_max=self.maxes["requant"],
            total_rel_err_mean=self.sums["total"] / n,
            total_rel_err_max=self.maxes["total"],
        )


_COUNTER: Counter | None = None


def _routed_slots(layer) -> int:
    """Local routed experts: fused shared-expert slots sit after them and stay untouched."""
    fused = getattr(layer.expert_map_manager, "num_fused_shared_experts", 0)
    return layer.w13_weight.shape[0] - fused


def apply(method, layer) -> None:
    """Called at the top of Fp8MoEMethod.process_weights_after_loading, before kernel conversion."""
    global _COUNTER
    scheme = os.environ["SOM_EXPERT_FQ4"]
    if _COUNTER is None:
        _COUNTER = Counter(scheme)
    name = str(getattr(layer, "layer_name", ""))
    if "mtp" in name or "draft" in name:
        _COUNTER.skipped += 1
        print(f"SOM_EXPERT_FQ4 skip {name}", flush=True)
        return
    if layer_index(name) in keep_fp8_layers():
        _COUNTER.kept_fp8.append(layer_index(name))
        print(f"SOM_EXPERT_FQ4 keep FP8 {name}", flush=True)
        return
    if (
        not method.block_quant
        or list(method.weight_block_size) != [BLOCK, BLOCK]
        or layer.w13_weight.dtype != torch.float8_e4m3fn
    ):
        raise RuntimeError(f"SOM_EXPERT_FQ4 needs FP8 block-128 experts: {name}")
    routed = _routed_slots(layer)
    for prefix in ("w13", "w2"):
        weight = getattr(layer, f"{prefix}_weight").data
        scale = getattr(layer, f"{prefix}_{method.weight_scale_name}").data
        for start in range(0, routed, EXPERT_CHUNK):
            stop = min(start + EXPERT_CHUNK, routed)
            stored, new_scale, errors = roundtrip(
                weight[start:stop], scale[start:stop], scheme
            )
            weight[start:stop].copy_(stored)
            scale[start:stop].copy_(new_scale)
            _COUNTER.tensors += stop - start
            _COUNTER.add(errors)
    _COUNTER.layers += 1
    # The last line of a pid is its running total.
    print("SOM_EXPERT_FQ4 " + json.dumps(_COUNTER.report(), sort_keys=True), flush=True)
