"""Opt-in on-disk cache of the MXFP4 expert encoding done by som_mx4.py (SOM_MX4_CACHE_DIR=<dir>).

The FP8 -> MXFP4 encode (with SOM_MX4_SCALE=mse a per-group scale search) is pure and deterministic, but it
re-runs at every engine load. With SOM_MX4_CACHE_DIR set, each converted layer's encoded tensors (packed
nibbles and E8M0 scales for w13 and w2, as produced by `encode_experts`, before the Humming layout
conversion) are stored in one safetensors file per layer and rank, and loaded back on later runs. Unset:
nothing here runs and behaviour is unchanged.

A file is used only if its recorded key matches. The key covers:
  - the encode code (sha256 of som_fq4.py and som_mx4.py),
  - SOM_MX4_SCALE and the optional SOM_MX4_CACHE_ID (set it to the checkpoint's snapshot id or revision),
  - layer name, distributed rank and world size, tensor shapes and dtypes,
  - a fingerprint of the input FP8 weights and scales (per-expert byte sums plus strided samples). This is
    a staleness guard, not a cryptographic hash: set SOM_MX4_CACHE_ID when the checkpoint can change.
A missing, truncated, mismatching or unreadable file falls back to encoding and is rewritten. Files are
written to a temporary name and renamed, so a reader never sees a partial file.
"""

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

import torch

CACHE_DIR_ENV = "SOM_MX4_CACHE_DIR"
CACHE_ID_ENV = "SOM_MX4_CACHE_ID"
SAMPLE_STRIDE = 4099  # prime, so samples do not line up with row or block boundaries
NAMES = ("p13", "e13", "p2", "e2")


def cache_dir() -> Path | None:
    value = os.environ.get(CACHE_DIR_ENV)
    return Path(value) if value else None


def code_fingerprint() -> str:
    """Digest of the source files that define the encoding."""
    here = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ("som_fq4.py", "som_mx4.py"):
        digest.update((here / name).read_bytes())
    return digest.hexdigest()


def rank_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


def tensor_fingerprint(t: torch.Tensor) -> str:
    """Per-expert byte sums plus strided byte samples of `t` [E, ...], hashed."""
    raw = t.detach().contiguous().view(torch.uint8).reshape(t.shape[0], -1)
    sums = raw.sum(dim=1, dtype=torch.int64).cpu()
    samples = raw[:, ::SAMPLE_STRIDE].cpu()
    digest = hashlib.sha256()
    digest.update(str((tuple(t.shape), str(t.dtype))).encode())
    digest.update(sums.numpy().tobytes())
    digest.update(samples.numpy().tobytes())
    return digest.hexdigest()


def layer_key(layer_name: str, settings: dict, inputs: tuple[torch.Tensor, ...]) -> dict:
    rank, world = rank_world()
    return dict(
        code=code_fingerprint(),
        settings=settings,
        cache_id=os.environ.get(CACHE_ID_ENV, ""),
        layer=layer_name,
        rank=rank,
        world=world,
        inputs=[tensor_fingerprint(t) for t in inputs],
    )


def file_path(directory: Path, key: dict) -> Path:
    name = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:32]
    return directory / f"{name}.safetensors"


def expected_shapes(w13: torch.Tensor, w2: torch.Tensor) -> dict[str, tuple[int, ...]]:
    return dict(
        p13=(*w13.shape[:-1], w13.shape[-1] // 2),
        e13=(*w13.shape[:-1], w13.shape[-1] // 32),
        p2=(*w2.shape[:-1], w2.shape[-1] // 2),
        e2=(*w2.shape[:-1], w2.shape[-1] // 32),
    )


def load(path: Path, key: dict, shapes: dict, device) -> tuple[torch.Tensor, ...] | None:
    """The cached tensors on `device`, or None if absent, mismatching or unreadable."""
    from safetensors import safe_open

    if not path.is_file():
        return None
    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if json.loads((f.metadata() or {}).get("key", "null")) != key:
                return None
            tensors = tuple(f.get_tensor(name) for name in NAMES)
    except Exception as error:  # truncated or corrupt file: encode again
        print(f"SOM_MX4_CACHE unreadable {path.name}: {error!r}", flush=True)
        return None
    for name, t in zip(NAMES, tensors):
        if t.dtype != torch.uint8 or tuple(t.shape) != shapes[name]:
            return None
    return tuple(t.to(device) for t in tensors)


def save(path: Path, key: dict, tensors: tuple[torch.Tensor, ...]) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        save_file(
            {n: t.contiguous().cpu() for n, t in zip(NAMES, tensors)},
            str(temporary),
            metadata={"key": json.dumps(key, sort_keys=True)},
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cached_encode(
    layer_name: str,
    settings: dict,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    encode: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(p13, e13, p2, e2) for the layer: from the cache if valid, else `encode` (and then stored)."""
    directory = cache_dir()
    if directory is None:
        p13, e13 = encode(w13, s13)
        p2, e2 = encode(w2, s2)
        return p13, e13, p2, e2
    key = layer_key(layer_name, settings, (w13, s13, w2, s2))
    path = file_path(directory, key)
    hit = load(path, key, expected_shapes(w13, w2), w13.device)
    if hit is not None:
        print(f"SOM_MX4_CACHE hit {layer_name}", flush=True)
        return hit
    p13, e13 = encode(w13, s13)
    p2, e2 = encode(w2, s2)
    try:
        save(path, key, (p13, e13, p2, e2))
    except OSError as error:  # a full or read-only cache dir must not fail the load
        print(f"SOM_MX4_CACHE write failed {layer_name}: {error!r}", flush=True)
    else:
        print(f"SOM_MX4_CACHE miss {layer_name}", flush=True)
    return p13, e13, p2, e2
