"""CPU tests for the opt-in MXFP4 encode cache (som_mx4_cache.py). Loads the modules by path: no GPU, no engine."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

QUANT = (
    Path(__file__).parents[2] / "vllm" / "model_executor" / "layers" / "quantization"
)


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, QUANT / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fq4 = _load("fq4", "som_fq4.py")
cache = _load("som_mx4_cache_under_test", "som_mx4_cache.py")
# som_mx4 imports its cache through the vllm package path, which would pull in all of vllm; stub it.
sys.modules.setdefault("vllm", type(sys)("vllm"))
for _name in (
    "vllm.model_executor",
    "vllm.model_executor.layers",
    "vllm.model_executor.layers.quantization",
):
    sys.modules.setdefault(_name, type(sys)(_name))
sys.modules["vllm.model_executor.layers.quantization"].som_mx4_cache = cache
mx4 = _load("som_mx4_under_test", "som_mx4.py")


def _layer(seed: int = 0, experts: int = 3):
    g = torch.Generator().manual_seed(seed)
    n, k = 128, 256
    w13 = (torch.randn(experts, 2 * n, k, generator=g) * 3).to(torch.float8_e4m3fn)
    w2 = (torch.randn(experts, k, n, generator=g) * 3).to(torch.float8_e4m3fn)
    s13 = torch.rand(experts, 2 * n // 128, k // 128, generator=g) + 0.5
    s2 = torch.rand(experts, k // 128, n // 128, generator=g) + 0.5
    return w13, s13, w2, s2


def _run(layer, name="model.layers.0.mlp.experts", scale="mse"):
    settings = dict(scale=scale, group=mx4.GROUP)
    return cache.cached_encode(name, settings, *layer, mx4.encode_experts)


def _equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.fixture
def cache_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SOM_MX4_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("SOM_MX4_SCALE", "mse")
    return tmp_path


def test_unset_is_plain_encode(monkeypatch, tmp_path):
    monkeypatch.delenv("SOM_MX4_CACHE_DIR", raising=False)
    layer = _layer()
    expected = (*mx4.encode_experts(*layer[:2]), *mx4.encode_experts(*layer[2:]))
    assert _equal(_run(layer), expected)
    assert not list(tmp_path.iterdir())


def test_hit_is_bit_identical_and_skips_encode(cache_env):
    layer = _layer()
    fresh = _run(layer)
    assert len(list(cache_env.glob("*.safetensors"))) == 1

    def boom(*args):
        raise AssertionError("encode ran on a cache hit")

    hit = cache.cached_encode(
        "model.layers.0.mlp.experts", dict(scale="mse", group=mx4.GROUP), *layer, boom
    )
    assert _equal(fresh, hit)


def test_cached_matches_direct_encoding(cache_env):
    layer = _layer()
    direct = (*mx4.encode_experts(*layer[:2]), *mx4.encode_experts(*layer[2:]))
    _run(layer)  # miss, writes
    assert _equal(_run(layer), direct)  # hit, reads


def test_key_changes_miss(cache_env):
    layer = _layer()
    _run(layer)
    _run(layer, scale="ceil")  # different setting
    _run(layer, name="model.layers.1.mlp.experts")  # different layer
    _run(_layer(seed=1))  # different weights
    assert len(list(cache_env.glob("*.safetensors"))) == 4


def test_cache_id_and_code_change_miss(cache_env, monkeypatch):
    layer = _layer()
    _run(layer)
    monkeypatch.setenv("SOM_MX4_CACHE_ID", "revision-b")
    _run(layer)
    monkeypatch.delenv("SOM_MX4_CACHE_ID")
    monkeypatch.setattr(cache, "code_fingerprint", lambda: "other-code")
    _run(layer)
    assert len(list(cache_env.glob("*.safetensors"))) == 3


def test_corrupt_file_is_re_encoded(cache_env):
    layer = _layer()
    fresh = _run(layer)
    (path,) = cache_env.glob("*.safetensors")
    path.write_bytes(path.read_bytes()[:100])  # truncated
    assert _equal(_run(layer), fresh)
    assert _equal(_run(layer), fresh)  # rewritten and valid again


def test_no_temporary_files_left(cache_env):
    _run(_layer())
    assert [p.name for p in cache_env.iterdir() if p.name.startswith(".")] == []
