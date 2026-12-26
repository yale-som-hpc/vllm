# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SOM_FORCED_DECODE: ForcedTokens logits processor (CPU only)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import loader
from vllm.v1.worker.gpu.sample.logits_processor.forced_tokens import ForcedTokens
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext

pytestmark = pytest.mark.cpu_test

VOCAB = 32
EOS = 2
MAX_REQS = 4
PROMPT_LEN = 10


def _processor(monkeypatch):
    monkeypatch.setenv("SOM_FORCED_DECODE", "1")
    req_states = SimpleNamespace(
        device=torch.device("cpu"),
        max_num_reqs=MAX_REQS,
        vocab_size=VOCAB,
        prompt_len=SimpleNamespace(
            gpu=torch.full((MAX_REQS,), PROMPT_LEN, dtype=torch.int32)
        ),
    )
    config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=64))
    return ForcedTokens(config, req_states)


def _params(forced=None, eos=EOS, **kwargs):
    extra = None if forced is None else {"forced_token_ids": forced}
    params = SamplingParams(extra_args=extra, **kwargs)
    params._eos_token_id = eos
    return params


def _add(proc, slot, params):
    modifies = proc.add_request(slot, params)
    proc.apply_staged_writes()
    return modifies


def _ctx(slots, outputs_so_far):
    """One logits row per entry: (slot, number of output tokens before it)."""
    slots_t = torch.tensor(slots, dtype=torch.int32)
    pos = torch.tensor([PROMPT_LEN + o - 1 for o in outputs_so_far])
    return LogitsContext(
        expanded_idx_mapping=slots_t,
        idx_mapping=slots_t,
        idx_mapping_np=np.array(slots, dtype=np.intp),
        expanded_local_pos=torch.zeros(len(slots), dtype=torch.int32),
        input_ids=torch.zeros(len(slots), dtype=torch.int32),
        pos=pos,
        seq_lens_upper_bound_np=np.ones(len(slots), dtype=np.int64),
    )


def _logits(rows):
    torch.manual_seed(0)
    return torch.randn(rows, VOCAB)


def test_forced_sequence_by_position_then_eos(monkeypatch):
    proc = _processor(monkeypatch)
    assert _add(proc, 1, _params([5, 9, 5]))
    got = []
    for step in range(6):
        out = proc.apply(_logits(1), _ctx([1], [step]))
        assert torch.isfinite(out).sum() == 1
        got.append(int(out.argmax()))
    # Recorded tokens, then EOS (and keeps forcing EOS if it is ever sampled past).
    assert got == [5, 9, 5, EOS, EOS, EOS]


def test_mixed_batch_leaves_other_rows_untouched(monkeypatch):
    proc = _processor(monkeypatch)
    assert _add(proc, 0, _params([7, 8]))
    assert not _add(proc, 3, _params())
    logits = _logits(3)
    out = proc.apply(logits.clone(), _ctx([3, 0, 3], [4, 1, 0]))
    assert torch.equal(out[0], logits[0])
    assert torch.equal(out[2], logits[2])
    assert int(out[1].argmax()) == 8 and torch.isfinite(out[1]).sum() == 1


def test_batch_without_forced_requests_is_a_noop(monkeypatch):
    proc = _processor(monkeypatch)
    _add(proc, 0, _params())
    logits = _logits(2)
    assert proc.apply(logits, _ctx([0, 0], [0, 1])) is logits


def test_slot_reuse_clears_previous_forcing(monkeypatch):
    proc = _processor(monkeypatch)
    _add(proc, 2, _params([4]))
    _add(proc, 2, _params())
    logits = _logits(1)
    assert proc.apply(logits.clone(), _ctx([2], [0])).equal(logits)


def test_end_token_fallbacks(monkeypatch):
    proc = _processor(monkeypatch)
    # No EOS (ignore_eos): first stop token, then explicit override.
    _add(proc, 0, _params([6], eos=None, stop_token_ids=[11]))
    assert int(proc.apply(_logits(1), _ctx([0], [1])).argmax()) == 11
    p = _params([6], eos=None)
    p.extra_args["forced_end_token_id"] = 13
    _add(proc, 1, p)
    assert int(proc.apply(_logits(1), _ctx([1], [1])).argmax()) == 13
    # No end token at all: logits are left alone after the recorded tokens.
    _add(proc, 3, _params([6], eos=None))
    logits = _logits(1)
    assert proc.apply(logits.clone(), _ctx([3], [1])).equal(logits)


def test_min_tokens_masking_is_overridden(monkeypatch):
    proc = _processor(monkeypatch)
    _add(proc, 0, _params([EOS]))
    masked = _logits(1)
    masked[0, EOS] = float("-inf")  # what the min_tokens stage does
    assert int(proc.apply(masked, _ctx([0], [0])).argmax()) == EOS


def test_validation():
    ok = _params([1, 2], max_tokens=3)
    ForcedTokens.validate_params(ok)
    ForcedTokens.validate_params(_params())
    for bad in ([], "1,2", [1, -1], [1, True], [1.5]):
        with pytest.raises(ValueError):
            ForcedTokens.validate_params(_params(bad))
    with pytest.raises(ValueError):
        ForcedTokens.validate_params(_params([1, 2, 3], max_tokens=2))


def test_token_id_out_of_vocab_rejected(monkeypatch):
    proc = _processor(monkeypatch)
    with pytest.raises(ValueError):
        proc.add_request(0, _params([VOCAB]))


def test_registration_is_gated_by_env(monkeypatch):
    monkeypatch.delenv("SOM_FORCED_DECODE", raising=False)
    assert ForcedTokens not in loader._load_v2_logitsprocs(None)
    monkeypatch.setenv("SOM_FORCED_DECODE", "1")
    assert ForcedTokens in loader._load_v2_logitsprocs(None)


def _verify_greedy(processed: torch.Tensor, drafts: list[int]) -> list[int]:
    """Reference verification at temperature 0: accept drafts while they equal the
    target argmax of their row; the first mismatch (or the bonus row) emits the
    target argmax. Mirrors the contract of the rejection sampler."""
    out = []
    for row, argmax in enumerate(processed.argmax(-1).tolist()):
        out.append(argmax)
        if row >= len(drafts) or drafts[row] != argmax:
            break
    return out


@pytest.mark.parametrize(
    "drafts, expected",
    [
        ([5, 9, 5], [5, 9, 5, EOS]),  # all match, bonus row is EOS
        ([5, 9, 3], [5, 9, 5]),  # mismatch at row 2 -> forced token
        ([4, 9, 5], [5]),  # mismatch at row 0
        ([], [5]),
    ],
)
def test_spec_decode_rows_each_forced_by_own_position(monkeypatch, drafts, expected):
    proc = _processor(monkeypatch)
    _add(proc, 0, _params([5, 9, 5]))
    rows = len(drafts) + 1
    # Rows of one request carry consecutive positions (draft rows expand it).
    out = proc.apply(_logits(rows), _ctx([0] * rows, list(range(rows))))
    # Every row is one-hot on the recorded token for its position, so a draft is
    # accepted iff it equals that token and the committed output is forced.
    assert _verify_greedy(out, drafts) == expected
