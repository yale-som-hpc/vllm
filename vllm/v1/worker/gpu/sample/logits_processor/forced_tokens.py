# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ForcedTokens: teacher-forced decoding for replaying recorded replies.

The engine runs every decode step for real (forward pass, KV writes, timing),
but the sampled token is forced to the next recorded token. After the last
recorded token the processor forces the end-of-sequence token, so the request
finishes with finish_reason "stop" exactly after the recorded reply.

Enable with env SOM_FORCED_DECODE=1 on the engine (off: not registered, and
`forced_token_ids` is ignored like any unknown extra arg).

Client usage (OpenAI completions or chat; vllm_xargs accepts lists of ints):

    {"model": ..., "prompt": [...prompt token ids...],
     "max_tokens": len(reply) + 1, "temperature": 0,
     "vllm_xargs": {"forced_token_ids": [101, 7, 42, ...]}}

- `max_tokens` must be at least len(forced_token_ids) + 1 for finish_reason
  "stop": the end token is itself the last generated token. With
  max_tokens == len the full reply is produced but the finish is "length".
  Omitting max_tokens is fine when the default cap is large enough.
- The end token is the request's EOS id, else its first stop token id, else
  `vllm_xargs.forced_end_token_id`. The returned token_ids include it. If none
  exists (ignore_eos with no stop ids) nothing is forced past the recorded
  tokens and the request ends by max_tokens.
- Replies longer than SOM_FORCED_DECODE_MAX_LEN (default 16384) are rejected.
- Processor order: it runs after the built-in bias, penalty and bad-word stages
  (so it overrides min_tokens' stop masking) and before temperature, min_p and
  top-k/top-p. Every other row of the batch is untouched, and when no request in
  the batch has forced tokens `apply()` returns immediately without any
  device work; such requests are also not counted as needing logits processing.

Logits of a forced row are -inf everywhere except the forced token (0.0).
Position of a row = (pos + 1 - prompt_len) = number of output tokens generated
before it, so the rule is per logits row, not per request.

Speculative decoding: the rejection sampler's `_verify` calls
`Sampler.apply_sampling_params` on the logits of ALL verification rows (one per
draft token plus the bonus row), passing each row's own `pos`, so this
processor is applied at every verified position. The target distribution at a
forced row is one-hot, so a draft token is accepted only if it equals the
forced token (acceptance probability min(1, p/q) is 1 for the match and 0
otherwise), a mismatch resamples from the residual, which is the forced token,
and the bonus row is the next forced token. The committed output therefore
equals the forced sequence exactly, regardless of the drafter, at any
temperature. Drafts only speed the replay up when they match the recording. The
drafter's own sampling is not forced (it need not be).

Import-light on purpose: the frontend imports this module to validate params.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams

ENV_ENABLE = "SOM_FORCED_DECODE"
ENV_MAX_LEN = "SOM_FORCED_DECODE_MAX_LEN"
DEFAULT_MAX_LEN = 16384
ARG_TOKENS = "forced_token_ids"
ARG_END = "forced_end_token_id"


def forced_decode_enabled() -> bool:
    return os.environ.get(ENV_ENABLE) == "1"


def _max_len() -> int:
    return int(os.environ.get(ENV_MAX_LEN, DEFAULT_MAX_LEN))


def _is_token_id(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


class ForcedTokens(LogitsProcessor):
    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState):
        import torch

        self.req_states = req_states
        self.vocab_size = req_states.vocab_size
        self.max_len = min(_max_len(), vllm_config.model_config.max_model_len)
        n = req_states.max_num_reqs
        # Host copies decide, without a device sync, whether a batch is touched.
        self.forced_len_np = np.zeros(n, dtype=np.int32)
        self.end_token_np = np.full(n, -1, dtype=np.int32)
        self.forced_len = torch.zeros(n, dtype=torch.int32, device=req_states.device)
        self.end_token = torch.full(
            (n,), -1, dtype=torch.int32, device=req_states.device
        )
        # [max_num_reqs, max_len] recorded tokens, allocated on first use.
        self.forced: torch.Tensor | None = None
        self._pending: list[tuple[int, list[int]]] = []
        self._dirty = False

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        extra = sampling_params.extra_args or {}
        if ARG_TOKENS not in extra:
            return
        ids = extra[ARG_TOKENS]
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{ARG_TOKENS} must be a non-empty list of token ids.")
        if not all(_is_token_id(t) for t in ids):
            raise ValueError(f"{ARG_TOKENS} must contain non-negative integers.")
        if len(ids) > _max_len():
            raise ValueError(f"{ARG_TOKENS} is longer than {_max_len()} tokens.")
        end = extra.get(ARG_END)
        if end is not None and not _is_token_id(end):
            raise ValueError(f"{ARG_END} must be a non-negative integer.")
        max_tokens = sampling_params.max_tokens
        if max_tokens is not None and max_tokens < len(ids):
            raise ValueError(
                f"max_tokens ({max_tokens}) must be at least "
                f"len({ARG_TOKENS}) = {len(ids)} (len + 1 to finish with 'stop')."
            )
        if sampling_params.n != 1:
            raise ValueError(f"{ARG_TOKENS} requires n=1.")

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        extra = sampling_params.extra_args or {}
        ids = extra.get(ARG_TOKENS)
        if ids is None:
            self.forced_len_np[req_idx] = 0
            self.end_token_np[req_idx] = -1
            self._dirty = True
            return False
        if max(ids) >= self.vocab_size:
            raise ValueError(f"{ARG_TOKENS} has a token id >= vocab size.")
        end = extra.get(ARG_END)
        if end is None:
            end = sampling_params.eos_token_id
        if end is None and sampling_params.stop_token_ids:
            end = sampling_params.stop_token_ids[0]
        self.forced_len_np[req_idx] = len(ids)
        self.end_token_np[req_idx] = -1 if end is None else end
        self._pending.append((req_idx, list(ids)))
        self._dirty = True
        return True

    def apply_staged_writes(self) -> None:
        import torch

        if not self._dirty:
            return
        if self._pending and self.forced is None:
            self.forced = torch.zeros(
                (self.req_states.max_num_reqs, self.max_len),
                dtype=torch.int32,
                device=self.req_states.device,
            )
        for req_idx, ids in self._pending:
            self.forced[req_idx, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
        self._pending.clear()
        self.forced_len.copy_(torch.from_numpy(self.forced_len_np))
        self.end_token.copy_(torch.from_numpy(self.end_token_np))
        self._dirty = False

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        import torch

        slots_np = ctx.idx_mapping_np
        if not (self.forced_len_np[slots_np[slots_np >= 0]] > 0).any():
            return logits
        assert self.forced is not None

        slots = ctx.expanded_idx_mapping.long()
        valid = slots >= 0
        slots = slots.clamp(min=0)
        n = self.forced_len[slots].long()
        # Output index of the token this row predicts.
        step = ctx.pos.long() + 1 - self.req_states.prompt_len.gpu[slots].long()
        recorded = self.forced[slots, step.clamp(0, self.max_len - 1)].long()
        token = torch.where(step < n, recorded, self.end_token[slots].long())
        active = valid & (n > 0) & (step >= 0) & (token >= 0)

        forced_logits = torch.full_like(logits, float("-inf"))
        forced_logits.scatter_(1, token.clamp(min=0).unsqueeze(1), 0.0)
        return torch.where(active.unsqueeze(1), forced_logits, logits)
