# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raw per-request engine progress and step-cost aggregates (SOM_PROGRESS_EVENTS=1).

The scheduler feeds this tracker what each step scheduled; the tracker keeps
cumulative counters per request attempt and hands back records (plain dicts) for
the scheduler to publish as `RequestProgress` and `StepCostSummary` events. It holds
no prices: a consumer prices the counters. Standard library only, so it can be tested
without the engine.

Per request attempt (cumulative since the engine accepted it):
  decode_steps   scheduled decode participations, including steps that emit nothing
                 (speculative verification). The step that finishes a prefill and
                 emits the first token is a prefill step, not a decode step.
  decode_w       sum over those steps of 1/sqrt(n_decode), n_decode = decode
                 sequences in the step.
  prefill_q      prefill tokens executed, including replay after preemption.
  prefill_pairs  sum over chunks of q*h + q(q+1)/2, h = computed context before it.
  emitted        output tokens emitted.

A consumer prices these with a per-request weighted sum, so replacing the decode,
prefill-token and pair coefficients needs only the cumulative values. That holds for the
square-root decode form only: a different exponent would need the batch-size bins (or
per-step replay) that these counters do not keep.

The step-cost summary carries the features of a model of GPU time (steps, prefill
steps, sum of ln(prefill requests), prefill tokens, pairs, sum of sqrt(n_decode)) next
to the summed timed GPU elapsed of the same steps, so a consumer can check the full
model, overhead terms included, against measured GPU time (not inter-ready cadence).
"""

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(slots=True)
class _Counters:
    decode_steps: int = 0
    decode_w: float = 0.0
    prefill_q: int = 0
    prefill_pairs: int = 0
    emitted: int = 0
    changed: bool = False
    last_sent_step: int = 0


@dataclass(slots=True)
class _Window:
    n_steps: int = 0
    prefill_steps: int = 0
    sum_ln_k: float = 0.0
    prefill_tokens: int = 0
    pairs: int = 0
    sqrt_n_decode: float = 0.0
    elapsed_ms: float = 0.0
    since: float = 0.0
    n_scheduled: int = 0  # steps scheduled in the window, timed or not
    missing: int = 0  # announced steps whose time was dropped before it arrived
    it_first: int | None = None
    it_last: int | None = None
    config: dict = field(default_factory=dict)  # "cg_mode/spec_k" -> timed steps


@dataclass(slots=True)
class _StepFeatures:
    prefill: bool
    ln_k: float
    q: int
    pairs: int
    sqrt_n_decode: float


@dataclass
class ProgressTracker:
    rank: int
    epoch: int
    every: int = 32
    summary_interval_s: float = 10.0
    # True when step elapsed times will arrive (SOM_GPU_STEP_TIMING); the summary then
    # counts only steps whose time arrived. Otherwise it carries no elapsed time.
    timed: bool = False
    gateway_id: Callable[[str], str] = lambda engine_id: engine_id
    clock: Callable[[], float] = time.monotonic
    max_open_steps: int = 4096
    step: int = 0
    seq: int = 0
    _requests: dict[str, _Counters] = field(default_factory=dict)
    _open: "OrderedDict[int, tuple[_StepFeatures, int]]" = field(
        default_factory=OrderedDict
    )
    _window: _Window = field(default_factory=_Window)
    _last_summary: float | None = None

    def on_step(
        self,
        step_key: int | None,
        prefills: list[tuple[str, int, int]],
        decodes: list[str],
    ) -> None:
        """One nonempty step. `prefills` are (request id, q, h) with h the computed
        context before the chunk; `decodes` the decode sequences. `step_key` names the
        step in the elapsed times that follow."""
        self.step += 1
        self._window.n_scheduled += 1
        n_decode = len(decodes)
        if decodes:
            w = 1.0 / math.sqrt(n_decode)
            for rid in decodes:
                c = self._counters(rid)
                c.decode_steps += 1
                c.decode_w += w
                c.changed = True
        q_total = pairs_total = 0
        for rid, q, h in prefills:
            c = self._counters(rid)
            pairs = q * h + q * (q + 1) // 2
            c.prefill_q += q
            c.prefill_pairs += pairs
            c.changed = True
            q_total += q
            pairs_total += pairs
        features = _StepFeatures(
            prefill=bool(prefills),
            ln_k=math.log(len(prefills)) if prefills else 0.0,
            q=q_total,
            pairs=pairs_total,
            sqrt_n_decode=math.sqrt(n_decode),
        )
        if not self.timed or step_key is None:
            self._add_window(features, None)
        else:
            self._open[step_key] = (features, 0)
            while len(self._open) > self.max_open_steps:
                self._open.popitem(last=False)
                self._window.missing += 1

    def on_elapsed(
        self,
        step_key: int,
        elapsed_ms: float,
        cg_mode: str | None = None,
        spec_k: int | None = None,
    ) -> None:
        """The GPU time of a step announced to `on_step`, with the CUDA graph mode
        and speculation width it ran under."""
        entry = self._open.pop(step_key, None)
        if entry is None:
            return
        if not math.isfinite(elapsed_ms):
            self._window.missing += 1
            return
        self._add_window(entry[0], elapsed_ms, step_key, f"{cg_mode}/{spec_k}")

    def on_emitted(self, request_id: str, count: int) -> None:
        c = self._requests.get(request_id)
        if c is not None and count > 0:
            c.emitted += count
            c.changed = True

    def drain(self) -> list[dict]:
        """Snapshots due this step (changed, and `every` steps since the last one),
        then a step-cost summary if its window is due. One batch per step."""
        out = []
        for rid, c in self._requests.items():
            if c.changed and self.step - c.last_sent_step >= self.every:
                out.append(self._snapshot(rid, c, terminal=False, reason=None))
        summary = self._summary()
        if summary is not None:
            out.append(summary)
        return out

    def terminal(self, request_id: str, reason: str) -> dict:
        """The final snapshot of an attempt, whatever happened to it (finish, abort,
        error). Forgets the request."""
        c = self._requests.pop(request_id, None) or _Counters()
        return self._snapshot(request_id, c, terminal=True, reason=reason)

    def _counters(self, request_id: str) -> _Counters:
        c = self._requests.get(request_id)
        if c is None:
            c = self._requests[request_id] = _Counters(last_sent_step=self.step - 1)
        return c

    def _snapshot(
        self, request_id: str, c: _Counters, terminal: bool, reason: str | None
    ) -> dict:
        c.changed = False
        c.last_sent_step = self.step
        self.seq += 1
        return dict(
            kind="progress",
            rank=self.rank,
            epoch=self.epoch,
            seq=self.seq,
            request_id=self.gateway_id(request_id),
            decode_steps=c.decode_steps,
            decode_w=c.decode_w,
            prefill_q=c.prefill_q,
            prefill_pairs=c.prefill_pairs,
            emitted=c.emitted,
            terminal=terminal,
            reason=reason,
        )

    def _add_window(
        self,
        f: _StepFeatures,
        elapsed_ms: float | None,
        step_key: int | None = None,
        config: str | None = None,
    ) -> None:
        w = self._window
        if w.n_steps == 0:
            w.since = self.clock()
        w.n_steps += 1
        w.prefill_steps += f.prefill
        w.sum_ln_k += f.ln_k
        w.prefill_tokens += f.q
        w.pairs += f.pairs
        w.sqrt_n_decode += f.sqrt_n_decode
        if elapsed_ms is not None:
            w.elapsed_ms += elapsed_ms
        if step_key is not None:
            w.it_first = step_key if w.it_first is None else min(w.it_first, step_key)
            w.it_last = step_key if w.it_last is None else max(w.it_last, step_key)
        if config is not None:
            w.config[config] = w.config.get(config, 0) + 1

    def _summary(self) -> dict | None:
        w = self._window
        now = self.clock()
        if self._last_summary is None:
            self._last_summary = now
        if w.n_steps == 0 or now - self._last_summary < self.summary_interval_s:
            return None
        self._last_summary = now
        self.seq += 1
        out = dict(
            kind="summary",
            rank=self.rank,
            epoch=self.epoch,
            seq=self.seq,
            n_steps=w.n_steps,
            elapsed_ms=w.elapsed_ms if self.timed else None,
            prefill_steps=w.prefill_steps,
            sum_ln_k=w.sum_ln_k,
            prefill_tokens=w.prefill_tokens,
            pairs=w.pairs,
            sqrt_n_decode=w.sqrt_n_decode,
            window_s=now - w.since,
            n_scheduled=w.n_scheduled,
            missing=w.missing,
            it_first=w.it_first,
            it_last=w.it_last,
            config=";".join(f"{k}:{v}" for k, v in sorted(w.config.items())) or None,
        )
        self._window = _Window()
        return out
