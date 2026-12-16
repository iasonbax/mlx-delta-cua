"""Exact speculative decoding for Qwen3.5 hybrid KVCache + GatedDeltaNet sessions.

Uses `mlx_vlm`'s native `speculative_verify=True` path (`Qwen3_5ExactSpeculativeVerifier` +
`SpeculativeCacheTransaction`), which records intermediate `GatedDeltaNet` recurrent states
inside the Metal kernel so partial rollbacks commit in O(1) with ZERO replay.

Supports two mathematically lossless (bit-for-bit greedy-identical) drafters:
1. `SuffixDrafter`: Zero-RAM cross-step n-gram + action-grammar lookup (< 0.05 ms/round).
   Accelerates repetitive `<think>` reasoning phrases and command prefixes across steps.
2. `NeuralDraftSession`: Paired multimodal Qwen3.5 draft model (e.g. `Qwen3.5-0.8B-MLX-4bit`,
   ~0.5 GB, ~3 ms/tok) sharing the exact same Overview + Delta vision stream and vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx


ACTION_GRAMMAR_SEEDS = (
    '\n</think>\n\n{"bbox_2d": [',
    '], "action": "click"}',
    '], "action": "double_click"}',
    '\n</think>\n\n{"action": "open_app", "app": "',
    '\n</think>\n\n{"action": "key", "combo": "cmd+',
    '\n</think>\n\n{"action": "type", "text": "',
    '\n</think>\n\n{"action": "need_full_screen"}',
    '\n</think>\n\n{"action": "done"}',
    '{"bbox_2d": [',
    '{"action": "open_app", "app": "',
    '{"action": "key", "combo": "cmd+',
    '{"action": "type", "text": "',
    '{"action": "need_full_screen"}',
    '{"action": "done"}',
)


@dataclass
class SpeculativeStats:
    proposed: int = 0
    accepted: int = 0
    verify_calls: int = 0
    single_calls: int = 0
    total_tokens: int = 0
    mode: str = "off"

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted / self.proposed) if self.proposed > 0 else 0.0

    @property
    def tokens_per_target_call(self) -> float:
        calls = self.verify_calls + self.single_calls
        return (self.total_tokens / calls) if calls > 0 else 0.0

    def summary(self) -> str:
        if self.verify_calls == 0:
            return f"spec={self.mode}(0v)"
        return (
            f"spec={self.mode}({self.accepted}/{self.proposed} "
            f"{self.acceptance_rate * 100:.0f}% · {self.tokens_per_target_call:.2f}t/call)"
        )


class SuffixDrafter:
    """Zero-RAM suffix/n-gram drafter seeded with action grammar and recent step outputs.

    Finds the most recent occurrence of the longest matching token suffix (length 2..4)
    in the rolling corpus and proposes up to `max_draft` continuation tokens in < 0.05 ms.
    """

    def __init__(
        self,
        tokenizer=None,
        *,
        max_draft: int = 5,
        min_ngram: int = 4,
        max_ngram: int = 6,
        max_corpus: int = 4096,
    ) -> None:
        self.max_draft = max_draft
        self.min_ngram = min_ngram
        self.max_ngram = max_ngram
        self.max_corpus = max_corpus
        self._corpus: list[int] = []
        self._index: dict[tuple[int, ...], int] = {}
        # Structural JSON boilerplate triggers verified in 1 target pass each,
        # while explicitly skipping random coordinate digits (which always miss
        # and waste speculative verification passes).
        self._structural: dict[tuple[int, ...], list[int]] = {}
        self._coord_tokens: set[int] = set()
        if tokenizer is not None:
            for seed in ACTION_GRAMMAR_SEEDS:
                ids = tokenizer.encode(seed, add_special_tokens=False)
                if ids:
                    self.observe(ids)
            for prefix_str, cont_str in (
                ("{", '"bbox_2d": ['),
                ("]", ', "action": "click"}'),
            ):
                p_ids = tuple(tokenizer.encode(prefix_str, add_special_tokens=False))
                c_ids = tokenizer.encode(cont_str, add_special_tokens=False)
                if p_ids and c_ids:
                    self._structural[p_ids] = [int(t) for t in c_ids[:6]]
            for ch in ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ",", ", ", " [", "["):
                for tid in tokenizer.encode(ch, add_special_tokens=False):
                    self._coord_tokens.add(int(tid))

    def observe(self, token_ids: list[int]) -> None:
        if not token_ids:
            return
        start = len(self._corpus)
        self._corpus.extend(int(t) for t in token_ids)
        if len(self._corpus) > self.max_corpus:
            self._corpus = self._corpus[-self.max_corpus :]
            self._rebuild_index()
            return
        # Update suffix index incrementally for all newly added positions.
        end = len(self._corpus)
        for pos in range(max(0, start - self.max_ngram), end):
            for n in range(self.min_ngram, self.max_ngram + 1):
                if pos - n >= 0 and pos < end:
                    key = tuple(self._corpus[pos - n : pos])
                    self._index[key] = pos

    def _rebuild_index(self) -> None:
        self._index.clear()
        end = len(self._corpus)
        for pos in range(self.min_ngram, end):
            for n in range(self.min_ngram, self.max_ngram + 1):
                if pos - n >= 0:
                    self._index[tuple(self._corpus[pos - n : pos])] = pos

    def propose(self, context: list[int], max_tokens: int | None = None) -> list[int]:
        limit = self.max_draft if max_tokens is None else min(self.max_draft, max_tokens)
        if limit <= 0 or not context:
            return []
        # Structural JSON triggers (`{` and `]`) fire first with near-100% hit rate.
        if self._structural:
            for n in (2, 1):
                if len(context) >= n:
                    cand = self._structural.get(tuple(context[-n:]))
                    if cand:
                        return list(cand[: min(6, max_tokens or 6)])
        # Never waste speculative verify passes guessing random bounding-box digits!
        if self._coord_tokens and context[-1] in self._coord_tokens:
            return []
        if len(context) >= self.min_ngram:
            for n in range(min(self.max_ngram, len(context)), self.min_ngram - 1, -1):
                key = tuple(context[-n:])
                pos = self._index.get(key)
                if pos is not None and pos < len(self._corpus):
                    cand = self._corpus[pos : pos + limit]
                    if cand:
                        return list(cand)
        return []


def greedy_next_token(
    lm,
    token_id: int,
    cache,
    position: int,
) -> int:
    """Single-token greedy decode using Qwen3.5's fused quantized argmax kernel when available."""
    inp = mx.array([[token_id]], dtype=mx.int32)
    pos = mx.full((3, 1, 1), position, dtype=mx.int32)
    fused = getattr(lm, "fused_greedy_decode", None)
    if callable(fused):
        sampled = fused(inp, cache=cache, position_ids=pos)
        if sampled is not None:
            mx.eval(sampled)
            return int(sampled.reshape(-1)[0].item())
    out = lm(inp, cache=cache, position_ids=pos, logits_to_keep=1)
    tok = mx.argmax(out.logits[0, -1])
    mx.eval(tok)
    return int(tok.item())


def verify_speculative_block(
    lm,
    cache,
    position: int,
    tok0: int,
    draft_tokens: list[int],
    *,
    stop_filter=None,
) -> tuple[list[int], int, int, bool]:
    """Verifies `[tok0, *draft_tokens]` in ONE exact target forward pass with O(1) rollback.

    If `stop_filter(accepted_prefix) -> (kept_tokens, hit_stop)` is provided, commits ONLY
    `1 + len(kept_tokens)` tokens so the persistent KV + GatedDeltaNet cache ends at the
    exact last emitted token with zero trailing garbage.

    Returns `(kept_draft_tokens, bonus_next_token, committed_count, hit_stop)`.
    """
    block = [int(tok0), *(int(t) for t in draft_tokens)]
    block_len = len(block)
    inp = mx.array([block], dtype=mx.int32)
    p = mx.arange(position, position + block_len, dtype=mx.int32)
    pos = mx.stack([p, p, p])[:, None, :]

    out = lm(
        inp,
        cache=cache,
        position_ids=pos,
        speculative_verify=True,
        return_hidden=True,
        skip_logits=True,
    )
    tx = getattr(out, "gdn_states", None)
    try:
        hidden = out.hidden_states[-1]
        argmax_fn = getattr(lm, "speculative_argmax_from_hidden", None)
        if callable(argmax_fn):
            preds = argmax_fn(hidden)
        else:
            preds = mx.argmax(lm.speculative_logits_from_hidden(hidden), axis=-1)
        mx.eval(preds)
        pred_ids = [int(x) for x in preds.reshape(-1).tolist()]

        m = 0
        k = len(draft_tokens)
        while m < k and pred_ids[m] == draft_tokens[m]:
            m += 1

        accepted = list(draft_tokens[:m])
        hit_stop = False
        if stop_filter is not None:
            accepted, hit_stop = stop_filter(accepted)

        committed = 1 + len(accepted)
        if tx is not None:
            tx.commit(committed)
        bonus_idx = min(len(accepted), len(pred_ids) - 1)
        return accepted, pred_ids[bonus_idx], committed, hit_stop
    except BaseException:
        if tx is not None:
            tx.abort()
        raise


def supports_exact_speculative_verify(lm) -> bool:
    """Checks whether `lm` exposes mlx_vlm's Qwen3.5 exact speculative verification path."""
    return callable(getattr(lm, "speculative_argmax_from_hidden", None))


class NeuralDraftSession:
    """Paired lightweight multimodal Qwen3.5 draft session (e.g. 0.8B-4bit, ~3 ms/tok).

    Mirrors the target Session's Overview + Delta vision turns so the draft model sees
    the exact same pixels, then drafts `K` tokens per target verification round and stays
    100% synchronized with target's accepted prefix.
    """

    def __init__(self, draft_model, draft_processor, *, draft_k: int = 5) -> None:
        from session import Session

        self.model = draft_model
        self.processor = draft_processor
        self.draft_k = max(1, int(draft_k))
        self.session = Session(draft_model, draft_processor)
        self.sys_mark: tuple | None = None
        self.pre_decode_mark: tuple | None = None

    def reset_for_overview(self, system_text: str) -> None:
        from session import Session

        self.pre_decode_mark = None
        self.session = Session(self.model, self.processor)
        self.session.text(system_text)
        self.sys_mark = self.session.checkpoint()

    def rewind_to_sys_mark(self) -> None:
        """Rewinds back to the cached system prefix so every visual frame grounds cleanly."""
        if self.sys_mark is not None:
            self.session.rewind(self.sys_mark)

    def commit_neutral_turn(self, action_label: str, *, think: bool) -> None:
        """Rewinds raw decoded boxes/prose to `pre_decode_mark` and commits a compact neutral
        assistant turn while preserving every prior vision frame live in the growing KV cache.
        """
        if self.pre_decode_mark is not None:
            self.session.rewind(self.pre_decode_mark)
        closing = f"</think>\n\nOK ({action_label}).<|im_end|>\n" if think else f"OK ({action_label}).<|im_end|>\n"
        self.session.text(closing)
        self.session.flush()

    def prefill_turn(
        self,
        t0: float,
        images: list[Any],
        rects: list[tuple[int, int, int, int]],
        step_px: int,
        prompt_text: str,
        *,
        use_delta: bool,
    ) -> None:
        from screen_tokens import encode

        vision, proc = self.model.vision_tower, self.processor.image_processor
        batch_tokens = encode(vision, proc, images)

        if use_delta and len(images) > 1:
            for idx in range(len(images) - 1):
                c_img = images[idx]
                c_rect = rects[idx]
                self.session.text("<|im_start|>user\n")
                self.session.image(t0, c_rect, batch_tokens[idx], c_img.shape[0] // step_px, c_img.shape[1] // step_px)
                self.session.text(
                    f"\nParallel changed region #{idx + 1}.<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\nNoted.<|im_end|>\n"
                )

        primary_img = images[-1]
        primary_rect = rects[-1]
        self.session.text("<|im_start|>user\n")
        self.session.image(t0, primary_rect, batch_tokens[-1], primary_img.shape[0] // step_px, primary_img.shape[1] // step_px)
        self.session.text(prompt_text)
        self.session.flush()
        self.pre_decode_mark = self.session.checkpoint()

    def commit_or_rewind_after_step(self, *, use_delta: bool, force_full: bool) -> None:
        if force_full:
            return
        if use_delta:
            if self.overview_mark is not None:
                self.session.rewind(self.overview_mark)
        elif self.overview_img_mark is not None:
            self.session.rewind(self.overview_img_mark)
            self.session.text(
                "\nFull screen.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\nOK.<|im_end|>\n"
            )
            self.session.flush()
            self.overview_mark = self.session.checkpoint()

    def rewind_to_anchor(self, *, use_delta: bool) -> None:
        mark = self.overview_mark if use_delta else self.overview_img_mark
        if mark is not None:
            self.session.rewind(mark)

    def propose(self, tok0: int, max_tokens: int, stops: set[int]) -> tuple[list[int], tuple, bool]:
        """Drafts up to `min(self.draft_k, max_tokens)` tokens starting after `tok0`.

        Returns `(draft_tokens, pre_draft_mark, hit_stop)` so `sync_after_verify` can keep
        the draft cache bit-for-bit aligned with target's accepted prefix.
        """
        k = min(self.draft_k, max_tokens)
        pre_mark = self.session.checkpoint()
        if k <= 0:
            return [], pre_mark, False

        drafts: list[int] = []
        cur = int(tok0)
        hit_stop = False
        for _ in range(k):
            nxt = greedy_next_token(self.session.lm, cur, self.session.cache, self.session.position)
            self.session.position += 1
            self.session.length += 1
            if nxt in stops:
                hit_stop = True
                break
            drafts.append(nxt)
            cur = nxt
        return drafts, pre_mark, hit_stop

    def sync_after_verify(
        self,
        pre_mark: tuple,
        tok0: int,
        accepted_drafts: list[int],
        proposed_count: int,
        *,
        hit_stop: bool = False,
    ) -> None:
        """Aligns draft cache so it ends cleanly right after `[tok0, *accepted_drafts]`."""
        m = len(accepted_drafts)
        if m == proposed_count:
            if hit_stop:
                # Loop already fed `[tok0, *drafts]` before breaking on stop — already aligned.
                return
            if proposed_count > 0:
                # Loop fed `[tok0, d_1, ..., d_{k-1}]`; feed only the last accepted `d_k`.
                self.session.tokens([int(accepted_drafts[-1])])
                self.session.flush()
                return
        # Rewind draft to pre_mark and replay `[tok0, *accepted_drafts]` in ONE tiny batch pass (~4 ms).
        self.session.rewind(pre_mark)
        self.session.tokens([int(tok0), *(int(t) for t in accepted_drafts)])
        self.session.flush()
