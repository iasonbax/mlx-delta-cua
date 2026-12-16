"""Persistent Qwen3.5 / Qwen4 MLX session with direct vision-token embedding injection.

Core architectural invariants verified empirically on Apple Silicon:
1. Vision tokens enter directly via `inputs_embeds` alongside exact 3D mRoPE
   `position_ids` (t, row, col), matching `LanguageModel.get_rope_index`.
2. Each image turn opens cleanly with `<|im_start|>user\n<|vision_start|>`
   (no metadata headers before `<|vision_start|>`, no multi-image endless turn).
3. `checkpoint()` / `rewind()` snapshot both `KVCache` offsets (full-attention
   layers) and `ArraysCache` recurrent states (GatedDeltaNet linear-attention layers).
"""

from __future__ import annotations

import re

import mlx.core as mx

from screen_tokens import SCREEN_H, SCREEN_W
from speculative import (
    SpeculativeStats,
    greedy_next_token,
    supports_exact_speculative_verify,
    verify_speculative_block,
)

MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n["
BOX = re.compile(r"^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
MAX_ACTION_TOKENS = 24


class Session:
    """Open MLX language-model context with incremental prefill and cache checkpoints."""

    def __init__(self, model, processor):
        self.lm = model.language_model
        self.tokenizer = processor.tokenizer
        self.cache = self.lm.make_cache()
        self.position = 0
        self.length = 0
        self.queued: list[tuple[list[int], mx.array, mx.array]] = []
        self.logits = None
        self.next_frame_id = 0
        self.newest_frame_id = 0
        self.newest = (0, 0, SCREEN_W, SCREEN_H)
        self.frames: dict[int, tuple[int, int, int, int]] = {}
        self.image_token = model.config.image_token_id
        self.stops = {
            self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
            self.tokenizer.eos_token_id,
        }
        self.last_spec_stats = SpeculativeStats()

    def text(self, text: str) -> None:
        self.tokens(self.tokenizer.encode(text, add_special_tokens=False))

    def tokens(self, ids: list[int]) -> None:
        if not ids:
            return
        positions = mx.arange(self.position, self.position + len(ids))
        self.queued.append(
            (ids, self.lm.model.embed_tokens(mx.array(ids)), mx.stack([positions] * 3))
        )
        self.position += len(ids)

    def image(
        self,
        t: float,
        rect: tuple[int, int, int, int],
        tokens: mx.array,
        rows: int,
        cols: int,
    ) -> int:
        """Queues vision tokens directly with `<|vision_start|>...<|vision_end|>`.

        Callers should open `<|im_start|>user\n` immediately before `image(...)`
        with no metadata prefix in between, matching Qwen3.5/Qwen4 grounding pretraining.
        """
        del t
        frame_id = self.next_frame_id
        self.next_frame_id += 1
        self.frames[frame_id] = rect
        self.newest = rect
        self.newest_frame_id = frame_id
        self.text("<|vision_start|>")
        base = self.position
        row = mx.repeat(mx.arange(rows), cols)
        col = mx.tile(mx.arange(cols), rows)
        positions = mx.stack([mx.full((rows * cols,), base), base + row, base + col])
        self.queued.append(([self.image_token] * (rows * cols), tokens, positions))
        self.position = base + max(rows, cols)
        self.text("<|vision_end|>")
        return frame_id

    def flush(self) -> None:
        """Runs all queued text/vision embeddings through the model as one prefill step."""
        if not self.queued:
            return
        ids = [i for queued in self.queued for i in queued[0]]
        dtype = self.queued[0][1].dtype
        embeds = mx.concatenate([queued[1].astype(dtype) for queued in self.queued])
        positions = mx.concatenate([queued[2] for queued in self.queued], axis=1)
        out = self.lm(
            mx.array([ids]),
            inputs_embeds=embeds[None],
            cache=self.cache,
            position_ids=positions[:, None, :].astype(mx.int32),
            logits_to_keep=1,
        )
        self.logits = out.logits[0, -1]
        mx.eval(self.logits)
        self.length += len(ids)
        self.queued = []

    def checkpoint(self) -> tuple:
        """Flushes queued tokens and snapshots both KVCache and GatedDeltaNet ArraysCache."""
        self.flush()
        arrays_to_eval = []
        saved = []
        for c in self.cache:
            if c.is_trimmable():
                saved.append(c.offset)
            else:
                state = list(c.cache)
                saved.append(state)
                arrays_to_eval.extend(arr for arr in state if arr is not None)
        if arrays_to_eval:
            mx.eval(*arrays_to_eval)
        return (
            self.position,
            self.length,
            self.next_frame_id,
            self.newest_frame_id,
            self.newest,
            dict(self.frames),
            saved,
        )

    def rewind(self, mark: tuple) -> None:
        (
            self.position,
            self.length,
            self.next_frame_id,
            self.newest_frame_id,
            self.newest,
            frames,
            saved,
        ) = mark
        self.frames = dict(frames)
        for c, state in zip(self.cache, saved):
            if c.is_trimmable():
                c.trim(c.offset - state)
            else:
                c.cache = list(state)
        self.queued = []

    def parse_box(
        self, action: str, frame_id: int | None = None
    ) -> tuple[list[int] | None, tuple[int, int] | None]:
        """Maps a 0-1000 box into screen coordinates `(x1, y1, x2, y2)` and click centre."""
        match = BOX.match(action)
        if not match:
            return None, None
        x1, y1, x2, y2 = (int(group) for group in match.groups())
        if max(x1, y1, x2, y2) > 1000:
            return None, None
        x, y, w, h = self.frames[frame_id] if frame_id is not None else self.newest
        screen_box = [
            round(x + x1 / 1000 * w),
            round(y + y1 / 1000 * h),
            round(x + x2 / 1000 * w),
            round(y + y2 / 1000 * h),
        ]
        point = (round(x + (x1 + x2) / 2000 * w), round(y + (y1 + y2) / 2000 * h))
        return screen_box, point

    def click_point(self, action: str, frame_id: int | None = None) -> tuple[int, int] | None:
        _, point = self.parse_box(action, frame_id=frame_id)
        return point

    def _should_stop(
        self,
        generated: list[int],
        *,
        stop_on_bracket: bool,
        stop_after_command: bool,
        expect_think_close: bool,
    ) -> bool:
        text = self.tokenizer.decode(generated)
        if stop_on_bracket and "]" in text:
            return True
        if stop_after_command:
            if "</think>" in text:
                body = text.split("</think>", 1)[1]
            elif expect_think_close or "<think>" in text:
                body = ""
            else:
                body = text
            stripped = body.strip().lower()
            if stripped:
                if "{" in body:
                    if "}" in body:
                        return True
                elif (
                    "]" in body
                    or stripped in ("skip", "wait", "done", "need_full_screen")
                    or (
                        "\n" in body.lstrip()
                        and stripped.startswith(("open_app", "key", "type", "scroll"))
                    )
                ):
                    return True
        return False

    def answer(
        self,
        *,
        max_tokens: int = MAX_ACTION_TOKENS,
        stop_on_bracket: bool = True,
        stop_after_command: bool = False,
        expect_think_close: bool = False,
        drafter=None,
        draft_session=None,
    ) -> tuple[str, int]:
        """Exact greedy decoding, optionally accelerated by lossless speculative verification.

        When `draft_session` (multimodal Qwen3.5 draft model) or `drafter` (zero-RAM suffix
        drafter) is supplied on a Qwen3.5 model, verifies up to `K` tokens in one target
        forward pass with O(1) `GatedDeltaNet` rollback (`SpeculativeCacheTransaction`).
        """
        can_spec = (draft_session is not None or drafter is not None) and supports_exact_speculative_verify(self.lm)
        spec_mode = "neural" if (can_spec and draft_session is not None) else ("suffix" if can_spec else "off")
        stats = SpeculativeStats(mode=spec_mode)
        generated: list[int] = []
        tok0 = int(mx.argmax(self.logits).item())

        while len(generated) < max_tokens:
            if tok0 in self.stops:
                break
            generated.append(tok0)
            stats.total_tokens += 1
            if len(generated) >= max_tokens or self._should_stop(
                generated,
                stop_on_bracket=stop_on_bracket,
                stop_after_command=stop_after_command,
                expect_think_close=expect_think_close,
            ):
                # Keep cache + queued tokens exact at the end of `generated` for continuous multi-turn KV streaming.
                self.tokens([tok0])
                if draft_session is not None:
                    draft_session.session.tokens([tok0])
                break

            rem = max_tokens - len(generated)
            draft_toks: list[int] = []
            pre_draft_mark = None
            hit_stop = False

            if can_spec and rem >= 1:
                if draft_session is not None:
                    draft_toks, pre_draft_mark, hit_stop = draft_session.propose(tok0, rem, self.stops)
                elif drafter is not None:
                    draft_toks = drafter.propose(generated, rem)

            if draft_toks:
                def _filter_accepted(cand: list[int]) -> tuple[list[int], bool]:
                    kept: list[int] = []
                    for t in cand:
                        if t in self.stops:
                            return kept, True
                        kept.append(t)
                        if len(generated) + len(kept) >= max_tokens or self._should_stop(
                            generated + kept,
                            stop_on_bracket=stop_on_bracket,
                            stop_after_command=stop_after_command,
                            expect_think_close=expect_think_close,
                        ):
                            return kept, True
                    return kept, False

                accepted, bonus_tok, committed, stopped = verify_speculative_block(
                    self.lm,
                    self.cache,
                    self.position,
                    tok0,
                    draft_toks,
                    stop_filter=_filter_accepted,
                )
                self.position += committed
                self.length += committed
                stats.verify_calls += 1
                stats.proposed += len(draft_toks)
                stats.accepted += len(accepted)
                if draft_session is not None and pre_draft_mark is not None:
                    draft_session.sync_after_verify(
                        pre_draft_mark, tok0, accepted, len(draft_toks), hit_stop=hit_stop
                    )

                generated.extend(accepted)
                stats.total_tokens += len(accepted)
                if stopped:
                    break
                tok0 = bonus_tok
            else:
                nxt = greedy_next_token(self.lm, tok0, self.cache, self.position)
                self.position += 1
                self.length += 1
                stats.single_calls += 1
                if draft_session is not None and pre_draft_mark is not None:
                    draft_session.sync_after_verify(
                        pre_draft_mark, tok0, [], 0, hit_stop=hit_stop
                    )
                tok0 = nxt

        if drafter is not None and generated:
            drafter.observe(generated)
        self.last_spec_stats = stats
        return self.tokenizer.decode(generated), len(generated)
