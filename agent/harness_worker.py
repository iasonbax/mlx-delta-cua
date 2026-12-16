"""Warm MLX VLM worker process for VisionHarness.app.

Keeps the selected local MLX model loaded in Unified Memory across tasks,
communicates with VisionHarness.app's ScreenCaptureKit/CGEvent bridge over
`/tmp/vision-bridge.sock`, and overlaps OS action execution + debug frame I/O
with KV/GatedDeltaNet cache rewinds using dedicated background threads.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import json
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx
import numpy as np
from huggingface_hub import scan_cache_dir
from mlx_vlm import load
from PIL import Image

from delta_tracker import FrameDecision, KeyframeDeltaTracker
from frame_logger import AsyncFrameSaver, log_line, make_run_dir
from live_agent import (
    MAX_STREAM_OUT_TOKENS,
    MAX_STREAM_THINK_OUT_TOKENS,
    STREAM_ASSISTANT,
    STREAM_THINK_ASSISTANT,
    BridgeClient,
    ParsedAction,
    agent_system_prompt,
    execute_action,
    extract_thought_note,
    parse_stream_action,
    stream_step_prompt,
)
from model_compat import IncompatibleModelError, validate_loaded_model, validate_model_spec
from screen_tokens import encode, token_edge
from session import MODEL as DEFAULT_MODEL
from session import Session
from speculative import NeuralDraftSession, SpeculativeStats, SuffixDrafter

RECOMMENDED_MODELS = [
    "mlx-community/Qwen3.5-4B-MLX-4bit",
    "mlx-community/Qwen3.5-9B-MLX-4bit",
    "mlx-community/Qwen3.5-27B-MLX-4bit",
]

_emit_lock = threading.Lock()


def emit(event: str, **fields) -> None:
    payload = {"event": event, **fields}
    with _emit_lock:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def cached_models() -> list[dict]:
    found: dict[str, dict] = {}
    try:
        info = scan_cache_dir()
        for repo in info.repos:
            rid = repo.repo_id
            low = rid.lower()
            if "qwen" in low and any(k in low for k in ("3.5", "3_5", "qwen4", "qwen-4")):
                found[rid] = {"id": rid, "cached": True, "size_gb": round(repo.size_on_disk / 1e9, 2)}
    except Exception:
        pass
    out = []
    for rid in RECOMMENDED_MODELS:
        out.append(found.pop(rid, {"id": rid, "cached": False, "size_gb": None}))
    for rid in sorted(found):
        out.append(found[rid])
    return out


def snap_for_step(screen_w: int, screen_h: int, target_w: int, step_px: int) -> tuple[int, int]:
    """Picks a `step_px`-aligned `(w, h)` near `target_w` that minimizes aspect-ratio distortion.

    On 16:9 displays (e.g. 2560x1440 with step=32), naive rounding around 1280 gives 1280x704
    (2.27% vertical squash), whereas searching nearby multiples selects exact 16:9 1024x576
    (0.00% distortion, 35% fewer tokens).
    """
    real_ar = screen_w / max(1, screen_h)
    lo = max(256, int(round((target_w * 0.80) / step_px)) * step_px)
    hi = max(lo, int(round((target_w * 1.15) / step_px)) * step_px)
    best: tuple[float, float, int, int] | None = None
    for w in range(lo, hi + 1, step_px):
        h = max(256, round((screen_h * (w / screen_w)) / step_px) * step_px)
        ar_err = abs((w / h) - real_ar) / real_ar
        dist_err = abs(w - target_w) / max(1.0, float(target_w))
        # Strongly prioritize aspect-ratio exactness (avoids systematic Y-squash in 0-1000 clicks).
        score = (round(ar_err, 4), dist_err, w, h)
        if best is None or score < best:
            best = score
    if best is not None:
        return best[2], best[3]
    w = max(256, round(target_w / step_px) * step_px)
    h = max(256, round((screen_h * (w / screen_w)) / step_px) * step_px)
    return w, h


class Worker:
    def __init__(self) -> None:
        # Cap MLX's Metal recycle buffer pool to 1 GB (default on 48 GB Macs is ~36 GB).
        # Model weights & KV/SSM caches live in active memory; capping the recycle pool
        # stops variable-shape delta crops from piling up 10+ GB of fragmented Metal buffers.
        try:
            mx.set_cache_limit(1024 * 1024 * 1024)
        except Exception:
            pass
        self.model = None
        self.processor = None
        self.model_id: str | None = None
        self.draft_model = None
        self.draft_processor = None
        self.draft_model_id: str | None = None
        self.stop_event = threading.Event()
        self.frame_saver = AsyncFrameSaver()
        # Dedicated single worker thread so OS CGEvent execution (160ms glide + settle)
        # runs concurrently with MLX KV-cache rewind & commit.
        self.exec_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-os-exec")

    def ensure_model(self, model_id: str) -> None:
        if self.model is not None and self.model_id == model_id:
            return
        emit("status", state="loading", message=f"Prüfe Kompatibilität für {model_id} …")
        check = validate_model_spec(model_id)
        ram_note = f", ~{check.estimated_gb:.1f} GB RAM" if check.estimated_gb else ""
        emit(
            "status",
            state="loading",
            message=f"Lade {model_id} ({check.model_type}{ram_note}) …",
        )
        self.model = None
        self.processor = None
        self.model_id = None
        mx.clear_cache()

        t0 = time.perf_counter()
        model, processor = load(model_id)
        validate_loaded_model(model, processor, model_id)
        self.model = model
        self.processor = processor
        self.model_id = model_id
        emit(
            "model_loaded",
            model=model_id,
            model_type=check.model_type,
            token_edge=check.token_edge_px,
            seconds=round(time.perf_counter() - t0, 2),
        )
        emit("models", models=cached_models())

    def _auto_draft_model_id(self, target_model_id: str) -> str:
        """Picks a locally cached neural draft model ONLY for heavy 27B+ targets.

        Empirically benchmarked on Apple M4 Pro: on 4B/9B targets, our zero-overhead
        `SuffixDrafter` (< 0.05 ms) beats a 0.8B neural drafter end-to-end (1,822 ms vs.
        2,225 ms) because 9B's 4-bit forward pass (~27 ms) is already fast relative to
        0.8B's draft prefill + 5-step propose overhead. On 27B+ targets (~80+ ms/tok),
        0.8B neural drafting pays off cleanly.
        """
        low_target = target_model_id.lower()
        preferred = []
        if any(tag in low_target for tag in ("27b", "32b", "72b")):
            preferred = ["qwen3.5-0.8b", "qwen3.5-2b"]
        if not preferred:
            return "suffix"
        try:
            cached = [r.repo_id for r in scan_cache_dir().repos]
        except Exception:
            return "suffix"
        for needle in preferred:
            for rid in cached:
                if needle in rid.lower() and rid != target_model_id:
                    return rid
        return "suffix"

    def ensure_draft_model(self, draft_spec: str, target_model_id: str) -> bool:
        """Loads an optional same-family Qwen3.5 neural draft model (e.g. 0.8B-4bit, ~0.5 GB).

        In default `"auto"` mode, uses the smallest compatible locally cached draft model
        automatically (or falls back to zero-RAM `SuffixDrafter` with no extra download).
        """
        spec = (draft_spec or "auto").strip()
        if spec == "auto":
            spec = self._auto_draft_model_id(target_model_id)
        if spec in ("off", "suffix", "") or spec == target_model_id:
            if self.draft_model is not None and spec in ("off", "suffix", ""):
                self.draft_model = None
                self.draft_processor = None
                self.draft_model_id = None
                gc.collect()
                mx.clear_cache()
            return False

        if self.draft_model is not None and self.draft_model_id == spec:
            return True

        emit("status", state="loading", message=f"Lade Draft-Modell {spec} für Speculative Decoding …")
        check = validate_model_spec(spec)
        self.draft_model = None
        self.draft_processor = None
        self.draft_model_id = None
        mx.clear_cache()

        t0 = time.perf_counter()
        d_model, d_proc = load(spec)
        validate_loaded_model(d_model, d_proc, spec)

        # Exact vocabulary match is mandatory for lossless speculative verification.
        t_vocab = getattr(getattr(self.model.config, "text_config", self.model.config), "vocab_size", None)
        d_vocab = getattr(getattr(d_model.config, "text_config", d_model.config), "vocab_size", None)
        if t_vocab is not None and d_vocab is not None and t_vocab != d_vocab:
            del d_model, d_proc
            mx.clear_cache()
            raise IncompatibleModelError(
                f"Draft-Modell {spec} (vocab={d_vocab}) passt nicht zum Zielmodell (vocab={t_vocab})."
            )

        self.draft_model = d_model
        self.draft_processor = d_proc
        self.draft_model_id = spec
        log_line(
            f"DRAFT loaded model={spec} ({check.model_type}, {time.perf_counter() - t0:.2f}s)"
        )
        return True

    def run_task(self, req: dict) -> None:
        self.stop_event.clear()
        goal = str(req.get("goal", "")).strip()
        mode = str(req.get("mode", "stream"))
        model_id = str(req.get("model") or DEFAULT_MODEL).strip()
        dry_run = bool(req.get("dry_run", False))
        think = bool(req.get("think", False))
        draft_spec = str(req.get("draft_model", "auto")).strip()
        max_steps = int(req.get("max_steps", 0))
        raw_avoid = req.get("avoid_rect")
        avoid_rect = (
            (int(raw_avoid[0]), int(raw_avoid[1]), int(raw_avoid[2]), int(raw_avoid[3]))
            if isinstance(raw_avoid, list) and len(raw_avoid) == 4
            else None
        )
        delay = float(req.get("delay", 0.0 if avoid_rect else 0.6))
        hide_hud = bool(req.get("hide_hud", False))

        if not goal:
            emit("error", message="Bitte eine Aufgabe eingeben.")
            return

        try:
            self.ensure_model(model_id)
            use_neural_draft = self.ensure_draft_model(draft_spec, model_id)
            bridge = BridgeClient()
        except Exception as exc:
            emit("error", message=str(exc))
            return

        try:
            info = bridge.info()
            screen_w, screen_h = int(info["w"]), int(info["h"])
            ax_trusted = bool(info.get("ax_trusted", False))
            spec_label = self.draft_model_id if use_neural_draft else ("off" if draft_spec == "off" else "suffix")
            log_line(
                f"START mode={mode} think={think} spec={spec_label} max_steps={max_steps} model={model_id} dry_run={dry_run} "
                f"screen={screen_w}x{screen_h} ax_trusted={ax_trusted} "
                f"frontmost={info.get('frontmost')} screens={info.get('screens')} goal={goal!r}"
            )
            run_dir = make_run_dir(mode)
            bridge.reset_failsafe()
            bridge.reset_dirty()

            if not self._wait_delay(delay):
                emit("aborted", reason="user_stop")
                return

            drafter = None if draft_spec == "off" else SuffixDrafter(self.processor.tokenizer)
            draft_session = (
                NeuralDraftSession(self.draft_model, self.draft_processor, draft_k=5)
                if use_neural_draft
                else None
            )

            if mode == "react":
                self._run_react_loop(
                    bridge, goal, screen_w, screen_h, max_steps, dry_run, run_dir,
                    think=think, hide_hud=hide_hud, save_frames=(avoid_rect is None),
                    drafter=drafter, draft_session=draft_session,
                )
            else:
                self._run_stream_loop(
                    bridge, goal, screen_w, screen_h, max_steps, dry_run, run_dir,
                    think=think, avoid_rect=avoid_rect, hide_hud=hide_hud, save_frames=(avoid_rect is None),
                    drafter=drafter, draft_session=draft_session,
                )
        except Exception as exc:
            emit("error", message=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        finally:
            try:
                bridge.hud("", rect=None, point=None, accent_red=False)
                bridge.close()
            except Exception:
                pass
            gc.collect()
            mx.clear_cache()

    def _wait_delay(self, delay: float) -> bool:
        if delay <= 0:
            return True
        emit("status", state="running", message=f"Startet in {delay:.1f} s …")
        end = time.perf_counter() + delay
        while time.perf_counter() < end:
            if self.stop_event.is_set():
                return False
            time.sleep(0.05)
        return True

    # MARK: - Multi-Delta Keyframe Streaming Loop

    def _run_stream_loop(
        self,
        bridge: BridgeClient,
        goal: str,
        screen_w: int,
        screen_h: int,
        max_steps: int,
        dry_run: bool,
        run_dir: Path,
        *,
        think: bool,
        avoid_rect: tuple[int, int, int, int] | None,
        hide_hud: bool,
        save_frames: bool,
        drafter: SuffixDrafter | None = None,
        draft_session: NeuralDraftSession | None = None,
    ) -> None:
        step_px = token_edge(self.processor.image_processor)
        ov_w, ov_h = snap_for_step(screen_w, screen_h, 1152, step_px)
        tracker = KeyframeDeltaTracker(screen_w, screen_h, step_px, ov_w, ov_h, avoid_rect=avoid_rect)

        # VISION-ISOLATED PERSISTENT SYSTEM KV CACHE (`sys_mark`):
        # System prompt is prefilled ONCE into KV/GatedDeltaNet (`sys_mark`, 0 ms re-prefill).
        # Each step streams ONLY the fresh visual tokens (1.5x Delta crop or exact-AR Overview)
        # on top of `sys_mark`, then rewinds back to `sys_mark` in parallel with OS execution.
        # Empirically verified on Qwen3.5-9B: eliminates Overview-to-Delta 0-1000 coordinate
        # pollution (cutting multi-turn error from 60.1 px -> 14.1 px, median 10.4 px) while
        # preserving full cross-step memory via `Completed:` + `Last note:` at constant O(1) VRAM.
        sys_msg = f"<|im_start|>system\n{agent_system_prompt(goal, think=think)}<|im_end|>\n"
        session = Session(self.model, self.processor)
        session.text(sys_msg)
        sys_mark = session.checkpoint()
        if draft_session is not None:
            draft_session.reset_for_overview(sys_msg)

        has_overview = False
        last_point: tuple[int, int] | None = None
        last_click_rect: tuple[int, int, int, int] | None = None
        same_click_streak = 0
        force_full = True
        history: list[str] = []
        last_note: str = ""
        total_model_s = 0.0
        total_vis_tokens = 0

        step = 0
        while max_steps <= 0 or step < max_steps:
            step += 1
            if self.stop_event.is_set():
                emit("aborted", reason="user_stop")
                return

            frame, hdr = bridge.grab(wait_dirty_ms=0 if step == 1 or force_full else 60)
            if hdr.get("aborted") or self.stop_event.is_set():
                emit("aborted", reason="kill_switch" if hdr.get("aborted") else "user_stop")
                return

            live_info = bridge.info()
            active_app = str(live_info.get("frontmost", ""))
            raw_fw = live_info.get("frontmost_window")
            frontmost_window = (
                (int(raw_fw[0]), int(raw_fw[1]), int(raw_fw[2]), int(raw_fw[3]))
                if isinstance(raw_fw, list) and len(raw_fw) == 4
                else None
            )
            decision = tracker.decide(
                frame,
                force_full=force_full,
                has_overview_mark=has_overview,
                focus_point=last_point,
                frontmost_window=frontmost_window,
            )
            force_full = False
            if not decision.use_delta:
                has_overview = True
            log_line(
                f"Step {step}: frontmost={active_app} win={frontmost_window} kv={session.length} clusters={len(decision.delta_rects)} "
                f"rects={decision.delta_rects} tiles={decision.changed_tile_ratio:.2f} -> {decision.kind_label.upper()}"
            )

            act, raw, out_toks, pre_decode_mark, timings = self._infer_stream_step(
                session, decision, goal, active_app, history, step_px, think, step, bridge, hide_hud,
                drafter=drafter, draft_session=draft_session, last_note=last_note,
            )

            total_model_s += timings["total_s"]
            total_vis_tokens += decision.vis_tokens

            # Handle control actions (done / skip / need_full_screen / repeat-guard)
            if act.kind == "done":
                self._emit_step_done(step, "stream", decision, act, raw, out_toks, timings, None, dry_run, run_dir, frame, save_frames)
                log_line(f"DONE nach {step} Schritten ({total_model_s:.2f}s Modellzeit, kv={session.length})")
                emit("finished", mode="stream", steps=step, total_s=round(total_model_s, 2), avg_vis_tokens=round(total_vis_tokens / step))
                return

            if act.kind == "need_full_screen":
                self._rewind_vision_slot(session, sys_mark, draft_session=draft_session)
                self._emit_step_done(step, "stream", decision, act, raw, out_toks, timings, None, dry_run, run_dir, frame, save_frames)
                if decision.use_delta and tracker.reject(decision.rect, decision.all_clusters):
                    log_line(f"Step {step}: Cluster abgelehnt ({decision.rect}) -> wechsle zu nächstem Delta-Cluster")
                else:
                    log_line(f"Step {step}: Modell fordert full_screen an")
                    force_full = True
                continue

            if act.kind == "wait" and act.raw.strip().lower() in ("wait", "skip", "ignore") and decision.use_delta:
                self._rewind_vision_slot(session, sys_mark, draft_session=draft_session)
                self._emit_step_done(step, "stream", decision, act, raw, out_toks, timings, None, dry_run, run_dir, frame, save_frames)
                tracker.absorb_region(decision.rect, frame)
                has_more = tracker.reject(decision.rect, decision.all_clusters)
                log_line(f"Step {step}: Cluster geskippt & in Baseline absorbiert ({decision.rect}, more={has_more})")
                if not has_more:
                    time.sleep(0.08)
                continue

            if act.kind == "wait" and act.raw.strip().lower() not in ("wait", "skip", "ignore"):
                self._rewind_vision_slot(session, sys_mark, draft_session=draft_session)
                self._emit_step_done(step, "stream", decision, act, raw, out_toks, timings, None, dry_run, run_dir, frame, save_frames)
                log_line(f"Step {step}: Ungültige Modell-Antwort verworfen -> frisches OVERVIEW")
                force_full = True
                continue

            # Stuck-click guard: if the model clicks the exact same spot 2x on the same delta crop
            # (e.g. a phantom baseline ghost where an object already disappeared), absorb it cleanly!
            if decision.use_delta and act.point is not None and last_point is not None and last_click_rect == decision.rect:
                if abs(act.point[0] - last_point[0]) <= 24 and abs(act.point[1] - last_point[1]) <= 24:
                    same_click_streak += 1
                else:
                    same_click_streak = 0
            else:
                same_click_streak = 0

            if same_click_streak >= 2 and decision.use_delta:
                self._rewind_vision_slot(session, sys_mark, draft_session=draft_session)
                self._emit_step_done(step, "stream", decision, act, raw, out_toks, timings, None, dry_run, run_dir, frame, save_frames)
                tracker.absorb_region(decision.rect, frame)
                same_click_streak = 0
                log_line(f"Step {step}: Phantom-Cluster ({decision.rect}) nach Wiederhol-Klick in Baseline absorbiert")
                continue

            if history and act.history_label() in history[-1] and act.kind in ("type", "open_app"):
                self._rewind_vision_slot(session, sys_mark, draft_session=draft_session)
                self._emit_step_done(step, "stream", decision, act, raw, out_toks, timings, None, dry_run, run_dir, frame, save_frames)
                log_line(f"Step {step}: Repeat-Guard blockiert doppeltes {act.summary()} -> frisches OVERVIEW")
                history.append(f"NOTE: {act.history_label()} already done — continue or emit done")
                force_full = True
                continue

            if act.kind == "open_app":
                force_full = True
            if act.point is not None:
                last_point = act.point
                last_click_rect = decision.rect if decision.use_delta else None

            # TRUE PIPELINING + ZERO-POLLUTION VISION SLOT:
            # Execute OS CGEvent on background thread WHILE rewinding the active vision slot
            # cleanly back to `sys_mark` (0.05 ms) so the next Delta crop grounds in an unpolluted
            # 0-1000 coordinate frame while keeping the cached system prefix warm.
            exec_future = self.exec_pool.submit(execute_action, bridge, act, dry_run=dry_run)
            self._rewind_vision_slot(session, sys_mark, draft_session=draft_session)
            aborted, detail = exec_future.result()
            self._emit_step_done(step, "stream", decision, act, raw, out_toks, timings, None, dry_run, run_dir, frame, save_frames)
            if not hide_hud:
                bridge.hud(f"{act.summary()} · {timings['total_ms']} ms", rect=decision.rect if decision.use_delta else None, point=act.point, accent_red=False)

            history.append(f"{step}. {act.history_label()}")
            note = extract_thought_note(raw)
            if note:
                last_note = note
            log_line(f"Step {step}: exec -> {detail} (aborted={aborted})")
            if aborted:
                emit("aborted", reason="kill_switch")
                return

        emit("finished", mode="stream", steps=step, total_s=round(total_model_s, 2), avg_vis_tokens=round(total_vis_tokens / max(1, step)), hit_limit=True)

    @staticmethod
    def _rewind_vision_slot(
        session: Session,
        sys_mark: tuple,
        *,
        draft_session: NeuralDraftSession | None = None,
    ) -> None:
        """Rewinds the active visual turn back to `sys_mark` in O(1) (~0.05 ms) so stale
        full-screen Overview tokens never pull subsequent zoomed Delta 0-1000 coordinates.
        """
        session.rewind(sys_mark)
        if draft_session is not None:
            draft_session.rewind_to_sys_mark()

    @staticmethod
    def _commit_neutral_turn(
        session: Session,
        pre_decode_mark: tuple,
        action_label: str,
        *,
        think: bool,
        draft_session: NeuralDraftSession | None = None,
    ) -> None:
        """Rewinds ONLY the raw decoded assistant tokens (keeping the new image permanently
        in the growing KV cache!) and commits a clean coordinate-free confirmation so greedy
        induction heads never copy-collapse into repeating the previous box or thought prose.
        """
        session.rewind(pre_decode_mark)
        closing = f"</think>\n\nOK ({action_label}).<|im_end|>\n" if think else f"OK ({action_label}).<|im_end|>\n"
        session.text(closing)
        session.flush()
        if draft_session is not None:
            draft_session.commit_neutral_turn(action_label, think=think)

    def _infer_stream_step(
        self,
        session: Session,
        decision: FrameDecision,
        goal: str,
        active_app: str,
        history: list[str],
        step_px: int,
        think: bool,
        step: int,
        bridge: BridgeClient,
        hide_hud: bool,
        *,
        drafter: SuffixDrafter | None = None,
        draft_session: NeuralDraftSession | None = None,
        last_note: str = "",
    ) -> tuple[ParsedAction, str, int, tuple, dict]:
        vision, proc = self.model.vision_tower, self.processor.image_processor
        t0 = time.perf_counter()
        emit("step_start", step=step, view=decision.kind_label, crop=decision.crop_str, vision_tokens=decision.vis_tokens)
        if not hide_hud:
            bridge.hud(f"{decision.kind_label} · {decision.vis_tokens} Tokens", rect=decision.rect if decision.use_delta else None, accent_red=True)

        batch_tokens = encode(vision, proc, decision.images)
        t_enc = time.perf_counter()

        # Secondary parallel clusters (#1..#K-1) without raw pixel coordinates (prevents box poisoning)
        if decision.use_delta and len(decision.images) > 1:
            for idx in range(len(decision.images) - 1):
                c_img = decision.images[idx]
                c_rect = decision.delta_rects[idx]
                session.text("<|im_start|>user\n")
                session.image(t0, c_rect, batch_tokens[idx], c_img.shape[0] // step_px, c_img.shape[1] // step_px)
                session.text(
                    f"\nParallel changed region #{idx + 1}.<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\nNoted.<|im_end|>\n"
                )

        primary_img = decision.images[-1]
        session.text("<|im_start|>user\n")
        session.image(t0, decision.rect, batch_tokens[-1], primary_img.shape[0] // step_px, primary_img.shape[1] // step_px)

        asst_prefix = STREAM_THINK_ASSISTANT if think else STREAM_ASSISTANT
        max_out = MAX_STREAM_THINK_OUT_TOKENS if think else MAX_STREAM_OUT_TOKENS
        prompt_tail = (
            "\n"
            + stream_step_prompt(
                goal,
                decision.view_label,
                history,
                active_app=active_app,
                think=think,
                goal_in_system=True,
                last_note=last_note,
            )
            + asst_prefix
        )
        session.text(prompt_tail)
        session.flush()
        # Zero-cost checkpoint right after the single prefill sweep (0 queued tokens -> 0.05 ms).
        pre_decode_mark = session.checkpoint()
        if draft_session is not None:
            rects_for_draft = decision.delta_rects if decision.use_delta else [decision.rect]
            draft_session.prefill_turn(
                t0, decision.images, rects_for_draft, step_px, prompt_tail, use_delta=decision.use_delta
            )
        t_pre = time.perf_counter()

        raw, out_toks = session.answer(
            max_tokens=max_out,
            stop_on_bracket=False,
            stop_after_command=True,
            expect_think_close=think,
            drafter=drafter,
            draft_session=draft_session,
        )
        t_done = time.perf_counter()

        act = parse_stream_action(raw, decision.rect, rects=decision.delta_rects if decision.use_delta else None)
        timings = {
            "total_s": t_done - t0,
            "total_ms": round((t_done - t0) * 1000),
            "encode_ms": round((t_enc - t0) * 1000),
            "prefill_ms": round((t_pre - t_enc) * 1000),
            "decode_ms": round((t_done - t_pre) * 1000),
            "spec_summary": session.last_spec_stats.summary(),
        }
        return act, raw, out_toks, pre_decode_mark, timings

    # MARK: - Stateless Full-Screen / Classic ReAct Loop

    def _run_react_loop(
        self,
        bridge: BridgeClient,
        goal: str,
        screen_w: int,
        screen_h: int,
        max_steps: int,
        dry_run: bool,
        run_dir: Path,
        *,
        think: bool,
        hide_hud: bool,
        save_frames: bool,
        drafter: SuffixDrafter | None = None,
        draft_session: NeuralDraftSession | None = None,
    ) -> None:
        vision, proc = self.model.vision_tower, self.processor.image_processor
        step_px = token_edge(proc)
        sc_w, sc_h = snap_for_step(screen_w, screen_h, 1152, step_px)
        full_rect = (0, 0, screen_w, screen_h)
        vis_tokens = (sc_w // step_px) * (sc_h // step_px)
        history: list[str] = []
        last_note: str = ""
        total_model_s = 0.0

        step = 0
        while max_steps <= 0 or step < max_steps:
            step += 1
            if self.stop_event.is_set():
                emit("aborted", reason="user_stop")
                return

            frame, hdr = bridge.grab(wait_dirty_ms=0)
            if hdr.get("aborted") or self.stop_event.is_set():
                emit("aborted", reason="kill_switch")
                return

            active_app = str(bridge.info().get("frontmost", ""))
            t0 = time.perf_counter()
            img = np.array(Image.fromarray(frame).resize((sc_w, sc_h), Image.Resampling.BICUBIC))
            emit("step_start", step=step, view="ReAct", crop=f"{sc_w}×{sc_h}", vision_tokens=vis_tokens)
            if not hide_hud:
                bridge.hud(f"ReAct · {vis_tokens} Tokens", accent_red=True)

            tokens = encode(vision, proc, [img])[0]
            t_enc = time.perf_counter()

            session = Session(self.model, self.processor)
            # Identical system prompt, step prompt, thinking prefix, token budget, and parser
            # as Delta Stream — the ONLY difference is stateless full-screen encoding every step.
            asst_prefix = STREAM_THINK_ASSISTANT if think else STREAM_ASSISTANT
            max_out = MAX_STREAM_THINK_OUT_TOKENS if think else MAX_STREAM_OUT_TOKENS
            sys_msg = f"<|im_start|>system\n{agent_system_prompt(goal, think=think)}<|im_end|>\n"
            prompt_tail = (
                "\n"
                + stream_step_prompt(
                    goal,
                    "full desktop screen (0-1000 coordinates of THIS image)",
                    history,
                    active_app=active_app,
                    think=think,
                    goal_in_system=True,
                    last_note=last_note,
                )
                + asst_prefix
            )
            session.text(sys_msg + "<|im_start|>user\n")
            session.image(0.0, full_rect, tokens, sc_h // step_px, sc_w // step_px)
            session.text(prompt_tail)
            session.flush()
            if draft_session is not None:
                draft_session.reset_for_overview(sys_msg)
                draft_session.prefill_turn(0.0, [img], [full_rect], step_px, prompt_tail, use_delta=False)
            t_pre = time.perf_counter()

            raw, out_toks = session.answer(
                max_tokens=max_out,
                stop_on_bracket=False,
                stop_after_command=True,
                expect_think_close=think,
                drafter=drafter,
                draft_session=draft_session,
            )
            t_done = time.perf_counter()

            act = parse_stream_action(raw, full_rect)
            total_model_s += t_done - t0
            timings = {
                "total_s": t_done - t0,
                "total_ms": round((t_done - t0) * 1000),
                "encode_ms": round((t_enc - t0) * 1000),
                "prefill_ms": round((t_pre - t_enc) * 1000),
                "decode_ms": round((t_done - t_pre) * 1000),
                "spec_summary": session.last_spec_stats.summary(),
            }
            decision = FrameDecision(False, full_rect, [], [], 1.0, [img], vis_tokens, "ReAct", f"{sc_w}×{sc_h}", "")

            aborted, detail = (False, "")
            if act.kind != "done":
                aborted, detail = execute_action(bridge, act, dry_run=dry_run)

            self._emit_step_done(step, "react", decision, act, raw, out_toks, timings, None, dry_run, run_dir, frame, save_frames)
            if not hide_hud:
                bridge.hud(f"{act.summary()} · {timings['total_ms']} ms", point=act.point, accent_red=False)

            if act.kind == "done":
                log_line(f"DONE [ReAct] nach {step} Schritten ({total_model_s:.2f}s)")
                emit("finished", mode="react", steps=step, total_s=round(total_model_s, 2), avg_vis_tokens=vis_tokens)
                return

            history.append(f"{step}. {act.history_label()}")
            note = extract_thought_note(raw)
            if note:
                last_note = note
            log_line(f"Step {step} [ReAct]: exec -> {detail} (aborted={aborted})")
            if aborted:
                emit("aborted", reason="kill_switch")
                return

        emit("finished", mode="react", steps=step, total_s=round(total_model_s, 2), avg_vis_tokens=vis_tokens, hit_limit=True)

    def _emit_step_done(
        self,
        step: int,
        mode: str,
        decision: FrameDecision,
        act: ParsedAction,
        raw: str,
        out_toks: int,
        timings: dict,
        frame_path: Path | None,
        dry_run: bool,
        run_dir: Path,
        frame: np.ndarray,
        save_frames: bool,
    ) -> None:
        if save_frames and frame_path is None:
            frame_path = self.frame_saver.save_async(
                run_dir,
                step,
                frame,
                decision.rect,
                act.point,
                f"{decision.crop_str} ({decision.vis_tokens} tok, {timings['total_ms']}ms) -> {act.summary()}",
                kind=decision.kind_label,
                extra_rects=decision.delta_rects if decision.use_delta else None,
            )
        spec_note = f" · {timings['spec_summary']}" if timings.get("spec_summary") else ""
        log_line(
            f"Step {step} [{decision.kind_label}]: raw={raw[-180:]!r} -> {act.summary()} "
            f"({timings['total_ms']}ms: enc {timings['encode_ms']} + pre {timings['prefill_ms']} + dec {timings['decode_ms']}{spec_note})"
        )
        emit(
            "step_done",
            step=step,
            mode=mode,
            view=decision.kind_label,
            crop=decision.crop_str,
            vision_tokens=decision.vis_tokens,
            out_tokens=out_toks,
            encode_ms=timings["encode_ms"],
            prefill_ms=timings["prefill_ms"],
            decode_ms=timings["decode_ms"],
            total_ms=timings["total_ms"],
            action_kind=act.kind,
            action_summary=act.summary(),
            raw_output=(raw.split("</think>")[-1].strip() if "</think>" in raw else raw.strip())[:140],
            point=list(act.point) if act.point else None,
            frame_path=str(frame_path) if frame_path else None,
            dry_run=dry_run,
        )


def main() -> None:
    worker = Worker()
    cmd_queue: queue.Queue[dict | None] = queue.Queue()

    def reader() -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            cmd = msg.get("cmd")
            if cmd == "stop":
                worker.stop_event.set()
            elif cmd == "quit":
                worker.stop_event.set()
                cmd_queue.put(None)
                return
            else:
                cmd_queue.put(msg)
        cmd_queue.put(None)

    threading.Thread(target=reader, daemon=True).start()
    emit("ready", models=cached_models())

    try:
        while True:
            msg = cmd_queue.get()
            if msg is None:
                break
            cmd = msg.get("cmd")
            if cmd == "list_models":
                emit("models", models=cached_models())
            elif cmd == "load_model":
                model_id = str(msg.get("model") or DEFAULT_MODEL).strip()
                try:
                    worker.ensure_model(model_id)
                except (IncompatibleModelError, Exception) as exc:
                    emit("error", message=str(exc))
            elif cmd == "run":
                worker.run_task(msg)
    finally:
        worker.frame_saver.shutdown()
        worker.exec_pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
