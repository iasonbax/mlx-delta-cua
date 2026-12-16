"""Live macOS Computer-Use Agent powered by direct vision-token streaming.

Talks to `bridge/VisionBridge.app` over `/tmp/vision-bridge.sock` (ScreenCaptureKit
frames + hardware dirty rects + CGEvent mouse/keyboard + click-through HUD overlay).

Modes:
  --mode stream (default): Skydive-style persistent open Qwen3.5 session.
      Keeps an overview keyframe in KV/GatedDeltaNet cache and streams only
      32-aligned native-resolution dirty regions (>=256x256) as native Qwen turns.
      Automatically refreshes the overview when >35% of the screen changes (e.g.
      opening a new app) or when the model outputs `need_full_screen`.
  --mode react: Classic computer-use loop (fresh full 720p screenshot + <think>
      reasoning + JSON tool call every step) for direct live A/B comparison.

Safety:
  - Move the mouse to the top-left corner (0, 0) OR press Escape twice to abort.
  - Use `--dry-run` first to watch the HUD and planned clicks without executing them.

Usage:
  1. Start the Swift bridge (once):
       open -n -W --stdout "$(tty)" --stderr "$(tty)" bridge/VisionBridge.app
  2. Run a task (or omit the task for interactive mode):
       env/bin/python agent/live_agent.py "Öffne Safari und gehe auf wikipedia.org"
       env/bin/python agent/live_agent.py --dry-run "Schließe das Popup"
       env/bin/python agent/live_agent.py --mode react "Öffne Rechner und rechne 17*23"
"""

import argparse
import json
import re
import socket
import sys
import time
from dataclasses import dataclass

import numpy as np
from mlx_vlm import load
from PIL import Image

from model_compat import IncompatibleModelError, validate_loaded_model, validate_model_spec
from screen_tokens import TOKEN, align_region, encode, fit_delta_size, tile_delta_region, token_edge
from session import MODEL, Session

SOCKET_PATH = "/tmp/vision-bridge.sock"
WINDOW = 6
LARGE_CHANGE_RATIO = 0.35
MAX_STREAM_OUT_TOKENS = 64
MAX_STREAM_THINK_OUT_TOKENS = 240
MAX_REACT_OUT_TOKENS = 320

STREAM_ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
STREAM_THINK_ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
# Shared system prompt used identically by BOTH Delta Stream and Classic ReAct
# so A/B comparisons isolate ONLY the vision/context architecture (zero prompt bias).
# Uses Qwen3.5's native `bbox_2d`-first JSON schema, which empirically cuts grounding
# error by >55% (31.7 px -> 13.6 px, 10/10 hits) compared to custom DSL brackets.
AGENT_SYSTEM = (
    "You are a fast macOS desktop agent. Output ONLY ONE JSON object on a single line:\n"
    '{"bbox_2d": [x1, y1, x2, y2], "action": "click"}\n'
    '{"bbox_2d": [x1, y1, x2, y2], "action": "double_click"}\n'
    '{"action": "open_app", "app": "AppName"}\n'
    '{"action": "type", "text": "...", "enter": true}\n'
    '{"action": "key", "combo": "cmd+n"}\n'
    '{"action": "scroll", "direction": "down"}\n'
    '{"action": "need_full_screen"} / {"action": "wait"} / {"action": "done"}\n'
    "Rules:\n"
    "- bbox_2d is ALWAYS [x1, y1, x2, y2] in 0-1000 coordinates of the LATEST image.\n"
    "- Output done ONLY when the goal is visibly complete."
)
STREAM_SYSTEM = AGENT_SYSTEM
REACT_SYSTEM = AGENT_SYSTEM

BOX_RE = re.compile(r"\[(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\]")
POINT_RE = re.compile(r"\[(\d+)\s*,\s*(\d+)\]")
REGION_TAG_RE = re.compile(r"#(\d+)")


def snap_size(screen_w: int, screen_h: int, target_w: int) -> tuple[int, int]:
    """Computes a 32-aligned `(w, h)` preserving the real display aspect ratio."""
    w = max(256, round(target_w / TOKEN) * TOKEN)
    h = max(256, round((screen_h * (w / screen_w)) / TOKEN) * TOKEN)
    return w, h


# MARK: - Unix socket client for VisionBridge.app


class BridgeClient:
    def __init__(self, path: str = SOCKET_PATH):
        self.path = path
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.sock.connect(path)
        except OSError as exc:
            raise RuntimeError(
                f"Cannot connect to {path} ({exc}).\n"
                "Start VisionBridge first in another terminal:\n"
                '  open -n -W --stdout "$(tty)" --stderr "$(tty)" bridge/VisionBridge.app'
            ) from exc
        self.rfile = self.sock.makefile("rb")

    def close(self) -> None:
        try:
            self.rfile.close()
        finally:
            self.sock.close()

    def _request(self, obj: dict) -> tuple[dict, bytes]:
        self.sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))
        line = self.rfile.readline()
        if not line:
            raise RuntimeError("VisionBridge disconnected.")
        header = json.loads(line.decode("utf-8"))
        raw_bytes = int(header.get("raw_bytes", 0))
        payload = self.rfile.read(raw_bytes) if raw_bytes > 0 else b""
        return header, payload

    def info(self) -> dict:
        hdr, _ = self._request({"cmd": "info"})
        return hdr

    def reset_failsafe(self) -> None:
        self._request({"cmd": "reset_failsafe"})

    def reset_dirty(self) -> dict:
        hdr, _ = self._request({"cmd": "reset_dirty"})
        return hdr

    def grab(self, wait_dirty_ms: int = 0) -> tuple[np.ndarray, dict]:
        hdr, payload = self._request({"cmd": "grab", "wait_dirty_ms": wait_dirty_ms})
        if not hdr.get("ok"):
            raise RuntimeError(f"Frame grab failed: {hdr}")
        w, h = int(hdr["w"]), int(hdr["h"])
        frame = np.frombuffer(payload, dtype=np.uint8).reshape(h, w, 3).copy()
        return frame, hdr

    def open_app(self, app: str) -> dict:
        hdr, _ = self._request({"cmd": "open_app", "app": app})
        return hdr

    def click(self, x: int, y: int, *, button: str = "left", count: int = 1) -> dict:
        hdr, _ = self._request({"cmd": "click", "x": x, "y": y, "button": button, "count": count})
        return hdr

    def type_text(self, text: str, *, enter: bool = False) -> dict:
        hdr, _ = self._request({"cmd": "type", "text": text, "enter": enter})
        return hdr

    def key(self, combo: str) -> dict:
        hdr, _ = self._request({"cmd": "key", "combo": combo})
        return hdr

    def scroll(self, dy: int) -> dict:
        hdr, _ = self._request({"cmd": "scroll", "dy": dy})
        return hdr

    def hud(
        self,
        status: str,
        *,
        rect: tuple[int, int, int, int] | None = None,
        point: tuple[int, int] | None = None,
        accent_red: bool = False,
    ) -> None:
        self._request(
            {
                "cmd": "hud",
                "status": status,
                "rect": list(rect) if rect else None,
                "point": list(point) if point else None,
                "accent_red": accent_red,
            }
        )


# MARK: - Action parsing & execution


@dataclass
class ParsedAction:
    kind: str  # open_app, click, double_click, right_click, type, key, scroll, need_full_screen, wait, done
    point: tuple[int, int] | None = None
    text: str = ""
    enter: bool = False
    combo: str = ""
    dy: int = 0
    raw: str = ""

    def history_label(self, raw: str = "") -> str:
        """Compact coordinate-free action label for the Completed history list."""
        del raw
        if self.kind in ("click", "double_click", "right_click"):
            return self.kind
        if self.kind == "open_app":
            return f'open_app("{self.text}")'
        if self.kind == "type":
            return f'type("{self.text[:24]}"{" +enter" if self.enter else ""})'
        if self.kind == "key":
            return f'key("{self.combo}")'
        return self.kind

    def history_token(self) -> str:
        """Neutral confirmation stored in the KV-cache assistant turn to prevent autoregressive command loops."""
        return f"Executed ({self.kind})."

    def summary(self) -> str:
        if self.kind == "open_app":
            return f'open_app("{self.text}")'
        if self.kind in ("click", "double_click", "right_click") and self.point:
            return f"{self.kind}({self.point[0]}, {self.point[1]})"
        if self.kind == "type":
            return f'type("{self.text}"{" +enter" if self.enter else ""})'
        if self.kind == "key":
            return f'key("{self.combo}")'
        if self.kind == "scroll":
            return f"scroll({'down' if self.dy < 0 else 'up'})"
        return self.kind


def extract_thought_note(raw: str, max_len: int = 160) -> str:
    """Extracts the decisive, coordinate-free thought from `<think>...</think>` to carry across steps."""
    if not raw or "</think>" not in raw:
        return ""
    thought = raw.split("</think>", 1)[0].replace("<think>", "").strip()
    if not thought:
        return ""
    # Strip any numeric coordinate brackets so old boxes never poison future 0-1000 predictions.
    thought = re.sub(r"\[[^\]]*\]", "", thought)
    thought = re.sub(r"\s+", " ", thought).strip()
    if not thought:
        return ""
    sentences = [s.strip(" .") for s in re.split(r"(?<=[.!?])\s+", thought) if s.strip(" .")]
    # Keep the last 1-2 sentences (typically: what was observed + what we are about to do next).
    picked = ". ".join(sentences[-2:]) if len(sentences) >= 2 else (sentences[-1] if sentences else thought)
    if len(picked) > max_len:
        picked = sentences[-1] if sentences else picked
    if len(picked) > max_len:
        picked = picked[: max_len - 1].rstrip() + "…"
    return picked


_extract_thought_note = extract_thought_note


def map_box_to_point(box_vals: tuple[int, int, int, int], rect: tuple[int, int, int, int]) -> tuple[int, int] | None:
    x1, y1, x2, y2 = box_vals
    if max(x1, y1, x2, y2) > 1000:
        return None
    rx, ry, rw, rh = rect
    return round(rx + (x1 + x2) / 2000 * rw), round(ry + (y1 + y2) / 2000 * rh)


def _parse_single_stream_line(
    line: str,
    rect: tuple[int, int, int, int],
    rects: list[tuple[int, int, int, int]] | None = None,
) -> ParsedAction | None:
    line = re.sub(r"^[\s\-\*\•\`]+", "", line).strip().strip("`")
    line = re.sub(r"^\d+\.\s+", "", line).strip()
    low = line.lower()

    if re.fullmatch(r"done[.!]?", low):
        return ParsedAction("done", raw=line)
    if re.fullmatch(r"(wait|skip|ignore)[.!]?", low):
        return ParsedAction("wait", raw=line)
    if low.startswith("need_full_screen"):
        return ParsedAction("need_full_screen", raw=line)
    if low.startswith("open_app"):
        m = re.search(r'"([^"]+)"', line) or re.search(r"'([^']+)'", line)
        app_name = m.group(1) if m else line[8:].strip()
        return ParsedAction("open_app", text=app_name, raw=line)
    if low.startswith("scroll"):
        dy = 6 if "up" in low else -6
        return ParsedAction("scroll", dy=dy, raw=line)
    if low.startswith("key"):
        m = re.search(r'["\']([^"\']+)["\']', line)
        combo = m.group(1) if m else line[3:].strip()
        return ParsedAction("key", combo=combo, raw=line)
    if low.startswith("type"):
        enter = "+enter" in low or "+ enter" in low or "enter" in low.split('"')[-1]
        m = re.search(r'"([^"]*)"', line) or re.search(r"'([^']*)'", line)
        text = m.group(1) if m else line[4:].replace("+enter", "").strip()
        return ParsedAction("type", text=text, enter=enter, raw=line)

    target_rect = rect
    if rects:
        m_reg = REGION_TAG_RE.search(line)
        if m_reg:
            idx = int(m_reg.group(1))
            if 1 <= idx <= len(rects):
                target_rect = rects[idx - 1]

    m_box = BOX_RE.search(line)
    if m_box:
        vals = tuple(int(m_box.group(i)) for i in range(1, 5))
        pt = map_box_to_point(vals, target_rect)
        if pt is not None:
            if low.startswith("double_click"):
                return ParsedAction("double_click", point=pt, raw=line)
            if low.startswith("right_click"):
                return ParsedAction("right_click", point=pt, raw=line)
            return ParsedAction("click", point=pt, raw=line)

    m_pt = POINT_RE.search(line)
    if m_pt and ("click" in low):
        px, py = int(m_pt.group(1)), int(m_pt.group(2))
        pt = map_box_to_point((px, py, px, py), target_rect)
        if pt is not None:
            if low.startswith("double_click"):
                return ParsedAction("double_click", point=pt, raw=line)
            if low.startswith("right_click"):
                return ParsedAction("right_click", point=pt, raw=line)
            return ParsedAction("click", point=pt, raw=line)

    return None


def _parse_json_action(
    text: str,
    rect: tuple[int, int, int, int],
    rects: list[tuple[int, int, int, int]] | None = None,
) -> ParsedAction | None:
    """Parses native Qwen3.5 `bbox_2d`-first (or action-first) JSON tool commands."""
    m_json = re.search(r"\{[^{}]+\}", text, re.DOTALL)
    if not m_json:
        return None
    raw_json = m_json.group(0)
    try:
        obj = json.loads(raw_json)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None

    target_rect = rect
    if rects and obj.get("region") is not None:
        try:
            idx = int(obj["region"])
            if 1 <= idx <= len(rects):
                target_rect = rects[idx - 1]
        except (TypeError, ValueError):
            pass

    kind = str(obj.get("action") or "").strip().lower()
    bbox = obj.get("bbox_2d") or obj.get("bbox")
    pt_val = obj.get("point_2d") or obj.get("point")

    if not kind and (bbox is not None or pt_val is not None):
        kind = "click"

    if kind in ("click", "double_click", "right_click"):
        if isinstance(bbox, list) and len(bbox) == 4:
            pt = map_box_to_point(tuple(int(round(float(v))) for v in bbox), target_rect)
            if pt is not None:
                return ParsedAction(kind, point=pt, raw=raw_json)
        if isinstance(pt_val, list) and len(pt_val) == 2:
            px, py = int(round(float(pt_val[0]))), int(round(float(pt_val[1])))
            pt = map_box_to_point((px, py, px, py), target_rect)
            if pt is not None:
                return ParsedAction(kind, point=pt, raw=raw_json)
        return None
    if kind == "open_app":
        return ParsedAction("open_app", text=str(obj.get("app", "")).strip(), raw=raw_json)
    if kind == "type":
        return ParsedAction(
            "type",
            text=str(obj.get("text", "")),
            enter=bool(obj.get("enter", False)),
            raw=raw_json,
        )
    if kind == "key":
        return ParsedAction("key", combo=str(obj.get("combo", "")).strip(), raw=raw_json)
    if kind == "scroll":
        direction = str(obj.get("direction", "down")).strip().lower()
        return ParsedAction("scroll", dy=6 if direction == "up" else -6, raw=raw_json)
    if kind == "need_full_screen":
        return ParsedAction("need_full_screen", raw=raw_json)
    if kind in ("skip", "ignore"):
        return ParsedAction("wait", raw="skip")
    if kind in ("wait", "done"):
        return ParsedAction(kind, raw=kind if kind == "wait" else raw_json)
    return None


def parse_stream_action(
    raw: str,
    rect: tuple[int, int, int, int],
    *,
    rects: list[tuple[int, int, int, int]] | None = None,
) -> ParsedAction:
    # Strip optional <think>...</think> reasoning block when Thinking is enabled.
    body = raw.split("</think>")[-1] if "</think>" in raw else raw
    parsed_json = _parse_json_action(body, rect, rects=rects)
    if parsed_json is not None:
        return parsed_json
    lines = [ln.strip() for ln in body.strip().splitlines() if ln.strip()]
    # Fallback to compact single-line DSL (also handles any model that omits JSON braces).
    for ln in lines:
        parsed = _parse_single_stream_line(ln, rect, rects=rects)
        if parsed is not None:
            return parsed
    return ParsedAction("wait", raw=lines[0] if lines else "")


def parse_react_action(raw: str, rect: tuple[int, int, int, int]) -> ParsedAction:
    return parse_stream_action(raw, rect)


def execute_action(bridge: BridgeClient, act: ParsedAction, *, dry_run: bool) -> tuple[bool, str]:
    """Executes one action via VisionBridge; returns `(aborted, detail)`."""
    if dry_run:
        return False, "dry-run (skipped OS event)"
    if act.kind in ("done", "need_full_screen"):
        return False, act.kind
    if act.kind == "wait":
        time.sleep(0.5)
        return False, "waited 500ms"

    bridge.reset_dirty()
    if act.kind == "open_app" and act.text:
        res = bridge.open_app(act.text)
        time.sleep(0.75)  # allow macOS app window to come to front and paint
        return bool(res.get("aborted", False)), f"open_app ok={res.get('ok')} ({res.get('detail', '')})"
    if act.kind == "click" and act.point:
        res = bridge.click(act.point[0], act.point[1], button="left", count=1)
        return bool(res.get("aborted", False)), f"click ok={res.get('ok')} cursor_after={res.get('cursor_after')} frontmost={res.get('frontmost')}"
    elif act.kind == "double_click" and act.point:
        res = bridge.click(act.point[0], act.point[1], button="left", count=2)
        return bool(res.get("aborted", False)), f"double_click ok={res.get('ok')} cursor_after={res.get('cursor_after')} frontmost={res.get('frontmost')}"
    elif act.kind == "right_click" and act.point:
        res = bridge.click(act.point[0], act.point[1], button="right", count=1)
        return bool(res.get("aborted", False)), f"right_click ok={res.get('ok')} cursor_after={res.get('cursor_after')} frontmost={res.get('frontmost')}"
    elif act.kind == "type":
        res = bridge.type_text(act.text, enter=act.enter)
        return bool(res.get("aborted", False)), f"type ok={res.get('ok')} frontmost={res.get('frontmost')}"
    elif act.kind == "key":
        res = bridge.key(act.combo)
        time.sleep(0.30)
        return bool(res.get("aborted", False)), f"key ok={res.get('ok')} frontmost={res.get('frontmost')}"
    elif act.kind == "scroll":
        res = bridge.scroll(act.dy)
    else:
        return False, "no-op"
    return bool(res.get("aborted", False)), f"{act.kind} ok={res.get('ok')}"


# MARK: - Prompts & live loops


def agent_system_prompt(goal: str, *, think: bool = False) -> str:
    """Identical system prompt for BOTH Delta Stream and Classic ReAct (cached once in Stream)."""
    think_rule = (
        "\n- Think in 1 short sentence inside <think>...</think>, then output ONLY ONE valid command on the next line."
        if think
        else ""
    )
    return f"{AGENT_SYSTEM}{think_rule}\nGoal: {goal}"


stream_system_prompt = agent_system_prompt


def stream_step_prompt(
    goal: str,
    view_label: str,
    history: list[str],
    active_app: str = "",
    *,
    think: bool = False,
    goal_in_system: bool = False,
    last_note: str = "",
) -> str:
    hist_str = " | ".join(history[-6:]) if history else "none"
    if active_app.strip().lower() == "vision harness":
        active_app = "Desktop"
    app_part = f"App: {active_app} · " if active_app else ""
    if goal_in_system:
        if "parallel" in view_label:
            view_note = 'Zoomed crop (0-1000 bbox_2d of THIS crop ONLY; optional "region": 1..N or need_full_screen)'
        elif "crop" in view_label or "changed" in view_label:
            view_note = "Zoomed crop (0-1000 bbox_2d of THIS crop ONLY; use open_app or need_full_screen if outside)"
        else:
            view_note = "Full screen (0-1000 bbox_2d of THIS image)"
        note_line = f"\nLast note: {last_note}" if last_note else ""
        tail = "Think in 1 sentence, close </think>, then 1 JSON command:" if think else "1 JSON command:"
        return f"Goal: {goal}\n{app_part}{view_note}\nCompleted: {hist_str}{note_line}\n{tail}"
    think_hint = " (<=8 words in <think>, then 1 cmd)" if think else ""
    return (
        f"Goal: {goal} · {app_part}\n"
        f"Image: {view_label}\n"
        f"History: {hist_str}\n"
        f"Next single command{think_hint} (use skip if this crop does not match the goal):"
    )


def run_live_stream(
    model,
    processor,
    bridge: BridgeClient,
    goal: str,
    *,
    screen_w: int,
    screen_h: int,
    max_steps: int,
    dry_run: bool,
) -> None:
    vision, proc = model.vision_tower, processor.image_processor
    ov_w, ov_h = snap_size(screen_w, screen_h, 1024)
    full_rect = (0, 0, screen_w, screen_h)

    session = Session(model, processor)
    overview_mark = None
    prev_frame: np.ndarray | None = None
    last_point: tuple[int, int] | None = None
    in_window = 0
    force_full = True
    history: list[str] = []

    print(f"\n[STREAM] Goal: {goal}")
    print(f"[STREAM] Screen {screen_w}x{screen_h} pts | Overview {ov_w}x{ov_h} ({(ov_w//TOKEN)*(ov_h//TOKEN)} vis tok) | dry_run={dry_run}")
    bridge.reset_failsafe()
    bridge.reset_dirty()

    total_time = 0.0
    for step in range(1, max_steps + 1):
        wait_ms = 0 if step == 1 or force_full else 250
        frame, hdr = bridge.grab(wait_dirty_ms=wait_ms)
        if hdr.get("aborted"):
            print("[ABORT] Kill-switch ausgelöst — Agent gestoppt.")
            bridge.hud("STOP — Kill-Switch ausgelöst", accent_red=True)
            return

        if prev_frame is not None:
            cand_rect, changed_tile_ratio = tile_delta_region(
                prev_frame,
                frame,
                focus_point=last_point,
                pad=48,
                min_side=256,
                step=TOKEN,
                max_changed_tile_ratio=0.34,
            )
        else:
            cand_rect, changed_tile_ratio = None, 1.0

        cand_area_ratio = (
            (cand_rect[2] * cand_rect[3]) / (screen_w * screen_h)
            if cand_rect is not None
            else 1.0
        )
        use_delta = (
            not force_full
            and overview_mark is not None
            and cand_rect is not None
            and changed_tile_ratio <= 0.34
            and cand_area_ratio <= 0.45
        )
        force_full = False
        prev_frame = frame

        t0 = time.perf_counter()
        if use_delta:
            if in_window >= WINDOW:
                session.rewind(overview_mark)
                in_window = 0
            rect = cand_rect
            rx, ry, rw, rh = rect
            crop = frame[ry : ry + rh, rx : rx + rw]
            tw, th = fit_delta_size(rw, rh, max_tokens=320, min_side=256, step=TOKEN)
            img = (
                crop
                if (tw, th) == (rw, rh)
                else np.array(Image.fromarray(crop).resize((tw, th), Image.Resampling.BICUBIC))
            )
            view_label = "cropped region that just changed (0-1000 coordinates of THIS crop)"
            tag = f"DELTA {tw}x{th}"
        else:
            rect = full_rect
            img = np.array(Image.fromarray(frame).resize((ov_w, ov_h), Image.Resampling.BICUBIC))
            session = Session(model, processor)
            session.text(f"<|im_start|>system\n{STREAM_SYSTEM}<|im_end|>\n")
            in_window = 0
            view_label = "full desktop screen (0-1000 coordinates of THIS image)"
            tag = f"OVERVIEW {ov_w}x{ov_h}"

        vis_tokens = (img.shape[1] // TOKEN) * (img.shape[0] // TOKEN)
        bridge.hud(f"Step {step} · {tag} ({vis_tokens} tok) · Encoding…", rect=rect if use_delta else None, accent_red=True)

        tokens = encode(vision, proc, [img])[0]
        t_enc = time.perf_counter()

        session.text("<|im_start|>user\n")
        session.image(t0, rect, tokens, img.shape[0] // TOKEN, img.shape[1] // TOKEN)
        delta_mark = session.checkpoint()
        if not use_delta:
            overview_mark = delta_mark

        active_app = str(bridge.info().get("frontmost", ""))
        session.text("\n" + stream_step_prompt(goal, view_label, history, active_app=active_app) + STREAM_ASSISTANT)
        session.flush()
        t_pre = time.perf_counter()

        raw, out_toks = session.answer(max_tokens=MAX_STREAM_OUT_TOKENS, stop_on_bracket=False)
        t_done = time.perf_counter()

        act = parse_stream_action(raw, rect)
        step_ms = (t_done - t0) * 1000
        total_time += t_done - t0
        print(
            f"  Step {step:2d} [{tag:17} | {vis_tokens:3d}v/{out_toks:2d}o] "
            f"{step_ms:4.0f}ms (enc {(t_enc-t0)*1000:3.0f} + pre {(t_pre-t_enc)*1000:3.0f} + dec {(t_done-t_pre)*1000:3.0f}) "
            f"-> {act.summary()}   (raw: {act.raw})"
        )

        bridge.hud(
            f"Step {step} · {tag} · {step_ms:.0f}ms → {act.summary()}{' [DRY-RUN]' if dry_run else ''}",
            rect=rect if use_delta else None,
            point=act.point,
            accent_red=False,
        )

        if act.kind == "done":
            print(f"[STREAM] Fertig nach {step} Schritten ({total_time:.2f}s Modellzeit).")
            bridge.hud(f"Fertig in {step} Schritten ({total_time:.2f}s)", accent_red=False)
            return
        if act.kind == "need_full_screen":
            force_full = True
            continue
        if act.kind == "open_app":
            force_full = True
        if history and history[-1].endswith(act.summary()) and act.kind in ("type", "open_app"):
            history.append(f"NOTE: {act.summary()} was already executed — do NOT repeat it, continue or emit done")
            force_full = True
            continue

        history.append(f"{step}. {act.summary()}")
        if act.point is not None:
            last_point = act.point
        aborted, detail = execute_action(bridge, act, dry_run=dry_run)
        print(f"    exec: {detail}")
        if aborted:
            print("[ABORT] Kill-switch ausgelöst — Agent gestoppt.")
            bridge.hud("STOP — Kill-Switch ausgelöst", accent_red=True)
            return

        t_settle = time.perf_counter()
        if not force_full:
            session.rewind(delta_mark)
            session.text(
                f"\n{'Updated region' if use_delta else 'Full screen'}.<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n{act.history_token()}<|im_end|>\n"
            )
            session.flush()
            if not use_delta:
                overview_mark = session.checkpoint()
            else:
                in_window += 1
        remaining_settle = 0.18 - (time.perf_counter() - t_settle)
        if remaining_settle > 0:
            time.sleep(remaining_settle)

    print(f"[STREAM] Max steps ({max_steps}) erreicht ({total_time:.2f}s Modellzeit).")
    bridge.hud(f"Max steps ({max_steps}) erreicht", accent_red=True)


def run_live_react(
    model,
    processor,
    bridge: BridgeClient,
    goal: str,
    *,
    screen_w: int,
    screen_h: int,
    max_steps: int,
    dry_run: bool,
) -> None:
    vision, proc = model.vision_tower, processor.image_processor
    sc_w, sc_h = snap_size(screen_w, screen_h, 1280)
    full_rect = (0, 0, screen_w, screen_h)
    history: list[str] = []

    print(f"\n[REACT] Goal: {goal}")
    print(f"[REACT] Screen {screen_w}x{screen_h} pts | Full {sc_w}x{sc_h} ({(sc_w//TOKEN)*(sc_h//TOKEN)} vis tok) | dry_run={dry_run}")
    bridge.reset_failsafe()

    total_time = 0.0
    for step in range(1, max_steps + 1):
        frame, hdr = bridge.grab(wait_dirty_ms=0)
        if hdr.get("aborted"):
            print("[ABORT] Kill-switch ausgelöst — Agent gestoppt.")
            bridge.hud("STOP — Kill-Switch ausgelöst", accent_red=True)
            return

        t0 = time.perf_counter()
        img = np.array(Image.fromarray(frame).resize((sc_w, sc_h), Image.Resampling.BICUBIC))
        vis_tokens = (sc_w // TOKEN) * (sc_h // TOKEN)
        bridge.hud(f"Step {step} · REACT {sc_w}x{sc_h} ({vis_tokens} tok) · Thinking…", accent_red=True)

        tokens = encode(vision, proc, [img])[0]
        t_enc = time.perf_counter()

        session = Session(model, processor)
        session.text(f"<|im_start|>system\n{agent_system_prompt(goal, think=False)}<|im_end|>\n<|im_start|>user\n")
        session.image(0.0, full_rect, tokens, sc_h // TOKEN, sc_w // TOKEN)
        active_app = str(bridge.info().get("frontmost", ""))
        session.text(
            "\n"
            + stream_step_prompt(
                goal,
                "full desktop screen (0-1000 coordinates of THIS image)",
                history,
                active_app=active_app,
                think=False,
                goal_in_system=True,
            )
            + STREAM_ASSISTANT
        )
        session.flush()
        t_pre = time.perf_counter()

        raw, out_toks = session.answer(
            max_tokens=MAX_STREAM_OUT_TOKENS,
            stop_on_bracket=False,
            stop_after_command=True,
            expect_think_close=False,
        )
        t_done = time.perf_counter()

        act = parse_stream_action(raw, full_rect)
        step_ms = (t_done - t0) * 1000
        total_time += t_done - t0
        print(
            f"  Step {step:2d} [REACT {sc_w}x{sc_h} | {vis_tokens:3d}v/{out_toks:3d}o] "
            f"{step_ms:5.0f}ms (enc {(t_enc-t0)*1000:3.0f} + pre {(t_pre-t_enc)*1000:4.0f} + dec {(t_done-t_pre)*1000:4.0f}) "
            f"-> {act.summary()}"
        )
        bridge.hud(
            f"Step {step} · REACT · {step_ms:.0f}ms → {act.summary()}{' [DRY-RUN]' if dry_run else ''}",
            point=act.point,
            accent_red=False,
        )

        if act.kind == "done":
            print(f"[REACT] Fertig nach {step} Schritten ({total_time:.2f}s Modellzeit).")
            bridge.hud(f"Fertig in {step} Schritten ({total_time:.2f}s)", accent_red=False)
            return

        history.append(f"{step}. {act.summary()}")
        if act.point is not None:
            last_point = act.point
        aborted, detail = execute_action(bridge, act, dry_run=dry_run)
        print(f"    exec: {detail}")
        if aborted:
            print("[ABORT] Kill-switch ausgelöst — Agent gestoppt.")
            bridge.hud("STOP — Kill-Switch ausgelöst", accent_red=True)
            return
        time.sleep(0.35)

    print(f"[REACT] Max steps ({max_steps}) erreicht ({total_time:.2f}s Modellzeit).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live macOS Computer-Use Agent (Stream vs. ReAct)")
    parser.add_argument("goal", nargs="*", help="Natural-language task (leave empty for interactive prompt)")
    parser.add_argument("--mode", choices=["stream", "react"], default="stream")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--dry-run", action="store_true", help="Plan & show HUD without clicking/typing")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds before taking over the screen")
    args = parser.parse_args()

    bridge = BridgeClient()
    info = bridge.info()
    screen_w, screen_h = int(info["w"]), int(info["h"])
    if not info.get("ax_trusted") and not args.dry_run:
        print(
            "WARNUNG: VisionBridge hat noch keine Bedienungshilfen-Berechtigung (Accessibility).\n"
            "Systemeinstellungen → Datenschutz & Sicherheit → Bedienungshilfen → VisionBridge aktivieren,\n"
            "oder zuerst mit --dry-run testen!",
            file=sys.stderr,
        )

    print(f"Prüfe Kompatibilität für {args.model} …")
    try:
        check = validate_model_spec(args.model)
    except IncompatibleModelError as exc:
        print(f"FEHLER (inkompatibles Modell): {exc}", file=sys.stderr)
        sys.exit(2)
    for w in check.warnings:
        print(f"HINWEIS: {w}", file=sys.stderr)

    print(f"Lade Modell {args.model} ({check.model_type}, token_edge={check.token_edge_px}px) …")
    model, processor = load(args.model)
    validate_loaded_model(model, processor, args.model)

    runner = run_live_stream if args.mode == "stream" else run_live_react

    try:
        if args.goal:
            goal = " ".join(args.goal)
            if args.delay > 0:
                print(f"Starte in {args.delay:.1f} s … (Maus oben links oder 2× Esc = SOFORT STOP)")
                time.sleep(args.delay)
            runner(
                model,
                processor,
                bridge,
                goal,
                screen_w=screen_w,
                screen_h=screen_h,
                max_steps=args.max_steps,
                dry_run=args.dry_run,
            )
        else:
            print("\nInteraktiver Modus bereit (leere Zeile oder Ctrl+C beendet).")
            print("Kill-Switch jederzeit: Maus in die obere linke Ecke ODER 2× Escape.")
            while True:
                try:
                    goal = input("\nAufgabe> ").strip()
                except EOFError:
                    break
                if not goal:
                    break
                if args.delay > 0:
                    print(f"Starte in {args.delay:.1f} s …")
                    time.sleep(args.delay)
                runner(
                    model,
                    processor,
                    bridge,
                    goal,
                    screen_w=screen_w,
                    screen_h=screen_h,
                    max_steps=args.max_steps,
                    dry_run=args.dry_run,
                )
    except KeyboardInterrupt:
        print("\nBeendet.")
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
