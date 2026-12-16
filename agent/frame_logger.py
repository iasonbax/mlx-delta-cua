"""Background thread-pool frame logger for zero-overhead annotated debug JPEGs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEBUG_ROOT = PROJECT_ROOT / "logs"
LOG_FILE = DEBUG_ROOT / "vision-harness.log"
RUNS_DIR = DEBUG_ROOT / "runs"


def make_run_dir(mode: str) -> Path:
    stamp = time.strftime("%H%M%S")
    run_dir = RUNS_DIR / f"{stamp}_{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def log_line(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    try:
        DEBUG_ROOT.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def _render_and_write_frame(
    out_path: Path,
    step: int,
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    point: tuple[int, int] | None,
    label: str,
    kind: str,
    extra_rects: list[tuple[int, int, int, int]] | None,
) -> None:
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.fromarray(frame).resize((1280, 720), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(img)
        sx, sy = 1280 / frame.shape[1], 720 / frame.shape[0]
        is_delta = kind.lower() == "delta"
        box_color = (52, 199, 89) if is_delta else (0, 122, 255)
        all_rects = extra_rects if extra_rects else [rect]
        for idx, (rx, ry, rw, rh) in enumerate(all_rects, 1):
            draw.rectangle((rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy), outline=box_color, width=3)
            if is_delta and len(all_rects) > 1:
                tx, ty = int(rx * sx) + 4, int(ry * sy) + 4
                draw.rectangle((tx - 2, ty - 2, tx + 22, ty + 14), fill=box_color)
                draw.text((tx + 2, ty), f"#{idx}", fill=(0, 0, 0))
        if point:
            cx, cy = point[0] * sx, point[1] * sy
            draw.ellipse((cx - 11, cy - 11, cx + 11, cy + 11), outline=(255, 59, 48), width=3)
            draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=(255, 59, 48))
        draw.rectangle((8, 8, 760, 34), fill=(0, 0, 0))
        draw.text((14, 14), f"Step {step} [{kind.upper()}]: {label}", fill=(255, 255, 255))
        img.save(out_path, quality=85)
    except Exception:
        pass


class AsyncFrameSaver:
    """Offloads PIL 2560x1440 -> 1280x720 resize & JPEG disk writes off the inference thread."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-frame-io")

    def save_async(
        self,
        run_dir: Path,
        step: int,
        frame: np.ndarray,
        rect: tuple[int, int, int, int],
        point: tuple[int, int] | None,
        label: str,
        *,
        kind: str = "step",
        extra_rects: list[tuple[int, int, int, int]] | None = None,
    ) -> Path:
        out_path = run_dir / f"step_{step:02d}_{kind.lower()}.jpg"
        # Copy slice reference safely so caller can drop/reuse frame immediately
        self._pool.submit(
            _render_and_write_frame,
            out_path,
            step,
            frame,
            rect,
            point,
            label,
            kind,
            list(extra_rects) if extra_rects else None,
        )
        return out_path

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
