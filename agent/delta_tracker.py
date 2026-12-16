"""Keyframe-anchored I-Frame / P-Frame delta tracker on Qwen's 32x32 token grid.

Unlike naive consecutive-frame diffing (`frame[t] - frame[t-1]`) — which leaves 2x
ghost trails behind moving targets and erases newly landed static targets after one turn —
this tracks changes relative to the exact `overview_frame` cached at `overview_mark`, and
suppresses recently rejected (`skip` / `need_full_screen`) clusters for a short TTL so the
agent immediately routes to the next active delta cluster without a full Overview reset.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from PIL import Image

from screen_tokens import align_region, fit_delta_size, tile_delta_clusters


@dataclass
class FrameDecision:
    use_delta: bool
    rect: tuple[int, int, int, int]
    delta_rects: list[tuple[int, int, int, int]]
    all_clusters: list[tuple[int, int, int, int]]
    changed_tile_ratio: float
    images: list[np.ndarray]
    vis_tokens: int
    kind_label: str
    crop_str: str
    view_label: str


class KeyframeDeltaTracker:
    """Manages Overview I-Frame baseline, 32x32 delta clustering, and rejected-cluster TTL."""

    def __init__(
        self,
        screen_w: int,
        screen_h: int,
        step_px: int,
        ov_w: int,
        ov_h: int,
        *,
        avoid_rect: tuple[int, int, int, int] | None = None,
        reject_ttl_s: float = 5.0,
    ) -> None:
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.step_px = step_px
        self.ov_w = ov_w
        self.ov_h = ov_h
        self.avoid_rect = avoid_rect
        self.reject_ttl_s = reject_ttl_s
        self.full_rect = (0, 0, screen_w, screen_h)
        self.overview_frame: np.ndarray | None = None
        self.rejected: list[tuple[tuple[int, int, int, int], float]] = []
        self.recent_skipped: list[tuple[float, float, float]] = []

    def _prune_recent_skipped(self, now: float | None = None) -> None:
        now_t = time.perf_counter() if now is None else now
        self.recent_skipped = [
            (sx, sy, t) for sx, sy, t in self.recent_skipped if now_t - t <= self.reject_ttl_s
        ]

    def _record_skipped(self, rect: tuple[int, int, int, int], now: float | None = None) -> None:
        now_t = time.perf_counter() if now is None else now
        self._prune_recent_skipped(now_t)
        cx, cy = rect[0] + rect[2] * 0.5, rect[1] + rect[3] * 0.5
        for i, (sx, sy, _) in enumerate(self.recent_skipped):
            if (cx - sx) ** 2 + (cy - sy) ** 2 <= 160.0 ** 2:
                self.recent_skipped[i] = (cx, cy, now_t)
                return
        self.recent_skipped.append((cx, cy, now_t))
        if len(self.recent_skipped) > 12:
            self.recent_skipped = self.recent_skipped[-12:]

    def is_rejected(self, cand: tuple[int, int, int, int], now: float | None = None) -> bool:
        now_t = time.perf_counter() if now is None else now
        self.rejected = [(r, t) for r, t in self.rejected if now_t - t <= self.reject_ttl_s]
        cx, cy = cand[0] + cand[2] * 0.5, cand[1] + cand[3] * 0.5
        for r, _ in self.rejected:
            rx, ry = r[0] + r[2] * 0.5, r[1] + r[3] * 0.5
            if abs(cx - rx) <= 96 and abs(cy - ry) <= 96:
                return True
        return False

    def reject(self, rect: tuple[int, int, int, int], all_clusters: list[tuple[int, int, int, int]]) -> bool:
        """Marks `rect` rejected and returns True if another unrejected cluster remains."""
        now_t = time.perf_counter()
        self.rejected.append((rect, now_t))
        self._record_skipped(rect, now=now_t)
        return any(not self.is_rejected(r, now=now_t) for r in all_clusters)

    def reset_keyframe(self, frame: np.ndarray) -> None:
        self.overview_frame = frame.copy()
        self.rejected.clear()
        self.recent_skipped.clear()

    def absorb_region(self, rect: tuple[int, int, int, int], frame: np.ndarray) -> None:
        """Absorbs a skipped or stale phantom region into the I-frame baseline.

        Eliminates phantom deltas where an object that existed in `overview_frame` was
        removed (leaving empty wallpaper) and permanently silences static skipped objects
        until new pixels actually enter that region.
        """
        if self.overview_frame is None or self.overview_frame.shape != frame.shape:
            return
        rx, ry, rw, rh = rect
        x0, y0 = max(0, rx), max(0, ry)
        x1, y1 = min(self.screen_w, rx + rw), min(self.screen_h, ry + rh)
        self.overview_frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
        self._record_skipped(rect)

    def _mask_excluded(self, baseline: np.ndarray, frame: np.ndarray) -> np.ndarray:
        if self.avoid_rect is None:
            return frame
        ax, ay, aw, ah = self.avoid_rect
        masked = frame.copy()
        x0, y0 = max(0, ax - 48), max(0, ay - 48)
        x1, y1 = min(self.screen_w, ax + aw + 48), min(self.screen_h, ay + ah + 48)
        masked[y0:y1, x0:x1] = baseline[y0:y1, x0:x1]
        masked[max(0, self.screen_h - 110) :, :] = baseline[max(0, self.screen_h - 110) :, :]
        return masked

    def _snap_compact_window(
        self,
        cluster: tuple[int, int, int, int],
        frontmost_window: tuple[int, int, int, int] | None,
        *,
        max_tokens: int = 256,
    ) -> tuple[tuple[int, int, int, int], bool]:
        """If a delta cluster falls inside a compact frontmost app window (e.g. Calculator,
        dialog, sheet, alert), snaps the delta crop to the 32-aligned full window so all
        controls in that window remain visible at 1:1 native pixel resolution.
        Large windows (maximized browsers, desktop, IDEs) exceed `max_tokens` and stay tight.
        """
        if frontmost_window is None:
            return cluster, False
        cx, cy, cw, ch = cluster
        wx, wy, ww, wh = frontmost_window
        ix0, iy0 = max(cx, wx), max(cy, wy)
        ix1, iy1 = min(cx + cw, wx + ww), min(cy + ch, wy + wh)
        if ix1 <= ix0 or iy1 <= iy0:
            return cluster, False
        aligned = align_region(
            frontmost_window,
            pad=16,
            min_side=256,
            bounds=(self.screen_w, self.screen_h),
            step=self.step_px,
        )
        aw, ah = aligned[2], aligned[3]
        if (aw // self.step_px) * (ah // self.step_px) <= max_tokens:
            return aligned, True
        return cluster, False

    def decide(
        self,
        frame: np.ndarray,
        *,
        force_full: bool,
        has_overview_mark: bool,
        focus_point: tuple[int, int] | None,
        frontmost_window: tuple[int, int, int, int] | None = None,
    ) -> FrameDecision:
        all_clusters: list[tuple[int, int, int, int]] = []
        delta_rects: list[tuple[int, int, int, int]] = []
        changed_tile_ratio = 1.0

        if self.overview_frame is not None and not force_full and has_overview_mark:
            cmp_frame = self._mask_excluded(self.overview_frame, frame)
            all_clusters, changed_tile_ratio = tile_delta_clusters(
                self.overview_frame,
                cmp_frame,
                focus_point=focus_point,
                pad=32,
                min_side=256,
                step=self.step_px,
                max_changed_tile_ratio=0.34,
                max_clusters=5,
                max_total_tokens=640,
            )
            unrejected = [r for r in all_clusters if not self.is_rejected(r)]
            candidates = unrejected if unrejected else all_clusters
            self._prune_recent_skipped()
            if len(candidates) > 1 and self.recent_skipped:
                # Spatial Round-Robin (Maximin / Farthest-Point Coverage): pick the cluster
                # maximally far from ALL recently skipped regions so unvisited areas anywhere
                # on screen are guaranteed to be inspected instead of ping-ponging between 2 corners.
                def _min_dist_sq(rect: tuple[int, int, int, int]) -> float:
                    cx = rect[0] + rect[2] * 0.5
                    cy = rect[1] + rect[3] * 0.5
                    return min((cx - sx) ** 2 + (cy - sy) ** 2 for sx, sy, _ in self.recent_skipped)

                candidates = sorted(candidates, key=_min_dist_sq)
            delta_rects = candidates
            if len(delta_rects) > 1:
                _, _, pw, ph = delta_rects[-1]
                if (pw // self.step_px) * (ph // self.step_px) <= 240:
                    delta_rects = [delta_rects[-1]]

        snapped_window = False
        if len(delta_rects) == 1 and frontmost_window is not None:
            snapped_rect, snapped_window = self._snap_compact_window(delta_rects[0], frontmost_window)
            if snapped_window:
                delta_rects = [snapped_rect]

        primary = delta_rects[-1] if delta_rects else None
        area_ratio = (primary[2] * primary[3]) / (self.screen_w * self.screen_h) if primary else 1.0
        use_delta = (
            not force_full
            and has_overview_mark
            and bool(delta_rects)
            and changed_tile_ratio <= 0.34
            and area_ratio <= 0.45
        )

        if use_delta:
            # Sub-token 1.5x upscaling for compact snapped app windows (e.g. Calculator with tiny
            # 50px buttons: 288x480 -> 416x736, 7.0 px avg error). General localized delta crops
            # stay at crisp native 1:1 (64-144 tokens -> ~70 ms ViT + ~480 ms prefill) where
            # native `bbox_2d`-first JSON already hits 10-23 px at ~2x higher frame rate.
            budget = (
                320
                if (len(delta_rects) == 1 and snapped_window)
                else (144 if len(delta_rects) == 1 else max(81, 192 // len(delta_rects)))
            )
            upscale = 1.5 if (len(delta_rects) == 1 and snapped_window) else 1.0
            imgs: list[np.ndarray] = []
            crop_strs: list[str] = []
            for rx, ry, rw, rh in delta_rects:
                crop = frame[ry : ry + rh, rx : rx + rw]
                cur_tokens = (rw // self.step_px) * (rh // self.step_px)
                if upscale > 1.0 and cur_tokens < budget:
                    up_w = max(256, round((rw * upscale) / self.step_px) * self.step_px)
                    up_h = max(256, round((rh * upscale) / self.step_px) * self.step_px)
                    tw, th = fit_delta_size(up_w, up_h, max_tokens=budget, min_side=256, step=self.step_px)
                else:
                    tw, th = fit_delta_size(rw, rh, max_tokens=budget, min_side=256, step=self.step_px)
                c_img = (
                    crop
                    if (tw, th) == (rw, rh)
                    else np.array(Image.fromarray(crop).resize((tw, th), Image.Resampling.BICUBIC))
                )
                imgs.append(c_img)
                crop_strs.append(f"{tw}×{th}")
            vis_tokens = sum((im.shape[1] // self.step_px) * (im.shape[0] // self.step_px) for im in imgs)
            crop_str = (
                f"{len(delta_rects)}×Delta ({'+'.join(crop_strs)})"
                if len(delta_rects) > 1
                else crop_strs[0]
            )
            view_label = (
                f"changed region #{len(delta_rects)} of {len(delta_rects)} parallel updates "
                f'(0-1000 bbox_2d of THIS crop; optional "region": 1..{len(delta_rects)})'
                if len(delta_rects) > 1
                else "cropped region that just changed (0-1000 bbox_2d of THIS crop)"
            )
            return FrameDecision(
                use_delta=True,
                rect=delta_rects[-1],
                delta_rects=delta_rects,
                all_clusters=all_clusters,
                changed_tile_ratio=changed_tile_ratio,
                images=imgs,
                vis_tokens=vis_tokens,
                kind_label="Delta",
                crop_str=crop_str,
                view_label=view_label,
            )

        self.reset_keyframe(frame)
        ov_img = np.array(Image.fromarray(frame).resize((self.ov_w, self.ov_h), Image.Resampling.BICUBIC))
        vis_tokens = (self.ov_w // self.step_px) * (self.ov_h // self.step_px)
        return FrameDecision(
            use_delta=False,
            rect=self.full_rect,
            delta_rects=[],
            all_clusters=[],
            changed_tile_ratio=changed_tile_ratio,
            images=[ov_img],
            vis_tokens=vis_tokens,
            kind_label="Overview",
            crop_str=f"{self.ov_w}×{self.ov_h}",
            view_label="full desktop screen (0-1000 coordinates of THIS image)",
        )
