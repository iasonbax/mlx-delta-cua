"""Turning screen images into Qwen3.5 vision tokens.

Screen coordinates are points of the main display, origin top left. The model
image has the same resolution (2560 x 1440), so one model pixel is one screen
point and click coordinates need no conversion. The screen is a grid of 16 x 9
tiles of 160 points; each tile becomes 5 x 5 tokens of 32 x 32 points.
"""

from collections import deque
import math

import mlx.core as mx
import numpy as np

SCREEN_W, SCREEN_H = 2560, 1440
TILE = 160
TOKEN = 32  # points per token edge: 16 px patches, merged 2 x 2
GRID_COLS, GRID_ROWS = SCREEN_W // TILE, SCREEN_H // TILE


def patchify(rgb: np.ndarray, proc) -> tuple[np.ndarray, list[int]]:
    """Qwen3VLImageProcessor._process_one without its resize step.

    The vision tower returns one token per 2 x 2 patches, in row-major order:
    token (r, c) of an image w pixels wide is at index r * (w // 32) + c.
    """
    ps, tps, ms = proc.patch_size, proc.temporal_patch_size, proc.merge_size
    img = rgb.astype(np.float32).transpose(2, 0, 1)
    if proc.do_rescale:
        img = img * proc.rescale_factor
    if proc.do_normalize:
        mean = np.array(proc.image_mean, dtype=np.float32)[:, None, None]
        std = np.array(proc.image_std, dtype=np.float32)[:, None, None]
        img = (img - mean) / std
    channels, height, width = img.shape
    gh, gw = height // ps, width // ps
    patches = np.repeat(img[None, None], tps, axis=1)
    patches = patches.reshape(1, 1, tps, channels, gh // ms, ms, ps, gw // ms, ms, ps)
    patches = patches.transpose(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    return patches.reshape(gh * gw, channels * tps * ps * ps), [1, gh, gw]


def token_edge(proc) -> int:
    """Pixels per merged vision token edge (e.g. 32 for Qwen3.5/Qwen4, 28 for Qwen2.5-VL)."""
    return int(proc.patch_size) * int(proc.merge_size)


def encode(vision, proc, images: list[np.ndarray]) -> list[mx.array]:
    """Encodes several images in one call; each attends only to itself."""
    parts = [patchify(image, proc) for image in images]
    pixels = mx.array(np.concatenate([p for p, _ in parts]))
    pixels = pixels.astype(vision.patch_embed.proj.weight.dtype)
    out = vision(pixels, mx.array([grid for _, grid in parts]))
    tokens = out[0] if isinstance(out, tuple) else out
    mx.eval(tokens)
    counts = [grid[1] * grid[2] // proc.merge_size**2 for _, grid in parts]
    ends = np.cumsum(counts).tolist()
    return [tokens[start:end] for start, end in zip([0, *ends[:-1]], ends)]


def tile_pixels(screen: np.ndarray, row: int, col: int) -> np.ndarray:
    return screen[row * TILE : (row + 1) * TILE, col * TILE : (col + 1) * TILE]


def changed_tiles(before: np.ndarray, after: np.ndarray) -> list[tuple[int, int]]:
    """Tiles whose pixels differ. Live, ScreenCaptureKit's dirty rects give this."""
    return [
        (row, col)
        for row in range(GRID_ROWS)
        for col in range(GRID_COLS)
        if not np.array_equal(tile_pixels(before, row, col), tile_pixels(after, row, col))
    ]


def align_region(
    rect: tuple[int, int, int, int],
    *,
    pad: int = 48,
    min_side: int = 256,
    bounds: tuple[int, int] = (SCREEN_W, SCREEN_H),
    step: int = TOKEN,
) -> tuple[int, int, int, int]:
    """Expands a dirty rect with context padding and aligns it to the model's token grid.

    Qwen3.5/Qwen4 image processors enforce shortest_edge >= 256 px and
    patch_size * merge_size == 32 px. Keeping delta crops >= min_side and
    step-aligned avoids both out-of-distribution tiny images and lossy resizing.
    """
    max_w, max_h = bounds
    x, y, w, h = rect
    x0, y0, x1, y1 = x - pad, y - pad, x + w + pad, y + h + pad

    if x1 - x0 < min_side:
        extra = min_side - (x1 - x0)
        x0 -= extra // 2
        x1 += extra - extra // 2
    if y1 - y0 < min_side:
        extra = min_side - (y1 - y0)
        y0 -= extra // 2
        y1 += extra - extra // 2

    # Snap outward to token-edge multiples, then clamp inside the screen.
    x0 = (x0 // step) * step
    y0 = (y0 // step) * step
    x1 = ((x1 + step - 1) // step) * step
    y1 = ((y1 + step - 1) // step) * step

    rw = min(max_w, max(min_side, x1 - x0))
    rh = min(max_h, max(min_side, y1 - y0))
    rw = ((rw + step - 1) // step) * step
    rh = ((rh + step - 1) // step) * step
    rw = min(rw, (max_w // step) * step)
    rh = min(rh, (max_h // step) * step)

    x0 = max(0, min(x0, max_w - rw))
    y0 = max(0, min(y0, max_h - rh))
    x0 = (x0 // step) * step
    y0 = (y0 // step) * step
    return x0, y0, rw, rh


def dirty_region(
    before: np.ndarray,
    after: np.ndarray,
    *,
    pad: int = 48,
    min_side: int = 256,
) -> tuple[int, int, int, int] | None:
    """Pixel-diff bounding box expanded to a Qwen-ready 32-aligned region.

    Mirrors what ScreenCaptureKit's dirty rects + Clustering deliver live.
    """
    diff = np.any(before != after, axis=2)
    ys, xs = np.nonzero(diff)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    h, w = before.shape[:2]
    return align_region((x0, y0, x1 - x0, y1 - y0), pad=pad, min_side=min_side, bounds=(w, h))


def pixel_dirty_region(
    before: np.ndarray,
    after: np.ndarray,
    *,
    threshold: int = 18,
    stride: int = 4,
    ignore_top_px: int = 38,
    pad: int = 48,
    min_side: int = 256,
    step: int = TOKEN,
) -> tuple[int, int, int, int] | None:
    """Fast (~1.5 ms) strided RGB pixel-diff bounding box for live macOS capture.

    Unlike ScreenCaptureKit compositor dirtyRects—which frequently mark entire
    Metal window layers plus the menu bar clock dirty on a 10-character edit—
    this measures which screen pixels actually changed.
    """
    if before.shape != after.shape:
        return None
    h, w = before.shape[:2]
    a = before[::stride, ::stride].astype(np.int16)
    b = after[::stride, ::stride].astype(np.int16)
    mask = np.max(np.abs(a - b), axis=2) > threshold
    if ignore_top_px > 0:
        mask[: (ignore_top_px + stride - 1) // stride, :] = False
    ys, xs = np.nonzero(mask)
    # Ignore tiny 1-4px cursor blinks that would produce meaningless empty crops.
    if xs.size < 6:
        return None
    x0 = int(xs.min()) * stride
    x1 = min(w, (int(xs.max()) + 1) * stride)
    y0 = int(ys.min()) * stride
    y1 = min(h, (int(ys.max()) + 1) * stride)
    return align_region((x0, y0, x1 - x0, y1 - y0), pad=pad, min_side=min_side, bounds=(w, h), step=step)


def tile_delta_clusters(
    before: np.ndarray,
    after: np.ndarray,
    *,
    focus_point: tuple[int, int] | None = None,
    threshold: int = 22,
    tile_fill: float = 0.04,
    ignore_top_px: int = 38,
    pad: int = 48,
    min_side: int = 256,
    step: int = TOKEN,
    max_changed_tile_ratio: float = 0.34,
    max_clusters: int = 3,
    max_total_tokens: int = 360,
) -> tuple[list[tuple[int, int, int, int]], float]:
    """Extracts up to `max_clusters` parallel 32x32-aligned delta regions in one frame diff.

    Unlike single-cluster selection—which can drop a distant validation error (e.g. a red
    "Please enter ZIP code" banner on the left when the user clicked "Compare" on the right)—
    this isolates ALL distinct significant UI change clusters (up to `max_clusters` within
    `max_total_tokens`), so they can be batch-encoded in one parallel GPU call and streamed
    together into the open session.

    Returns `(list_of_aligned_rects_ordered_secondary_to_primary, changed_tile_ratio)`.
    """
    if before.shape != after.shape:
        return [], 1.0
    h, w = before.shape[:2]
    sub = 2
    tile_sub = step // sub
    rows, cols = h // step, w // step
    if rows == 0 or cols == 0:
        return [], 1.0

    a = before[: rows * step : sub, : cols * step : sub].astype(np.int16)
    b = after[: rows * step : sub, : cols * step : sub].astype(np.int16)
    diff = np.max(np.abs(a - b), axis=2) > threshold
    if ignore_top_px > 0:
        diff[: (ignore_top_px + sub - 1) // sub, :] = False

    tile_means = diff.reshape(rows, tile_sub, cols, tile_sub).mean(axis=(1, 3))
    grid = tile_means >= tile_fill
    total_changed = int(grid.sum())
    changed_ratio = total_changed / float(rows * cols)
    if total_changed == 0 or changed_ratio > max_changed_tile_ratio:
        return [], changed_ratio

    visited = np.zeros((rows, cols), dtype=bool)
    clusters: list[tuple[int, tuple[int, int, int, int]]] = []
    for r in range(rows):
        for c in range(cols):
            if not grid[r, c] or visited[r, c]:
                continue
            q = deque([(r, c)])
            visited[r, c] = True
            min_r = max_r = r
            min_c = max_c = c
            count = 0
            while q:
                cr, cc = q.popleft()
                count += 1
                if cr < min_r:
                    min_r = cr
                if cr > max_r:
                    max_r = cr
                if cc < min_c:
                    min_c = cc
                if cc > max_c:
                    max_c = cc
                for nr in range(max(0, cr - 2), min(rows, cr + 3)):
                    for nc in range(max(0, cc - 2), min(cols, cc + 3)):
                        if grid[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            q.append((nr, nc))
            rect = (
                min_c * step,
                min_r * step,
                (max_c - min_c + 1) * step,
                (max_r - min_r + 1) * step,
            )
            clusters.append((count, rect))

    if not clusters:
        return [], changed_ratio

    significant = [cl for cl in clusters if cl[0] >= 2]
    candidates = significant if significant else clusters

    # Rank by semantic change mass (slight bonus for changes away from a mere hover click,
    # while keeping genuine focus changes high).
    def rank_score(item: tuple[int, tuple[int, int, int, int]]) -> float:
        cnt, (rx, ry, rw, rh) = item
        s = float(cnt)
        if focus_point is not None:
            fx, fy = focus_point
            # Mild proximity tie-breaker without letting a tiny button-hover overshadow a new error/popup.
            dist = math.hypot((rx + rw * 0.5) - fx, (ry + rh * 0.5) - fy)
            s *= 1.0 + 0.25 / (1.0 + dist / 400.0)
        return s

    candidates.sort(key=rank_score, reverse=True)

    selected: list[tuple[int, int, int, int]] = []
    used_tokens = 0
    for _, raw_rect in candidates:
        aligned = align_region(raw_rect, pad=pad, min_side=min_side, bounds=(w, h), step=step)
        # Skip near-duplicate overlapping aligned boxes
        ax, ay, aw, ah = aligned
        if any(
            abs(ax - sx) < step * 2 and abs(ay - sy) < step * 2 and abs(aw - sw) < step * 2 and abs(ah - sh) < step * 2
            for sx, sy, sw, sh in selected
        ):
            continue
        toks = (aw // step) * (ah // step)
        if selected and used_tokens + min(toks, 180) > max_total_tokens:
            continue
        selected.append(aligned)
        used_tokens += min(toks, 180)
        if len(selected) >= max_clusters:
            break

    # Put the highest-ranked (primary) cluster LAST so default clicks without `#k` target it.
    selected.reverse()
    return selected, changed_ratio


def tile_delta_region(
    before: np.ndarray,
    after: np.ndarray,
    *,
    focus_point: tuple[int, int] | None = None,
    threshold: int = 22,
    tile_fill: float = 0.04,
    ignore_top_px: int = 38,
    pad: int = 48,
    min_side: int = 256,
    step: int = TOKEN,
    max_changed_tile_ratio: float = 0.32,
) -> tuple[tuple[int, int, int, int] | None, float]:
    """Convenience wrapper returning the single primary cluster from `tile_delta_clusters`."""
    clusters, ratio = tile_delta_clusters(
        before,
        after,
        focus_point=focus_point,
        threshold=threshold,
        tile_fill=tile_fill,
        ignore_top_px=ignore_top_px,
        pad=pad,
        min_side=min_side,
        step=step,
        max_changed_tile_ratio=max_changed_tile_ratio,
        max_clusters=1,
    )
    return (clusters[-1] if clusters else None), ratio


def fit_delta_size(
    rw: int,
    rh: int,
    *,
    max_tokens: int = 256,
    min_side: int = 256,
    step: int = TOKEN,
) -> tuple[int, int]:
    """Keeps small dirty crops at native 1:1 and scales medium window deltas to `<= max_tokens`.

    When an in-app action updates a tall list/pane (e.g. creating a note in Apple Notes),
    the raw 1:1 bounding box can exceed 1,000 tokens even though only one window changed.
    Scaling just that crop down to `<= max_tokens` (preserving aspect ratio, `>= min_side`,
    and `step`-aligned) lets us stream it as a DELTA inside the open KV cache instead of
    wiping the session and falling back to a full-screen OVERVIEW.
    """
    cur_tokens = (rw // step) * (rh // step)
    if cur_tokens <= max_tokens:
        return rw, rh
    scale = math.sqrt(max_tokens / max(1, cur_tokens))
    # Round to nearest token multiple (not floor) to preserve exact aspect ratio for click mapping.
    tw = max(min_side, round((rw * scale) / step) * step)
    th = max(min_side, round((rh * scale) / step) * step)
    while (tw // step) * (th // step) > max_tokens and max(tw, th) > min_side:
        if tw >= th and tw > min_side:
            tw -= step
        elif th > min_side:
            th -= step
        else:
            break
    return tw, th
