"""Make a short video of the strips flying from the scan back into their pages."""
from __future__ import annotations

import cv2
import numpy as np

from .shredding import TABLE_COLOR


def _ease(t: float) -> float:
    return t * t * (3 - 2 * t)  # smoothstep


def render_frames(scan: np.ndarray, docs: list[list[tuple[int, int, int, int]]],
                  size: tuple[int, int] = (1080, 1350), fps: int = 30,
                  hold_start: float = 0.8, fly: float = 2.6, hold_end: float = 1.6):
    """Yield RGB frames.

    scan: the scan image. docs: for each reconstructed document, the scan boxes of
    its strips in solved left-to-right order. size: (width, height) of the video.
    """
    W, H = size
    bg = np.empty((H, W, 3), np.uint8)
    bg[:] = TABLE_COLOR

    # Start layout: the whole scan, scaled to fit
    sh, sw = scan.shape[:2]
    s0 = min(W / sw, H / sh) * 0.96
    ox0, oy0 = (W - sw * s0) / 2, (H - sh * s0) / 2

    # End layout: pages in a grid
    _, _, strip_w, strip_h = docs[0][0]
    page_w = max(len(d) for d in docs) * strip_w
    cols = 1 if len(docs) == 1 else 2
    rows = int(np.ceil(len(docs) / cols))
    pad = 24
    s1 = min((W - pad * (cols + 1)) / (cols * page_w), (H - pad * (rows + 1)) / (rows * strip_h))
    grid_w, grid_h = cols * page_w * s1 + pad * (cols - 1), rows * strip_h * s1 + pad * (rows - 1)
    gx, gy = (W - grid_w) / 2, (H - grid_h) / 2

    moves = []  # (strip pixels, start x, start y, end x, end y, delay)
    rng = np.random.default_rng(0)
    for d, boxes in enumerate(docs):
        r, c = divmod(d, cols)
        px = gx + c * (page_w * s1 + pad)
        py = gy + r * (strip_h * s1 + pad)
        for k, (x, y, w, h) in enumerate(boxes):
            moves.append((scan[y:y + h, x:x + w], ox0 + x * s0, oy0 + y * s0,
                          px + k * w * s1, py, rng.uniform(0, 0.35)))

    n_start, n_fly, n_end = int(hold_start * fps), int(fly * fps), int(hold_end * fps)
    for f in range(n_start + n_fly + n_end):
        t = min(max((f - n_start) / max(n_fly, 1), 0.0), 1.0)
        frame = bg.copy()
        for pix, x0, y0, x1, y1, delay in moves:
            u = _ease(min(max((t - delay) / (1 - 0.35), 0.0), 1.0))
            scale = s0 + (s1 - s0) * u
            x, y = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
            w = max(1, int(round(pix.shape[1] * scale)))
            h = max(1, int(round(pix.shape[0] * scale)))
            xi, yi = int(round(x)), int(round(y))
            if xi >= W or yi >= H or xi + w <= 0 or yi + h <= 0:
                continue
            small = cv2.resize(pix, (w, h), interpolation=cv2.INTER_AREA)
            # clip to the frame
            sx, sy = max(0, -xi), max(0, -yi)
            ex, ey = min(w, W - xi), min(h, H - yi)
            frame[yi + sy:yi + ey, xi + sx:xi + ex] = small[sy:ey, sx:ex]
        yield frame


def save_video(frames, path: str, fps: int = 30) -> None:
    import imageio.v2 as imageio

    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p",
                            macro_block_size=1, ffmpeg_params=["-preset", "veryfast"]) as w:
        for fr in frames:
            w.append_data(fr)


def save_gif(frames, path: str, width: int = 540, every: int = 2, fps: int = 30) -> None:
    from PIL import Image

    imgs = []
    for k, fr in enumerate(frames):
        if k % every:
            continue
        h = int(fr.shape[0] * width / fr.shape[1])
        imgs.append(Image.fromarray(cv2.resize(fr, (width, h), interpolation=cv2.INTER_AREA)))
    imgs[0].save(path, save_all=True, append_images=imgs[1:], loop=0,
                 duration=int(1000 * every / fps))
