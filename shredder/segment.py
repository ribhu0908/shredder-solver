"""Find the individual strips in an overhead scan of the pile."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

Box = tuple[int, int, int, int]  # x, y, w, h


def estimate_table_color(scan: np.ndarray) -> np.ndarray:
    """The table is whatever colour dominates the scan's outer border."""
    border = np.concatenate([scan[:4].reshape(-1, 3), scan[-4:].reshape(-1, 3),
                             scan[:, :4].reshape(-1, 3), scan[:, -4:].reshape(-1, 3)])
    return np.median(border, axis=0)


def _edge_offset(profiles: np.ndarray, min_contrast: float = 60.0) -> float | None:
    """profiles: one row per scan line, running from outside (table) to inside (paper).

    Returns the median index of the first pixel that is at least half way from the
    table to the paper. This puts the edge in the right place even when blur
    smears it over 2-3 pixels.
    """
    interior = profiles[:, -3:].mean(axis=1)
    usable = interior > min_contrast  # skip lines where the inside is dark ink
    if not usable.any():
        return None
    p = profiles[usable]
    first = np.argmax(p >= interior[usable, None] / 2, axis=1)
    return float(np.median(first))


def _refine(dist: np.ndarray, box: Box, pad: int = 4, depth: int = 6) -> Box:
    """Tighten a rough bounding box to the true paper edges."""
    x, y, w, h = box
    H, W = dist.shape
    if x - pad < 0 or y - pad < 0 or x + w + pad > W or y + h + pad > H:
        return box  # too close to the scan border to probe outside it
    if w <= depth or h <= depth:
        return box
    r0, r1 = y + h // 10, y + h - h // 10          # middle rows, away from corners
    c0, c1 = (x + w // 5, x + w - w // 5) if w >= 5 else (x, x + w)

    left = _edge_offset(dist[r0:r1, x - pad:x + depth])
    right = _edge_offset(dist[r0:r1, x + w - depth:x + w + pad][:, ::-1])
    top = _edge_offset(dist[y - pad:y + depth, c0:c1].T)
    bottom = _edge_offset(dist[y + h - depth:y + h + pad, c0:c1][::-1].T)
    if None in (left, right, top, bottom):
        return box
    x0 = int(round(x - pad + left))
    x1 = int(round(x + w + pad - 1 - right)) + 1
    y0 = int(round(y - pad + top))
    y1 = int(round(y + h + pad - 1 - bottom)) + 1
    return (x0, y0, x1 - x0, y1 - y0)


def find_strips(scan_img: Image.Image, min_area: int = 500,
                threshold: float = 25.0) -> tuple[list[np.ndarray], list[Box]]:
    """Return strip pixel arrays and their (x, y, w, h) boxes, in reading order.

    Assumes strips lie upright and do not touch each other, on a background that
    differs in colour from the paper (a dark table works best).
    """
    scan = np.asarray(scan_img.convert("RGB"))
    table = estimate_table_color(scan)
    smooth = cv2.medianBlur(scan, 5)  # removes scanner speckle on the table
    dist = np.linalg.norm(smooth.astype(np.float32) - table, axis=2)
    mask = (dist > threshold).astype(np.uint8) * 255
    # Dark ink can be as dark as the table; close small vertical gaps so a line of
    # text never splits a narrow strip in two (9 px < the gap between strips)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    boxes = [b for b in boxes if b[2] * b[3] >= min_area]
    if not boxes:
        raise ValueError("No strips found. Is the background darker than the paper?")
    boxes = [_refine(dist, b) for b in boxes]

    # Reading order: group into rows by y, then left to right
    boxes.sort(key=lambda b: (b[1], b[0]))
    median_h = float(np.median([b[3] for b in boxes]))
    rows, current = [], [boxes[0]]
    for b in boxes[1:]:
        if abs(b[1] - current[0][1]) < median_h / 2:
            current.append(b)
        else:
            rows.append(current)
            current = [b]
    rows.append(current)
    ordered = [b for row in rows for b in sorted(row, key=lambda b: b[0])]

    # A shredder cuts equal strips: trim every box (centred) to the smallest size
    tw, th = min(b[2] for b in ordered), min(b[3] for b in ordered)
    if tw < 3:
        raise ValueError("Strips are narrower than 3 pixels.")
    trimmed = [(x + (w - tw) // 2, y + (h - th) // 2, tw, th) for x, y, w, h in ordered]
    strips = [scan[y:y + h, x:x + w].copy() for x, y, w, h in trimmed]
    return strips, trimmed
