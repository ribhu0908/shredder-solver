"""Simulate a strip-cut shredder and an overhead scan of the pile."""
from __future__ import annotations

import numpy as np
from PIL import Image

TABLE_COLOR = (34, 92, 66)  # green cutting mat: contrasts with both paper and ink


def cut_into_strips(page: Image.Image, n_strips: int) -> list[np.ndarray]:
    """Cut a page into n vertical strips of equal width (the remainder is trimmed)."""
    arr = np.asarray(page.convert("RGB"))
    width = arr.shape[1] // n_strips
    if width < 3:
        raise ValueError("Strips would be narrower than 3 pixels; use fewer strips.")
    return [arr[:, i * width:(i + 1) * width].copy() for i in range(n_strips)]


def make_scan(pages: list[Image.Image], n_strips: int, per_row: int | None = None,
              gap: int = 16, seed: int = 0) -> tuple[Image.Image, list[dict]]:
    """Shred every page, shuffle all strips together and lay them on a dark table.

    Returns the scan image and the hidden ground truth: one record per strip with
    its box in the scan, the document it came from and its true position.
    """
    rng = np.random.default_rng(seed)
    pieces = []
    for doc_id, page in enumerate(pages):
        for pos, strip in enumerate(cut_into_strips(page, n_strips)):
            # Small lighting change per strip, as a real scanner would add
            jitter = rng.normal(0, 1.5)
            strip = np.clip(strip.astype(np.float32) + jitter, 0, 255).astype(np.uint8)
            pieces.append({"doc": doc_id, "pos": pos, "pixels": strip})
    order = rng.permutation(len(pieces))

    sh, sw = pieces[0]["pixels"].shape[:2]
    if per_row is None:  # choose a layout that makes the scan roughly square
        per_row = max(1, round(np.sqrt(len(pieces) * (sh + gap) / (sw + gap))))
    rows = int(np.ceil(len(pieces) / per_row))
    cols = min(per_row, len(pieces))
    canvas_w = gap + cols * (sw + gap)
    canvas_h = gap + rows * (sh + gap)
    canvas = np.empty((canvas_h, canvas_w, 3), np.float32)
    canvas[:] = TABLE_COLOR
    canvas += rng.normal(0, 3, canvas.shape)
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    truth = []
    for slot, idx in enumerate(order):
        r, c = divmod(slot, per_row)
        x, y = gap + c * (sw + gap), gap + r * (sh + gap)
        canvas[y:y + sh, x:x + sw] = pieces[idx]["pixels"]
        truth.append({"box": [int(x), int(y), int(sw), int(sh)],
                      "doc": int(pieces[idx]["doc"]), "pos": int(pieces[idx]["pos"])})
    return Image.fromarray(canvas), truth


def simulate_scanner(scan: Image.Image, noise: float = 0.0, blur: float = 0.0,
                     jpeg_quality: int | None = None, seed: int = 0) -> Image.Image:
    """Make a clean scan look like a real phone photo: blur, sensor noise, JPEG."""
    import cv2

    arr = np.asarray(scan.convert("RGB")).astype(np.float32)
    if blur > 0:
        arr = cv2.GaussianBlur(arr, (0, 0), blur)
    if noise > 0:
        arr += np.random.default_rng(seed).normal(0, noise, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    if jpeg_quality:
        ok, buf = cv2.imencode(".jpg", arr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    return Image.fromarray(np.ascontiguousarray(arr))
