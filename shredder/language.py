"""Level 2: use reading (OCR) to repair what edge matching got wrong.

Edge matching only looks at a 1-pixel seam. With narrow strips and a noisy scan,
many wrong seams look as good as the right ones. Text gives a second opinion:
a correctly assembled page OCRs into real words with high confidence, while a
wrong one produces broken words. Tesseract's confidence already contains a
language model, so we use it as the "language prior".
"""
from __future__ import annotations

import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .solver import assemble, near_tie_moves


def _require_tesseract() -> None:
    if shutil.which("tesseract") is None:
        raise RuntimeError(
            "Level 2 needs the Tesseract OCR program. Install it "
            "(Ubuntu: sudo apt install tesseract-ocr, macOS: brew install tesseract, "
            "Windows: https://github.com/UB-Mannheim/tesseract/wiki) or run without --read."
        )


def read_score(page: np.ndarray) -> float:
    """Average OCR confidence (0-100) per letter. Higher = reads more like real text."""
    import cv2
    import pytesseract

    gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    data = pytesseract.image_to_data(gray, config="--psm 6",
                                     output_type=pytesseract.Output.DICT)
    weighted, letters = 0.0, 0
    for word, conf in zip(data["text"], data["conf"]):
        word, conf = word.strip(), float(conf)
        if conf < 0 or not word:
            continue
        n = sum(ch.isalpha() for ch in word)
        weighted += conf * n
        letters += n
    return weighted / letters if letters else 0.0


def improve_by_reading(strips: list[np.ndarray], order: list[int], cost: np.ndarray,
                       blank: list[bool] | None = None, moves_per_round: int = 48,
                       max_rounds: int = 10, min_gain: float = 0.3, workers: int = 2,
                       log=print) -> tuple[list[int], float, float]:
    """Hill-climb on block moves, judged by how well the page reads.

    Each round: take the `moves_per_round` block moves that the edge cost can
    barely tell apart from the current order (near ties, cheap to find), OCR
    each resulting page (expensive), and accept the one that reads best if it
    beats the current page by at least `min_gain` points.
    Returns (new_order, score_before, score_after).
    """
    _require_tesseract()
    skip = (lambda block: all(blank[k] for k in block)) if blank else None
    start = current = read_score(assemble(strips, order))
    log(f"    reading score before: {start:.1f}")
    if len(order) < 3:
        return order, start, start

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rnd in range(1, max_rounds + 1):
            candidates = [o for _, o in near_tie_moves(cost, order, moves_per_round, skip)]
            if not candidates:
                break
            scores = list(pool.map(read_score, [assemble(strips, o) for o in candidates]))
            best = int(np.argmax(scores))
            if scores[best] < current + min_gain:
                break
            current, order = scores[best], candidates[best]
            log(f"    round {rnd}: moved a block, reading score -> {current:.1f}")
    return order, start, current
