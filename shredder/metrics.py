"""Score a reconstruction against the hidden ground truth (only for testing)."""
from __future__ import annotations

import numpy as np


def match_truth(boxes: list[tuple[int, int, int, int]], truth: list[dict],
                max_dist: float = 6.0) -> list[dict | None]:
    """Pair every detected box with the ground-truth strip at the same place."""
    centres = np.array([[t["box"][0] + t["box"][2] / 2, t["box"][1] + t["box"][3] / 2]
                        for t in truth])
    out = []
    for x, y, w, h in boxes:
        d = np.hypot(centres[:, 0] - (x + w / 2), centres[:, 1] - (y + h / 2))
        k = int(d.argmin())
        out.append(truth[k] if d[k] <= max_dist else None)
    return out


def neighbour_accuracy(true_labels: list[tuple[int, int]], featureless: list[bool]) -> float:
    """Share of correct neighbours in a solved order, ignoring blank strips.

    true_labels: (document, position) of each strip, in solved order.
    Blank strips are pixel-identical, so swapping them changes nothing visible;
    counting them would punish the solver for a choice no method can make.
    """
    kept = [t for t, f in zip(true_labels, featureless) if not f]
    if len(kept) < 2:
        return 1.0
    rank = {t: r for r, t in enumerate(sorted(kept))}  # sorted by (doc, position)
    good = sum(1 for a, b in zip(kept, kept[1:]) if a[0] == b[0] and rank[b] == rank[a] + 1)
    return good / (len(kept) - 1)
