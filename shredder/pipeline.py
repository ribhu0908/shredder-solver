"""The full solve for one document's strips: Level 1, optional Level 2, margins."""
from __future__ import annotations

import numpy as np

from .solver import beam_search, block_moves, edge_costs, fix_margins, is_featureless


def solve_document(strips: list[np.ndarray], read: bool = False, workers: int = 2,
                   log=print) -> tuple[list[int], list[bool]]:
    """Return the left-to-right order of `strips` and which strips are blank."""
    blank = [is_featureless(s) for s in strips]
    if len(strips) == 1:
        return [0], blank
    cost = edge_costs(strips)
    # Level 1: beam search builds an order, block moves repair early mistakes
    order = block_moves(cost, beam_search(cost)[0][1])
    order = fix_margins(order, blank)
    log("    Level 1 (edges): ordered by matching pixels across every cut")
    if read and len(strips) > 2:
        from .language import improve_by_reading
        log("    Level 2 (reading): OCR the near-ties, keep what reads better")
        order, _, _ = improve_by_reading(strips, order, cost, blank, workers=workers, log=log)
        order = fix_margins(order, blank)
    return order, blank
