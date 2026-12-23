"""Group strips into documents and put each document's strips back in order.

Level 1 is pure vision: paper colour separates documents, and edge pixels decide
which strip sits next to which. Beam search keeps the best few complete orders,
so Level 2 (language) can pick between them.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- grouping

def paper_color(strip: np.ndarray) -> np.ndarray:
    """Paper tint = median colour of the bright pixels (ignores ink and logos)."""
    flat = strip.reshape(-1, 3).astype(np.float32)
    bright = flat[flat.mean(axis=1) > 150]
    return np.median(bright if len(bright) else flat, axis=0)


def group_by_paper(strips: list[np.ndarray], threshold: float = 8.0) -> list[list[int]]:
    """Cluster strips whose paper tints are within `threshold` (RGB distance).

    Uses single-linkage (union-find), so the number of documents is found
    automatically. Documents printed on identical paper end up in one group.
    """
    colors = np.array([paper_color(s) for s in strips])
    parent = list(range(len(strips)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    dist = np.linalg.norm(colors[:, None, :] - colors[None, :, :], axis=2)
    for i in range(len(strips)):
        for j in range(i + 1, len(strips)):
            if dist[i, j] < threshold:
                parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(len(strips)):
        groups.setdefault(find(i), []).append(i)
    # Largest groups first, so output order is stable
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


# ---------------------------------------------------------- edge matching

def edge_costs(strips: list[np.ndarray]) -> np.ndarray:
    """cost[i, j] = how badly strip j fits immediately to the RIGHT of strip i.

    1. Prediction: extend each edge by one pixel using its local gradient
       (2*last - second_last) and compare the prediction with the neighbour's
       actual edge, in both directions. Low cost = the ink continues smoothly.
    2. Normalisation: a blank-vs-blank match is cheap for every pair, so a raw
       cost says little. Dividing by the second-best cost in the same row and
       column rewards matches that are clearly better than the alternatives.
    """
    h = min(s.shape[0] for s in strips)
    # Subtract each strip's paper colour so small lighting changes do not matter
    s = [x[:h].astype(np.float32) - paper_color(x) for x in strips]
    right = np.stack([x[:, -1] for x in s])
    left = np.stack([x[:, 0] for x in s])
    pred_right = np.stack([2 * x[:, -1] - x[:, -2] for x in s])  # what comes after i
    pred_left = np.stack([2 * x[:, 0] - x[:, 1] for x in s])     # what came before j

    n = len(s)
    cost = np.empty((n, n), np.float64)
    for i in range(n):
        forward = np.abs(pred_right[i][None] - left).mean(axis=(1, 2))
        backward = np.abs(pred_left - right[i][None]).mean(axis=(1, 2))
        cost[i] = forward + backward
    np.fill_diagonal(cost, np.inf)
    if n < 3:
        return cost
    second_row = np.sort(cost, axis=1)[:, 1][:, None]
    second_col = np.sort(cost, axis=0)[1][None, :]
    return cost / np.sqrt(second_row * second_col + 1e-9)


def beam_search(cost: np.ndarray, beam_width: int = 300, top_k: int = 10) -> list[tuple[float, list[int]]]:
    """Find low-cost orderings that use every strip exactly once.

    Returns up to top_k (total_cost, order) pairs, best first.
    """
    n = cost.shape[0]
    if n == 1:
        return [(0.0, [0])]
    beam = [(0.0, [i], 1 << i) for i in range(n)]
    for _ in range(n - 1):
        expanded = []
        for total, order, used in beam:
            last = order[-1]
            for j in range(n):
                if not used >> j & 1:
                    expanded.append((total + cost[last, j], order + [j], used | 1 << j))
        expanded.sort(key=lambda t: t[0])
        beam = expanded[:beam_width]
    seen, results = set(), []
    for total, order, _ in beam:
        key = tuple(order)
        if key not in seen:
            seen.add(key)
            results.append((float(total), order))
        if len(results) == top_k:
            break
    return results


def path_cost(cost: np.ndarray, order: list[int]) -> float:
    return float(sum(cost[a, b] for a, b in zip(order, order[1:])))


def _move_deltas(cost: np.ndarray, order: list[int], i: int, j: int) -> np.ndarray | None:
    """Change in total cost if block order[i..j] is moved to just before rest[p],
    for every p (rest = the order without the block). None if nothing to move."""
    n = len(order)
    seg, rest = order[i:j + 1], order[:i] + order[j + 1:]
    if not rest:
        return None
    removed = (cost[order[i - 1], order[i]] if i > 0 else 0.0) + \
              (cost[order[j], order[j + 1]] if j < n - 1 else 0.0)
    bridged = cost[order[i - 1], order[j + 1]] if 0 < i and j < n - 1 else 0.0
    r = np.array(rest)
    m = len(rest)
    insert = np.empty(m + 1)  # extra cost of putting the block before rest[p]
    insert[0] = cost[seg[-1], r[0]]
    insert[m] = cost[r[-1], seg[0]]
    if m > 1:
        insert[1:m] = cost[r[:-1], seg[0]] + cost[seg[-1], r[1:]] - cost[r[:-1], r[1:]]
    insert[i] = np.inf  # putting it back where it was is not a move
    return insert - (removed - bridged)


def _apply_move(order: list[int], i: int, j: int, p: int) -> list[int]:
    seg, rest = order[i:j + 1], order[:i] + order[j + 1:]
    return rest[:p] + seg + rest[p:]


def block_moves(cost: np.ndarray, order: list[int], max_passes: int = 100) -> list[int]:
    """Local search: repeatedly take the block of consecutive strips whose move
    lowers the total edge cost the most, and move it. Stops when no move helps.

    Beam search builds the order left to right and can commit early to a wrong
    join; whole blocks then end up in the wrong place. Moving blocks fixes that.
    """
    order = list(order)
    n = len(order)
    for _ in range(max_passes):
        best_delta, best_move = -1e-9, None
        for i in range(n):
            for j in range(i, n):
                delta = _move_deltas(cost, order, i, j)
                if delta is None:
                    continue
                p = int(np.argmin(delta))
                if delta[p] < best_delta:
                    best_delta, best_move = delta[p], (i, j, p)
        if best_move is None:
            break
        order = _apply_move(order, *best_move)
    return order


def near_tie_moves(cost: np.ndarray, order: list[int], keep: int = 48,
                   skip_block=None) -> list[tuple[float, list[int]]]:
    """The `keep` block moves that raise the total edge cost the least.

    After block_moves has converged no move lowers the cost, so these are the
    moves the pixels can barely tell apart from the current order: exactly the
    decisions worth handing to a second judge. skip_block(block) -> True skips
    a block (for example one made only of blank strips).
    """
    import heapq

    n = len(order)
    heap: list[tuple[float, int, int, int]] = []  # max-heap on -delta
    for i in range(n):
        for j in range(i, n):
            if skip_block is not None and skip_block(order[i:j + 1]):
                continue
            delta = _move_deltas(cost, order, i, j)
            if delta is None:
                continue
            for p in np.argsort(delta)[:3]:
                item = (-float(delta[p]), i, j, int(p))
                if len(heap) < keep:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
    return [(-neg, _apply_move(order, i, j, p)) for neg, i, j, p in sorted(heap, reverse=True)]


def assemble(strips: list[np.ndarray], order: list[int]) -> np.ndarray:
    h = min(s.shape[0] for s in strips)
    return np.concatenate([strips[i][:h] for i in order], axis=1)


# ------------------------------------------------------------- page layout

def is_featureless(strip: np.ndarray, contrast: int = 90) -> bool:
    """True if every pixel row of the strip is flat (blank margin, or only
    full-width lines). Such strips look identical, so their order cannot be
    known from pixels; they carry no ordering information."""
    import cv2

    gray = cv2.medianBlur(cv2.cvtColor(np.ascontiguousarray(strip), cv2.COLOR_RGB2GRAY), 3)
    gray = gray.astype(np.int16)
    return int((gray.max(axis=1) - gray.min(axis=1)).max()) < contrast


def fix_margins(order: list[int], featureless: list[bool]) -> list[int]:
    """Use one layout rule: a page has blank margins on its LEFT and RIGHT edges.

    1. Edge matching sees a blank-to-blank join as perfect, so the right margin
       can end up glued to the left margin in the middle of the order (the page
       is "rotated"). If the longest run of blank strips sits inside the order,
       treat the order as a loop and cut it open inside that run.
    2. Blank strips are interchangeable, so split them evenly between the two
       ends instead of leaving them all on one side.
    """
    n = len(order)
    flags = [featureless[i] for i in order]
    if n < 3 or all(flags) or not any(flags):
        return order

    # Longest run of blank strips, going round the loop
    best_len, best_start, k = 0, 0, 0
    while k < 2 * n:
        if flags[k % n]:
            j = k
            while j < k + n and flags[j % n]:
                j += 1
            if j - k > best_len:
                best_len, best_start = j - k, k % n
            k = j
        else:
            k += 1
    lead = next(i for i, f in enumerate(flags) if not f)
    trail = next(i for i, f in enumerate(reversed(flags)) if not f)
    if best_len > lead + trail:  # the margin is stuck in the middle: open the loop there
        order = order[best_start:] + order[:best_start]
        flags = flags[best_start:] + flags[:best_start]
        lead = next(i for i, f in enumerate(flags) if not f)
        trail = next(i for i, f in enumerate(reversed(flags)) if not f)

    middle = order[lead:n - trail]
    blanks = order[:lead] + order[n - trail:]
    half = len(blanks) // 2
    return blanks[:half] + middle + blanks[half:]
