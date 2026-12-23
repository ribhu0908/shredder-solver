"""Measure accuracy over many shredding settings and random seeds.

Example:
    python benchmark.py                 # Level 1 only (about a minute)
    python benchmark.py --read          # Level 1 vs Level 1 + 2 (several minutes)
"""
import argparse
import time

import numpy as np

from shredder.documents import make_samples
from shredder.metrics import match_truth, neighbour_accuracy
from shredder.pipeline import solve_document
from shredder.segment import find_strips
from shredder.shredding import make_scan, simulate_scanner
from shredder.solver import group_by_paper

SETTINGS = [  # (label, strips per doc, noise, blur, jpeg quality)
    ("32 strips, clean scan", 32, 0, 0.0, None),
    ("32 strips, rough scan", 32, 8, 0.8, 85),
    ("48 strips, rough scan", 48, 8, 0.8, 85),
    ("64 strips, rough scan", 64, 8, 0.8, 85),
    ("64 strips, very rough", 64, 12, 1.0, 85),
]


def run(strips: int, noise: float, blur: float, jpeg, seed: int, read: bool, workers: int):
    pages = make_samples(3, seed=seed)
    scan, truth = make_scan(pages, strips, seed=seed + 6)
    scan = simulate_scanner(scan, noise, blur, jpeg, seed=seed)
    found, boxes = find_strips(scan)
    gt = match_truth(boxes, truth)
    groups = group_by_paper(found)
    accs = []
    for group in groups:
        order, blank = solve_document([found[i] for i in group], read=read,
                                      workers=workers, log=lambda *a, **k: None)
        labels = [(gt[group[k]]["doc"], gt[group[k]]["pos"]) if gt[group[k]] else (-1, -1)
                  for k in order]
        accs.append(neighbour_accuracy(labels, [blank[k] for k in order]))
    return len(groups), accs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--read", action="store_true", help="also run Level 2 (OCR) and compare")
    ap.add_argument("--seeds", type=int, default=3, help="random seeds per setting")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    levels = [("Level 1", False)] + ([("Level 1 + 2", True)] if args.read else [])
    print("| Setting | Method | Found all 3 docs | Neighbour accuracy | Pages fully correct | Time |")
    print("|---|---|---|---|---|---|")
    for label, strips, noise, blur, jpeg in SETTINGS:
        for name, read in levels:
            t0, accs, docs_ok = time.time(), [], 0
            for seed in range(1, args.seeds + 1):
                n_docs, a = run(strips, noise, blur, jpeg, seed, read, args.workers)
                docs_ok += n_docs == 3
                accs += a
            perfect = sum(a == 1.0 for a in accs)
            print(f"| {label} | {name} | {docs_ok}/{args.seeds} runs | {np.mean(accs):.1%} "
                  f"| {perfect}/{len(accs)} | {time.time() - t0:.0f}s |", flush=True)


if __name__ == "__main__":
    main()
