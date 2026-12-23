"""Step 2: rebuild the documents from one photo of the shredded pile.

Example:
    python solve.py samples/scan.png                         # Level 1: vision only
    python solve.py samples/scan.png --read                  # + Level 2: reading (OCR)
    python solve.py samples/scan.png --truth samples/truth.json --animate
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from shredder.metrics import match_truth, neighbour_accuracy
from shredder.segment import find_strips
from shredder.pipeline import solve_document
from shredder.solver import assemble, group_by_paper


def contact_sheet(pages: list[np.ndarray], height: int = 600, gap: int = 20) -> Image.Image:
    """All reconstructed pages side by side, for a quick look."""
    scaled = [Image.fromarray(p).resize((int(p.shape[1] * height / p.shape[0]), height))
              for p in pages]
    sheet = Image.new("RGB", (sum(s.width for s in scaled) + gap * (len(scaled) + 1),
                              height + 2 * gap), (34, 92, 66))
    x = gap
    for s in scaled:
        sheet.paste(s, (x, gap))
        x += s.width + gap
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan", help="photo/scan of the strips lying on a dark mat")
    ap.add_argument("--out", default="outputs", help="output folder")
    ap.add_argument("--read", action="store_true",
                    help="Level 2: use OCR to repair weak joins (slower, needs Tesseract)")
    ap.add_argument("--truth", help="answer key from make_scan.py, used ONLY to score the result")
    ap.add_argument("--animate", action="store_true", help="also save an MP4 and GIF of the rebuild")
    ap.add_argument("--workers", type=int, default=2, help="CPU processes for OCR")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scan_img = Image.open(args.scan)
    strips, boxes = find_strips(scan_img)
    print(f"Found {len(strips)} strips in the scan.")

    groups = group_by_paper(strips)
    print(f"Paper colour says there are {len(groups)} documents "
          f"({', '.join(str(len(g)) for g in groups)} strips).")

    truth = match_truth(boxes, json.loads(Path(args.truth).read_text())) if args.truth else None
    solution, pages, accuracies = [], [], []
    for d, group in enumerate(groups, 1):
        print(f"\nDocument {d}:")
        sub = [strips[i] for i in group]
        order, blank = solve_document(sub, read=args.read, workers=args.workers)

        page = assemble(sub, order)
        Image.fromarray(page).save(out / f"doc_{d}.png")
        pages.append(page)
        solution.append([list(map(int, boxes[group[k]])) for k in order])
        print(f"    saved {out / f'doc_{d}.png'}")

        if truth is not None:
            labels = [(t["doc"], t["pos"]) if t else (-1, -1) for t in (truth[group[k]] for k in order)]
            acc = neighbour_accuracy(labels, [blank[k] for k in order])
            accuracies.append(acc)
            print(f"    score vs answer key: {acc:.1%} of neighbours correct")

    contact_sheet(pages).save(out / "all_documents.png")
    (out / "solution.json").write_text(json.dumps({"scan": str(args.scan), "documents": solution}))
    print(f"\nOverview: {out / 'all_documents.png'}")
    if accuracies:
        print(f"Average neighbour accuracy: {np.mean(accuracies):.1%}   "
              f"Pages fully correct: {sum(a == 1.0 for a in accuracies)}/{len(accuracies)}")

    if args.animate:
        from shredder.animate import render_frames, save_gif, save_video
        scan_arr = np.asarray(scan_img.convert("RGB"))
        save_video(render_frames(scan_arr, solution), str(out / "rebuild.mp4"))
        save_gif(render_frames(scan_arr, solution), str(out / "rebuild.gif"))
        print(f"Animation: {out / 'rebuild.mp4'} and {out / 'rebuild.gif'}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
