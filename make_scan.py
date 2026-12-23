"""Step 1: create sample documents, shred them, and photograph the pile.

Example:
    python make_scan.py --docs 3 --strips 32
    python make_scan.py --strips 64 --noise 8 --blur 0.8 --jpeg 85   # hard mode
"""
import argparse
import json
from pathlib import Path

from shredder.documents import make_samples
from shredder.shredding import make_scan, simulate_scanner


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=int, default=3, help="number of documents (1-3)")
    ap.add_argument("--strips", type=int, default=32, help="strips per document")
    ap.add_argument("--noise", type=float, default=0.0, help="scanner noise (0 = clean, 8 = rough)")
    ap.add_argument("--blur", type=float, default=0.0, help="scanner blur in pixels (e.g. 0.8)")
    ap.add_argument("--jpeg", type=int, default=None, help="save through JPEG at this quality (e.g. 85)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="samples", help="output folder")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "originals").mkdir(parents=True, exist_ok=True)
    pages = make_samples(args.docs, seed=args.seed)
    for i, page in enumerate(pages, 1):
        page.save(out / "originals" / f"doc_{i}.png")

    scan, truth = make_scan(pages, args.strips, seed=args.seed + 6)
    scan = simulate_scanner(scan, args.noise, args.blur, args.jpeg, seed=args.seed)
    scan.save(out / "scan.png")
    (out / "truth.json").write_text(json.dumps(truth))
    print(f"Shredded {args.docs} documents into {args.strips} strips each "
          f"({len(truth)} strips in total).")
    print(f"Scan of the pile:   {out / 'scan.png'}")
    print(f"Hidden answer key:  {out / 'truth.json'}  (used only to score the result)")


if __name__ == "__main__":
    main()
