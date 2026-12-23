# Shredder Solver 🧩

**Rebuild shredded documents from a single photo of the pile, using classic computer vision and OCR. No deep learning, and under 1,000 lines of readable Python.**

**Code by Susmita Sen and Ribhu Mukherjee** · [@ribhu_susmita](https://www.instagram.com/ribhu_susmita/)

<p align="center">
  <img src="docs/rebuild.gif" width="360" alt="Strips flying from the scanned pile back into three pages">
</p>

In December 2026 a viral video showed OpenAI's GPT-6.3 Astra putting four shredded documents back together from one overhead photo. This repo rebuilds the core idea from scratch so you can see **how** such a thing works. It covers:

- finding every strip in a photo,
- working out **how many documents** were mixed together and which strip belongs to which,
- putting each document's strips back in order by matching pixels across the cuts (**Level 1: vision**),
- fixing the joins that pixels can't settle by checking whether the page **reads** like real text (**Level 2: language**).

> **Scope, honestly:** this solves **strip-cut** shredding (long vertical strips) on scans that this repo generates. Cross-cut shredding (small confetti pieces) is far harder and is listed as a challenge below.

---

## Quick start

You need **Python 3.9+**. Level 2 also needs the **Tesseract** OCR program.

```bash
git clone https://github.com/ribhu0908/shredder-solver.git
cd shredder-solver
pip install -r requirements.txt

# Tesseract (only needed for --read)
#   Ubuntu/Debian: sudo apt install tesseract-ocr
#   macOS:         brew install tesseract
#   Windows:       https://github.com/UB-Mannheim/tesseract/wiki
```

**1. Shred three documents and photograph the pile**

```bash
python make_scan.py --docs 3 --strips 32
```

This writes `samples/scan.png` (the photo) and `samples/truth.json` (the answer key; the solver never uses it to solve, only `--truth` reads it to score).

| The input: one photo of 96 shuffled strips | The output |
|---|---|
| ![scan](docs/scan.jpg) | ![result](docs/result.jpg) |

**2. Rebuild them**

```bash
python solve.py samples/scan.png --truth samples/truth.json --animate
```

```text
Found 96 strips in the scan.
Paper colour says there are 3 documents (32, 32, 32 strips).

Document 1:
    Level 1 (edges): ordered by matching pixels across every cut
    saved outputs/doc_1.png
    score vs answer key: 100.0% of neighbours correct
...
Average neighbour accuracy: 100.0%   Pages fully correct: 3/3
```

`--truth` is only used to score the result. `--animate` also saves `outputs/rebuild.mp4` and `outputs/rebuild.gif`.

**3. Try hard mode, then turn on reading**

```bash
python make_scan.py --strips 64 --noise 12 --blur 1.0 --jpeg 85 --out samples_hard
python solve.py samples_hard/scan.png --truth samples_hard/truth.json --out outputs_hard
python solve.py samples_hard/scan.png --truth samples_hard/truth.json --out outputs_hard --read
```

**Run the tests:** `python -m pytest -q`

---

## How it works

```mermaid
flowchart LR
    A[Photo of pile] --> B[1. Find strips]
    B --> C[2. Group by paper colour]
    C --> D[3. Level 1: edge matching<br/>beam search + block moves]
    D --> E[4. Margin rule]
    E --> F{--read?}
    F -- no --> G[Pages]
    F -- yes --> H[5. Level 2: OCR judges<br/>the near-ties] --> G
```

### 1. Find the strips: [`shredder/segment.py`](shredder/segment.py)

The strips lie on a green mat. Every pixel is compared with the mat colour; anything clearly different is paper. Contours of that mask give one box per strip.

The tricky part is **edges**. Blur and JPEG smear each paper edge over 2-3 pixels, and a box that is one pixel too wide or narrow ruins the matching in step 3. So each edge is refined to the point where the colour is **half way between mat and paper**, then the median is taken over hundreds of rows. Dark ink can look like the mat, so small vertical gaps in the mask are closed first; otherwise a line of text would cut a narrow strip in two.

### 2. How many documents? [`shredder/solver.py`](shredder/solver.py) → `group_by_paper`

Each strip's **paper tint** is the median colour of its bright pixels, which ignores ink and logos. Strips whose tints are within a small distance are linked (single-linkage clustering with union-find). The number of documents is **not given**: it falls out of the clustering.

### 3. Level 1: put strips in order by vision: `edge_costs`, `beam_search`, `block_moves`

**Edge cost.** For strips *i* and *j*, how badly does *j* fit right after *i*?

- **Prediction, not plain comparison.** Extend the last column of *i* by its own gradient (`2·last − second_last`) and compare that with *j*'s first column, then do the same in the other direction. A stroke that is getting darker should keep getting darker across the cut.
- **Normalisation.** Blank-against-blank is cheap for every pair, so a raw cost says little. Each cost is divided by the second-best cost in its row and column, which rewards matches that are clearly better than the alternatives.

**Search.** Finding the best order is a shortest Hamiltonian path problem (a travelling-salesman relative, NP-hard in general):

- **Beam search** builds orders left to right and keeps the 300 cheapest partial orders at each step.
- **Block moves** then repair it. Beam search can commit early to a wrong join, which leaves a whole block in the wrong place, so we repeatedly move the block of consecutive strips whose move lowers the total cost the most. On narrow, noisy strips this one step took accuracy from about 92% to 99%.

### 4. The margin rule: `fix_margins`

Pages have blank margins on the left **and** right. To edge matching, "right margin glued to left margin" looks perfect, so a page can come out **rotated**, with its right half on the left. If the longest run of blank strips sits in the middle of the order, the order is treated as a loop and cut open there. Blank strips are pixel-identical, so they are also split evenly between the two sides.

### 5. Level 2: let reading fix the rest: [`shredder/language.py`](shredder/language.py)

With narrow strips on a rough scan, some wrong orders cost **exactly the same** to the pixels as the right one. Text gives a second opinion. This is the `"Accou"` + `"nt"` idea: a correct page OCRs into real words with high confidence, while a wrong page produces broken words.

1. After Level 1 converges, no block move lowers the edge cost. List the 48 block moves that raise it the **least** (`near_tie_moves`). These are the near-ties: decisions the pixels can't really make.
2. OCR the page each move would produce, and accept the move that **reads best**.
3. Repeat until no move improves the reading score.

Reading only gets a vote where pixels are undecided, which keeps it fast and keeps it from overruling clear visual evidence. Tesseract's confidence already includes a language model, so it works as the "language prior". This is a small, transparent version of what a large multimodal model does far more powerfully.

Hard mode, the same scan solved both ways (`docs/level1_vs_level2.jpg`):

![Level 1 vs Level 2](docs/level1_vs_level2.jpg)

```text
$ python solve.py samples_hard/scan.png --truth samples_hard/truth.json --read
...
Document 3:
    Level 1 (edges): ordered by matching pixels across every cut
    Level 2 (reading): OCR the near-ties, keep what reads better
    reading score before: 85.6
    round 1: moved a block, reading score -> 90.9
    score vs answer key: 100.0% of neighbours correct
```

---

## Results

`python benchmark.py --read` runs 3 random seeds × 3 documents per setting (9 pages) on 2 CPU cores. **Neighbour accuracy** is the share of strips whose right-hand neighbour is correct, ignoring blank margin strips, which are pixel-identical so no method can order them.

| Setting | Method | Found all 3 docs | Neighbour accuracy | Pages fully correct | Time |
|---|---|---|---|---|---|
| 32 strips, clean scan | Level 1 | 3/3 runs | 100.0% | 9/9 | 3s |
| 32 strips, clean scan | Level 1 + 2 | 3/3 runs | 100.0% | 9/9 | 99s |
| 32 strips, rough scan | Level 1 | 3/3 runs | 100.0% | 9/9 | 4s |
| 32 strips, rough scan | Level 1 + 2 | 3/3 runs | 100.0% | 9/9 | 92s |
| 48 strips, rough scan | Level 1 | 3/3 runs | 100.0% | 9/9 | 8s |
| 48 strips, rough scan | Level 1 + 2 | 3/3 runs | 100.0% | 9/9 | 95s |
| 64 strips, rough scan | Level 1 | 3/3 runs | 99.2% | 8/9 | 12s |
| 64 strips, rough scan | Level 1 + 2 | 3/3 runs | 99.2% | 8/9 | 129s |
| 64 strips, very rough | Level 1 | 3/3 runs | 95.9% | 5/9 | 12s |
| 64 strips, very rough | Level 1 + 2 | 3/3 runs | **97.4%** | **8/9** | 175s |

*Rough scan* = Gaussian blur 0.8 px + noise σ 8 + JPEG quality 85. *Very rough* = blur 1.0 px + noise σ 12 + JPEG 85. Pages are 800 px wide, so 64 strips are 12 px each. Times are for all 9 pages.

What to take from it:
- At 32-48 strips, vision alone rebuilds every page, even from a blurry, noisy JPEG.
- At 64 strips with heavy noise, pixels alone run out of information: some wrong orders cost exactly as much as the right one. Reading settles 3 of those 4 pages (5/9 → 8/9 fully correct), at the cost of time, since OCR is the slow part.
- Reading can't rescue a page that has several errors at once; the one page it misses in each hard setting is like that. On such a badly scrambled page the OCR signal is weak, and it can even make things slightly worse.

---

## Project structure

```text
make_scan.py          create sample documents, shred them, "photograph" the pile
solve.py              rebuild documents from a scan
benchmark.py          accuracy over many settings and seeds
shredder/
  documents.py        sample pages (offer letter, bank statement, medical report; all fictional)
  shredding.py        strip-cut shredder + scanner simulation (blur, noise, JPEG)
  segment.py          find strips in the photo, sub-pixel-robust edges
  solver.py           paper-colour grouping, edge costs, beam search, block moves, margin rule
  language.py         Level 2: OCR-guided repair
  pipeline.py         the per-document solve used by solve.py and benchmark.py
  metrics.py          scoring against the answer key
  animate.py          the flying-strips video
tests/                pytest end-to-end checks
```

## Using your own shredded paper

The code is tested on generated scans. To try real strips:

- Lay the strips **upright**, **not touching**, on a **plain dark or coloured** surface (a green cutting mat is ideal), with even light.
- Shoot **straight down**, filling the frame, then crop away anything that isn't mat or strips.
- Use documents on different paper tints if you want them separated automatically.

Expect to need tuning (for example `threshold` in `find_strips`). Real strips curl and get torn edges, which this version doesn't model.

## Limitations

- **Strip-cut only.** Cross-cut pieces need 2-D placement and are a much harder puzzle.
- **Strips must be upright.** No rotation or upside-down detection yet.
- **Documents on identical paper** fall into one group. Splitting them needs edge evidence, not colour.
- **Synthetic data.** Real photos add perspective, shadows and curl.
- **Level 2 is slow** (about 5-30 s per page on 2 cores) and needs printed, OCR-friendly text.

## Level 3 challenges 🚀

Pick one and make it your own project:

1. **Cross-cut mode.** Cut each strip horizontally too, then solve rows and columns jointly.
2. **Upside-down strips.** Add a rotated copy of every strip as a candidate and let the cost decide.
3. **Same-paper documents.** Split one long chain into documents where the edge evidence breaks.
4. **An LLM judge.** Send the OCR text of the top few candidates to an LLM and ask which reads most naturally. Compare it with Tesseract confidence.
5. **A real photo pipeline.** Add perspective correction (`cv2.getPerspectiveTransform`) and test on your own shredded paper.
6. **A faster Level 2.** OCR only the text lines near the changed joins, or cache word boxes.
7. **A better search.** Try a proper TSP solver (2-opt / Or-opt / LKH) and compare against beam search + block moves.

## Put it on your resume

> - Built a shredded-document reconstruction system in Python (OpenCV, NumPy, Tesseract) that segments strips from a single photo, separates mixed documents by paper colour, and reorders strips with a gradient-prediction edge cost, beam search and block-move local search; 100% page accuracy at 48 strips per page on noisy, blurred scans.
> - Added an OCR-based "language prior" that re-judges only the moves the pixels can't separate (near-ties) and keeps what reads best, raising fully-correct pages on 12-px strips under heavy noise from 5/9 to 8/9; wrote a reproducible benchmark and pytest suite.

## Interview questions this project prepares you for

1. **Why is ordering strips NP-hard, and what did you do about it?** It is a shortest Hamiltonian path problem. We use a heuristic: beam search for a good start, then local search (block moves). Know the trade-off between beam width, speed and quality.
2. **Why normalise the edge cost?** Blank-vs-blank pairs are cheap everywhere, so raw costs are ambiguous. Dividing by the second-best match measures how *distinctive* a match is.
3. **How do you find edges reliably on a blurry image?** Use the half-way crossing between background and foreground, with the median over many rows.
4. **How do you know how many documents there are without being told?** Clustering by paper colour with a distance threshold (single-linkage / union-find), not a fixed k.
5. **Why does OCR help, and why is it the slow part?** A correct page produces confident real words. Each candidate needs a full OCR pass, so the cheap edge cost picks which candidates are worth reading (the near-ties).
6. **How would you scale this to cross-cut shredding or 10,000 pieces?** Think about 2-D compatibility, spatial indexing, and greedy-then-refine strategies like the DARPA Shredder Challenge (2011) teams used.
7. **How do you measure success when some answers are indistinguishable?** Ignore pixel-identical blank strips and report both neighbour accuracy and fully correct pages.

## Responsible use

Only shred and rebuild **your own** documents. The lesson goes the other way too: strip-cut shredders protect very little, so for anything sensitive use a cross-cut **P-5 or higher** shredder, or burn it.

## License

MIT. Code by Susmita Sen and Ribhu Mukherjee ([@ribhu_susmita](https://www.instagram.com/ribhu_susmita/)) as a hands-on companion to our reel on how AI finds patterns in what looks random.
