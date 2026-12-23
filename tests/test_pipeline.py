"""Fast end-to-end checks. Run with:  python -m pytest -q"""
import numpy as np

from shredder.documents import make_samples
from shredder.metrics import match_truth, neighbour_accuracy
from shredder.pipeline import solve_document
from shredder.segment import find_strips
from shredder.shredding import cut_into_strips, make_scan, simulate_scanner
from shredder.solver import assemble, fix_margins, group_by_paper


def _solve_scan(scan, truth):
    strips, boxes = find_strips(scan)
    gt = match_truth(boxes, truth)
    groups = group_by_paper(strips)
    accs = []
    for g in groups:
        order, blank = solve_document([strips[i] for i in g], log=lambda *a: None)
        labels = [(gt[g[k]]["doc"], gt[g[k]]["pos"]) for k in order]
        accs.append(neighbour_accuracy(labels, [blank[k] for k in order]))
    return len(strips), len(groups), accs


def test_finds_every_strip_and_document():
    pages = make_samples(3, seed=1)
    scan, truth = make_scan(pages, 24, seed=7)
    n_strips, n_docs, accs = _solve_scan(scan, truth)
    assert n_strips == 72
    assert n_docs == 3
    assert accs == [1.0, 1.0, 1.0]


def test_survives_a_rough_scan():
    pages = make_samples(2, seed=2)
    scan, truth = make_scan(pages, 32, seed=8)
    scan = simulate_scanner(scan, noise=8, blur=0.8, jpeg_quality=85, seed=2)
    n_strips, n_docs, accs = _solve_scan(scan, truth)
    assert n_strips == 64 and n_docs == 2
    assert min(accs) == 1.0


def test_cut_and_assemble_round_trip():
    page = make_samples(1, seed=3)[0]
    strips = cut_into_strips(page, 10)
    rebuilt = assemble(strips, list(range(10)))
    width = 10 * strips[0].shape[1]
    assert np.array_equal(rebuilt, np.asarray(page)[:, :width])


def test_fix_margins_opens_a_rotated_page():
    # strips 0,1 and 8,9 are blank margins; the solver glued the page in a loop
    blank = [True, True, False, False, False, False, False, False, True, True]
    rotated = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
    fixed = fix_margins(rotated, blank)
    assert fixed[2:8] == [2, 3, 4, 5, 6, 7]  # content back in order, margins at the ends
