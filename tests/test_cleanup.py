"""Tests for the render check that guards model outputs (svgclean.cleanup)."""
from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from svgclean.canonical import canonicalize  # noqa: E402
from svgclean.cleanup import Check, check_scores, choose, passes  # noqa: E402
from svgclean.corrupt import make_messy  # noqa: E402
from svgclean.doc import n_anchors  # noqa: E402
from svgclean.normalize import normalize  # noqa: E402
from svgclean.render import prepare  # noqa: E402
from test_pipeline import FACE, MIXED  # noqa: E402


def test_mess_passes_and_missing_parts_fail():
    for src in (MIXED, FACE):
        c = canonicalize(normalize(src))[0]
        ref = prepare(c, 256)
        assert passes(check_scores(c, ref, 256), Check())
        for s in range(3):
            assert passes(check_scores(make_messy(c, random.Random(s))[0], ref, 256), Check())
        for i in range(len(c.shapes)):
            d = copy.deepcopy(c)
            d.shapes = d.shapes[:i] + d.shapes[i + 1:]
            if d.shapes:
                assert not passes(check_scores(d, ref, 256), Check()), f"dropping element {i} went unnoticed"


def test_thick_difference_catches_what_iou_misses():
    """FACE without one eye keeps IoU 0.97, at the threshold; the thick difference rejects it."""
    c = canonicalize(normalize(FACE))[0]
    d = copy.deepcopy(c)
    d.shapes = d.shapes[:1] + d.shapes[2:]
    s = check_scores(d, prepare(c, 256), 256)
    assert s["iou"] > 0.96 and s["thick"] > 0.01


def test_choose_prefers_the_simplest_passing_candidate():
    c = canonicalize(normalize(MIXED))[0]
    messy = make_messy(c, random.Random(1))[0]
    broken = copy.deepcopy(c)
    broken.shapes = broken.shapes[1:]
    ref = prepare(messy, 256)
    k, scored = choose([broken, messy, c, None], ref, Check())
    assert k == 2 and n_anchors(c) <= n_anchors(messy)
    assert scored[3] is None
    k, _ = choose([broken], ref, Check())
    assert k is None


def test_split_keeps_order_and_fits_the_cap():
    """Runs are contiguous slices in drawing order, each within the cap, unless one shape alone is over it."""
    from svgclean.cleanup import Cleaner
    from svgclean.doc import Doc
    from svgclean.tokenizer import Vocab, encode

    c = canonicalize(normalize(MIXED))[0]
    cl = object.__new__(Cleaner)
    cl.vocab = Vocab(inline_color=True)
    whole = len(encode(c, cl.vocab))
    biggest = max(len(encode(Doc([s], c.grid), cl.vocab)) for s in c.shapes)
    for cap in (whole, whole - 1, biggest, 4):
        greedy, bal = cl.split(c, cap), cl.split(c, cap, balanced=True)
        assert len(bal) == len(greedy)
        longest = [max(len(encode(r, cl.vocab)) for r in runs) for runs in (greedy, bal)]
        assert longest[1] <= longest[0]
        for runs in (greedy, bal):
            assert [s for r in runs for s in r.shapes] == list(c.shapes)
            for r in runs:
                assert len(encode(r, cl.vocab)) <= cap or len(r.shapes) == 1
    assert len(cl.split(c, whole)) == 1 and len(cl.split(c, whole - 1)) > 1
    assert len(cl.split(c, 4)) == len(c.shapes)
