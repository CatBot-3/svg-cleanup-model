"""Tests for the Phase 1 pipeline. They use small hand-written SVGs, so no dataset is needed.

    python -m pytest -q
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from svgclean.baselines import simplify_doc, svgo_available, svgo_baseline, inkscape_path, inkscape_baseline  # noqa: E402
from svgclean.canonical import canonicalize, canonicalize_doc, render_match  # noqa: E402
from svgclean.corrupt import (make_messy, op_chord_fragment, op_restart_shuffle, op_straight_curves,  # noqa: E402
                              op_subdivide)
from svgclean.doc import Contour, Doc, Seg, Shape, n_anchors, to_svg  # noqa: E402
from svgclean.geometry import (circle_contour, contour_poly, detect_circle, reverse_contour,  # noqa: E402
                               rotate_contour, signed_area)
from svgclean.metrics import construction, evaluate, fidelity  # noqa: E402
from svgclean.normalize import normalize, normalize_svg  # noqa: E402
from svgclean.render import compare, render_alpha  # noqa: E402
from svgclean.trace import trace_doc  # noqa: E402

# A ring (outer circle with a hole, written with arcs), a rounded square drawn with
# relative quadratics, an H/V polygon under a group transform, a real <circle>, a
# <rect>, and a degenerate "M x y Z" like Material Symbols' trailing subpath.
MIXED = """<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 32 32">
<path d="M8,2a6,6,0,1,1-6,6,6,6,0,0,1,6-6m0,2a4,4,0,1,0,4,4A4,4,0,0,0,8,4Z"/>
<path d="M18 2h8q4 0 4 4v4q0 4-4 4h-8q-4 0-4-4V6q0-4 4-4Zm5 6Z"/>
<g transform="translate(2 18) scale(0.5)"><path d="M0 0H10V8H6v8H0Z"/></g>
<circle cx="24" cy="24" r="5"/>
<rect x="12" y="26" width="6" height="4"/>
</svg>"""


def iou(a, b, size=256):
    A, B = render_alpha(a, size) > 0.5, render_alpha(b, size) > 0.5
    return (A & B).sum() / max((A | B).sum(), 1)


def all_points(doc):
    for s in doc.shapes:
        for c in s.contours:
            yield c.start
            for g in c.segs:
                yield from g.pts


# ---------------------------------------------------------------- normalize

def test_normalize_vocabulary_and_fidelity():
    doc, info = normalize_svg(MIXED, 256)
    kinds = {s.kind for s in doc.shapes}
    assert kinds == {"path", "circle", "rect"}
    for s in doc.shapes:
        for c in s.contours:
            assert c.segs[-1].end == c.start  # explicit closure invariant
            assert all(g.kind in ("L", "C") for g in c.segs)
    for x, y in all_points(doc):
        assert float(x).is_integer() and float(y).is_integer()
        assert -1 <= x <= 257 and -1 <= y <= 257
    assert info.had_arcs
    assert info.dropped_degenerate >= 1  # the "m5 6Z" subpath
    assert iou(MIXED, doc, 512) > 0.98


def test_arc_circle_becomes_four_cubics():
    doc = normalize('<svg viewBox="0 0 32 32"><path d="M16,4a12,12,0,1,1-12,12,12,12,0,0,1,12-12Z"/></svg>')
    c = doc.shapes[0].contours[0]
    assert len(c.segs) == 4 and all(s.kind == "C" for s in c.segs)
    assert detect_circle(c) is not None


def test_material_viewbox_with_negative_origin():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 -960 960 960">'
           '<path d="M160-120v-480l320-240 320 240v480H160Z"/></svg>')
    doc = normalize(svg, 256)
    xs = [p[0] for p in all_points(doc)]
    ys = [p[1] for p in all_points(doc)]
    assert min(xs) >= 40 and max(xs) <= 216 and min(ys) >= 30 and max(ys) <= 230
    assert iou(svg, doc, 256) > 0.99


def test_non_square_viewbox_renders_centered():
    # Font Awesome style: 384 x 512 viewBox; original and normalized must line up
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 384 512"><path d="M0 0H384V512H0Z"/></svg>'
    assert iou(svg, normalize(svg), 256) > 0.99


def test_svg_without_viewbox_uses_width_height():
    # VTracer-style output: pixel width/height, no viewBox (128 px maps exactly onto the 256 grid)
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128"><path d="M16 16H112V112H16Z" fill="#ff0000"/></svg>'
    doc = normalize(svg)
    assert doc.shapes[0].fill == "#ff0000"
    assert iou(svg, doc, 256) > 0.99


# ---------------------------------------------------------------- canonicalize

def _square(start_corner: int, reverse: bool) -> Doc:
    pts = [(64, 64), (192, 64), (192, 192), (64, 192)]
    c = Contour(pts[0], [Seg("L", (p,)) for p in pts[1:] + pts[:1]])
    if reverse:
        c = reverse_contour(c)
    return Doc([Shape("path", [rotate_contour(c, start_corner)])], 256)


def test_square_eight_ways_one_form():
    forms = {to_svg(canonicalize_doc(_square(k, r))) for k in range(4) for r in (False, True)}
    assert len(forms) == 1


def test_canonical_invariance_and_orientation():
    clean, info = canonicalize(normalize(MIXED))
    assert clean is not None and not info.fallback
    ref = to_svg(clean)
    rng = random.Random(0)
    for _ in range(25):
        shuffled = op_restart_shuffle(clean, rng)
        assert to_svg(canonicalize_doc(shuffled)) == ref
    ring = clean.shapes[[i for i, s in enumerate(clean.shapes) if s.kind == "path"][0]]
    areas = sorted(signed_area(contour_poly(c)) for c in ring.contours)
    assert areas[0] < 0 < areas[-1]  # hole counter-clockwise, outer clockwise on screen
    assert canonicalize_doc(clean).shapes == clean.shapes  # idempotent


def test_nonzero_fallback_keeps_picture():
    # two same-direction nested squares: under nonzero the inner one is NOT a hole
    d = '<svg viewBox="0 0 10 10"><path d="M1 1H9V9H1ZM3 3H7V7H3Z"/></svg>'
    doc = normalize(d)
    out, info = canonicalize(doc)
    assert out is not None and info.fallback
    assert render_match(doc, out)[0]


# ---------------------------------------------------------------- corruptions

@pytest.mark.parametrize("op", [op_subdivide, op_straight_curves, op_chord_fragment, op_restart_shuffle])
def test_exact_ops_preserve_picture(op):
    clean = canonicalize(normalize(MIXED))[0]
    rng = random.Random(1)
    for _ in range(5):
        out = op(clean, rng)
        a, b = render_alpha(clean, 256), render_alpha(out, 256)
        assert np.abs(a - b).mean() < 1e-3


def test_make_messy_changes_structure_not_picture():
    clean = canonicalize(normalize(MIXED))[0]
    rng = random.Random(3)
    for _ in range(10):
        messy, ops, v = make_messy(clean, rng)
        assert messy is not None and v["iou"] >= 0.97
        assert "primitive_to_path" in ops  # primitives always become paths in the input
        assert all(s.kind == "path" for s in messy.shapes)


def test_trace_roundtrip():
    clean = canonicalize(normalize(MIXED))[0]
    tr = trace_doc(clean, 256)
    assert iou(clean, tr) > 0.95


# ---------------------------------------------------------------- metrics and baselines

def test_circle_metrics():
    good = Doc([Shape("path", [circle_contour(128, 128, 80)])], 256)
    m = construction(good, good)
    assert m["anchors_at_extrema"] == 1.0 and m["extrema_covered"] == 1.0
    assert m["path_circles"] == 1 and m["smooth_preserved"] == 1.0 and m["spurious_corners"] == 0
    # same circle with anchors at 45 degrees: every extreme falls inside a segment
    c = circle_contour(0, 0, 80)
    rot = lambda p: (128 + (p[0] - p[1]) / math.sqrt(2), 128 + (p[0] + p[1]) / math.sqrt(2))
    c45 = Contour(rot(c.start), [Seg("C", tuple(rot(p) for p in s.pts)) for s in c.segs])
    m45 = construction(Doc([Shape("path", [c45])], 256))
    assert m45["extrema_covered"] == 0.0
    prim = Doc([Shape("circle", [], (128, 128, 80))], 256)
    assert construction(prim, prim)["primitives_recovered"] == 1.0
    assert construction(good, prim)["primitives_recovered"] == 0.0


def test_rdp_schneider_refits_polyline_circle():
    ts = np.linspace(0, 2 * math.pi, 65)[:-1]
    pts = [(128 + 90 * math.cos(t), 128 + 90 * math.sin(t)) for t in ts]
    poly = Contour(pts[0], [Seg("L", (p,)) for p in pts[1:] + pts[:1]])
    doc = Doc([Shape("path", [poly])], 256)
    out = simplify_doc(doc, tol=1.0)
    assert n_anchors(out) <= 10
    assert fidelity(out, doc)["iou"] > 0.98


def test_evaluate_rows():
    clean = canonicalize(normalize(MIXED))[0]
    messy, _, _ = make_messy(clean, random.Random(5))
    row = evaluate(to_svg(messy), messy, clean)
    assert row["valid"] == 1.0 and row["iou_vs_input"] > 0.999
    assert evaluate("<svg>broken", messy, clean)["valid"] == 0.0


@pytest.mark.skipif(not svgo_available(), reason="run `npm install` for SVGO")
def test_svgo_baseline():
    clean = canonicalize(normalize(MIXED))[0]
    out = svgo_baseline([clean], precision=2)[0]
    assert out is not None and iou(clean, normalize(out)) > 0.97


@pytest.mark.skipif(inkscape_path() is None, reason="Inkscape not installed")
def test_inkscape_baseline():
    clean = canonicalize(normalize(MIXED))[0]
    out = inkscape_baseline([clean], threshold=0.002)[0]
    assert out is not None and iou(clean, normalize(out, skip_strokes=False)) > 0.95


# ---------------------------------------------------------------- colour (emoji)

# A face: yellow disc with two eye-shaped holes, brown eyes painted over the holes,
# and a red mouth that overlaps the face (so its order relative to the face matters).
FACE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36">
<path fill="#ffcc4d" d="M18 2a16 16 0 1 1 0 32a16 16 0 1 1 0-32Z M11 10h4v6h-4Z M21 10h4v6h-4Z"/>
<path fill="#664500" d="M11 10h4v6h-4Z"/>
<path fill="#664500" d="M21 10h4v6h-4Z"/>
<path fill="#e0245e" d="M10 22h16q-2 6-8 6t-8-6Z"/>
</svg>"""


def test_colour_survives_normalize_and_canonicalize():
    doc = normalize(FACE)
    assert {s.fill for s in doc.shapes} == {"#ffcc4d", "#664500", "#e0245e"}
    clean, info = canonicalize(doc)
    assert clean is not None
    assert compare(FACE, clean)["color_iou"] > 0.98
    # shuffling may not move the mouth under the face: the canonical form stays the same
    rng = random.Random(0)
    for _ in range(10):
        assert to_svg(canonicalize_doc(op_restart_shuffle(clean, rng))) == to_svg(clean)


def test_colour_ops_keep_the_picture():
    from svgclean.corrupt import op_palette_fragment, op_stacked_layers
    clean = canonicalize(normalize(FACE))[0]
    rng = random.Random(1)
    face = [s for s in clean.shapes if s.fill == "#ffcc4d"][0]
    for _ in range(5):
        stacked = op_stacked_layers(clean, random.Random(rng.random()))
        assert compare(clean, stacked)["color_iou"] > 0.99
    # with the eyes on top, the face's holes are hidden, so they can be filled in
    filled = op_stacked_layers(clean, random.Random(7))
    assert any(len([s for s in filled.shapes if s.fill == "#ffcc4d"][0].contours) < len(face.contours)
               for filled in [op_stacked_layers(clean, random.Random(k)) for k in range(10)])
    frag = op_palette_fragment(clean, rng)
    assert compare(clean, frag)["color_iou"] > 0.99


def test_make_messy_on_emoji_uses_colour_ops():
    clean = canonicalize(normalize(FACE))[0]
    rng = random.Random(2)
    seen = set()
    for _ in range(20):
        messy, ops, sc = make_messy(clean, rng)
        assert messy is not None and sc["color_iou"] >= 0.95
        seen.update(ops)
    assert seen & {"palette_fragment", "stacked_layers"}


def test_vtracer_trace_keeps_colours():
    pytest.importorskip("vtracer")
    from svgclean.trace import trace_vtracer
    clean = canonicalize(normalize(FACE))[0]
    tr = trace_vtracer(clean, 256)
    assert compare(clean, tr)["color_iou"] > 0.9
    assert len({s.fill for s in tr.shapes}) >= 3


def test_viewbox_writer_keeps_colours():
    from svgclean.baselines import to_svg_viewbox
    clean = canonicalize(normalize(FACE))[0]
    assert compare(clean, normalize(to_svg_viewbox(clean)))["color_iou"] > 0.98


def test_evaluate_reports_colour():
    clean = canonicalize(normalize(FACE))[0]
    row = evaluate(clean, clean, clean)
    assert row["color_iou_vs_clean"] == 1.0 and row["colours"] == 3
