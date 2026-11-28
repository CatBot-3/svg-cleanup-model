"""Dihedral augmentation: the 8 rotations and mirrors of the square grid.

Stage B reproduced its 34,000 training drawings almost perfectly while
validation accuracy stalled: fresh mess makes the inputs endless, but the clean
targets are a fixed set. Rotating a drawing by a multiple of 90 degrees or
mirroring it gives a new, equally valid clean drawing, and these eight maps
are the only ones that
  * keep every coordinate on the integer grid (x -> g - x, x <-> y), and
  * keep horizontal and vertical tangents horizontal or vertical, so a
    designer's anchors on the extremes stay on the extremes.
Any other angle would put points off the grid and anchors off the extremes,
teaching the model constructions designers never use.

A transformed clean drawing is put back into canonical form. Mirroring reverses
every contour's direction, and canonicalization turns outer contours clockwise
again; the few drawings whose canonical form had to keep their original
directions (the render-check fallback) keep them here too.
"""
from __future__ import annotations

from typing import Callable, Tuple

from .canonical import canonicalize_doc
from .doc import Contour, Doc, Seg, Shape, to_svg

TRANSFORMS = ("id", "r90", "r180", "r270", "fx", "fy", "t", "at")


def point_map(name: str, g: int) -> Callable[[float, float], Tuple[float, float]]:
    """(x, y) -> (x', y') on a g x g grid, y pointing down."""
    return {
        "id": lambda x, y: (x, y),
        "r90": lambda x, y: (g - y, x),
        "r180": lambda x, y: (g - x, g - y),
        "r270": lambda x, y: (y, g - x),
        "fx": lambda x, y: (g - x, y),          # mirror left-right
        "fy": lambda x, y: (x, g - y),          # mirror top-bottom
        "t": lambda x, y: (y, x),               # mirror across the main diagonal
        "at": lambda x, y: (g - y, g - x),      # mirror across the other diagonal
    }[name]


def transform_doc(doc: Doc, name: str) -> Doc:
    """The drawing under one of the eight maps (not re-canonicalized)."""
    f = point_map(name, doc.grid)
    shapes = []
    for s in doc.shapes:
        if s.kind == "circle":
            cx, cy, r = s.params
            shapes.append(Shape("circle", [], (*f(cx, cy), r), s.fill, s.fill_rule))
        elif s.kind == "rect":
            x, y, w, h = s.params
            (ax, ay), (bx, by) = f(x, y), f(x + w, y + h)
            shapes.append(Shape("rect", [], (min(ax, bx), min(ay, by), abs(bx - ax), abs(by - ay)),
                                s.fill, s.fill_rule))
        else:
            cs = [Contour(f(*c.start), [Seg(sg.kind, tuple(f(*p) for p in sg.pts)) for sg in c.segs])
                  for c in s.contours]
            shapes.append(Shape("path", cs, (), s.fill, s.fill_rule))
    return Doc(shapes, doc.grid)


def was_reoriented(clean: Doc) -> bool:
    """True when a canonical drawing is in the reoriented form (outer clockwise, holes
    counter-clockwise), False for the rare render-check fallback that kept the input's
    directions."""
    return to_svg(canonicalize_doc(clean, reorient=True)) == to_svg(clean)


def augment_clean(clean: Doc, name: str, reorient: bool) -> Doc:
    """Canonical form of a canonical clean drawing under one of the eight maps."""
    return canonicalize_doc(transform_doc(clean, name), reorient=reorient)
