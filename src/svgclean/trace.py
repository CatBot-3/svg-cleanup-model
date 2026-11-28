"""Raster tracing: potrace (pure-Python port ``potracer``) for monochrome icons, VTracer for colour.

potrace is used two ways:

* as a mess source: rasterize a clean icon at a low or medium resolution and
  trace it back, which yields the typical potrace output (anchors away from
  extrema, rounded corners, extra segments);
* as a baseline: potrace's own curve optimization (``opttolerance``) applied to
  a high-resolution render of a messy input.
"""
from __future__ import annotations

from typing import List

import numpy as np
import potrace

from .doc import Contour, Doc, Seg, Shape
from .normalize import quantize_doc
from .render import render_alpha


def trace_alpha(alpha: np.ndarray, grid: int, turdsize: int = 2, alphamax: float = 1.0,
                opticurve: bool = True, opttolerance: float = 0.2, quantize: bool = True) -> Doc:
    """Trace a coverage mask (1 = ink) into a single-element Doc on the grid."""
    h, w = alpha.shape
    s = grid / max(h, w)
    # potracer expects a boolean image with True = white paper (it inverts internally),
    # and silently thresholds float arrays at 127.5, so pass the background mask
    bm = potrace.Bitmap(alpha < 0.5)
    plist = bm.trace(turdsize=turdsize, alphamax=alphamax, opticurve=opticurve,
                     opttolerance=opttolerance)
    contours: List[Contour] = []
    for curve in plist:
        sp = curve.start_point
        start = (sp.x * s, sp.y * s)
        segs: List[Seg] = []
        for seg in curve.segments:
            e = (seg.end_point.x * s, seg.end_point.y * s)
            if seg.is_corner:
                c = (seg.c.x * s, seg.c.y * s)
                segs += [Seg("L", (c,)), Seg("L", (e,))]
            else:
                c1 = (seg.c1.x * s, seg.c1.y * s)
                c2 = (seg.c2.x * s, seg.c2.y * s)
                segs.append(Seg("C", (c1, c2, e)))
        if segs:
            if segs[-1].end != start:
                segs.append(Seg("L", (start,)))
            contours.append(Contour(start, segs))
    doc = Doc([Shape("path", contours)] if contours else [], grid)
    return quantize_doc(doc) if quantize else doc


def trace_doc(doc: Doc, resolution: int, **kw) -> Doc:
    """Rasterize ``doc`` at ``resolution`` px and trace it back onto the same grid."""
    return trace_alpha(render_alpha(doc, resolution), doc.grid, **kw)


# ---------------------------------------------------------------- colour: VTracer

def vtracer_svg(doc: Doc, resolution: int, **params) -> str:
    """Render ``doc`` on a transparent canvas at ``resolution`` px and trace it with VTracer.

    A transparent canvas keeps the background from being traced as one more
    shape. ``params`` go to vtracer.convert_raw_image_to_svg (hierarchical
    "stacked" or "cutout", filter_speckle, color_precision, layer_difference,
    corner_threshold, length_threshold, splice_threshold, path_precision).
    """
    import io

    import vtracer
    from PIL import Image

    from .render import render_rgba

    rgba = render_rgba(doc, resolution)
    buf = io.BytesIO()
    Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA").save(buf, "PNG")
    kw = {"colormode": "color", "hierarchical": "stacked", "mode": "spline"}
    kw.update(params)
    return vtracer.convert_raw_image_to_svg(buf.getvalue(), img_format="png", **kw)


def trace_vtracer(doc: Doc, resolution: int, **params) -> Doc:
    """VTracer output normalized back onto ``doc``'s grid."""
    from .normalize import normalize

    return normalize(vtracer_svg(doc, resolution, **params), doc.grid)


def random_vtracer_params(rng) -> dict:
    """VTracer settings drawn around its defaults, so the mess varies in kind and amount."""
    return {
        "hierarchical": rng.choice(["stacked", "stacked", "cutout"]),
        "filter_speckle": rng.choice([2, 4, 4, 8]),
        "color_precision": rng.choice([5, 6, 6, 7]),
        "layer_difference": rng.choice([8, 16, 16, 24]),
        "corner_threshold": rng.choice([45, 60, 60, 90]),
        "length_threshold": rng.choice([3.5, 4.0, 6.0]),
        "splice_threshold": rng.choice([30, 45, 60]),
    }
