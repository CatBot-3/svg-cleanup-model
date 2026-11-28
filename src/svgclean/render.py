"""Rasterize SVGs with resvg (via resvg-py) into coverage masks and colour images.

Two comparisons are built on these renders:

* shape: IoU of the coverage masks (alpha > 0.5), which is all there is to
  compare for monochrome icons;
* colour: both images composited on white, then compared pixel by pixel over
  the pixels either one inks. Compositing on white is what a viewer sees, and it
  makes a fully covered region look the same whatever is hidden underneath it,
  which is exactly the freedom a cleanup may use (stacked vs cutout layers).
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Dict, Union

import numpy as np
from PIL import Image
import resvg_py

from .doc import Doc, to_svg

_ROOT = re.compile(r"<svg\b[^>]*>", re.S)
_SIZE_ATTR = re.compile(r'\s(width|height|preserveAspectRatio)\s*=\s*("[^"]*"|\'[^\']*\')')

# a pixel counts as the right colour when no channel is off by more than this
COLOR_TOL = 0.06


def _force_size(svg: str, size: int) -> str:
    """Pin the root viewport to size x size, so a non-square viewBox is centered.

    Dropping width/height instead would make resvg size the image from the
    viewBox (e.g. 384 x 512) and the square canvas would hold it top-left,
    while normalize() centers it; the two would then never line up.
    """
    m = _ROOT.search(svg)
    if not m:
        return svg
    vb = ""
    if "viewBox" not in m.group(0):
        from .normalize import viewbox_from_size
        wh = viewbox_from_size(m.group(0))
        if wh is None:
            return svg
        vb = f' viewBox="0 0 {wh[0]} {wh[1]}"'
    head = _SIZE_ATTR.sub("", m.group(0))
    closing = "/>" if head.endswith("/>") else ">"
    head = head[: -len(closing)].rstrip() + vb + f' width="{size}" height="{size}"' + closing
    return svg[: m.start()] + head + svg[m.end():]


def render_rgba(src: Union[Doc, str], size: int = 256) -> np.ndarray:
    """Render to float32 RGBA in [0, 1], shape (size, size, 4), straight (not premultiplied) alpha."""
    svg = to_svg(src) if isinstance(src, Doc) else _force_size(src, size)
    png = resvg_py.svg_to_bytes(svg_string=svg, width=size, height=size)
    a = np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGBA"), dtype=np.float32) / 255.0
    if a.shape[:2] != (size, size):  # non-square viewBox: pad to a square canvas
        out = np.zeros((size, size, 4), np.float32)
        h, w = a.shape[:2]
        out[:h, :w] = a[:size, :size]
        a = out
    return a


def render_alpha(src: Union[Doc, str], size: int = 256) -> np.ndarray:
    """Coverage (alpha) per pixel, float32 in [0, 1]."""
    return render_rgba(src, size)[..., 3]


def on_white(rgba: np.ndarray) -> np.ndarray:
    """Composite straight-alpha RGBA over a white background -> RGB."""
    a = rgba[..., 3:]
    return rgba[..., :3] * a + (1.0 - a)


def _edges(rgb: np.ndarray) -> np.ndarray:
    """Pixels next to a colour change: some 8-neighbour differs by more than COLOR_TOL.

    A neighbour differs by more than t on a channel exactly when the 3x3 maximum
    exceeds the pixel by t or the 3x3 minimum falls below it by t, and 3x3
    max/min filters separate into a row pass and a column pass, so this takes 8
    array operations instead of 8 neighbour comparisons over all channels.
    """
    pad = np.pad(rgb.astype(np.float32, copy=False), ((1, 1), (1, 1), (0, 0)), mode="edge")
    rmax = np.maximum(np.maximum(pad[:, :-2], pad[:, 1:-1]), pad[:, 2:])
    rmin = np.minimum(np.minimum(pad[:, :-2], pad[:, 1:-1]), pad[:, 2:])
    hi = np.maximum(np.maximum(rmax[:-2], rmax[1:-1]), rmax[2:])
    lo = np.minimum(np.minimum(rmin[:-2], rmin[1:-1]), rmin[2:])
    c = pad[1:-1, 1:-1]
    return ((hi - c).max(-1) > COLOR_TOL) | ((c - lo).max(-1) > COLOR_TOL)


@dataclass
class Prepared:
    """A render plus what compare derives from it, for comparing many candidates with one reference."""
    rgba: np.ndarray
    rgb: np.ndarray
    edges: np.ndarray


def prepare(src: Union[Doc, str], size: int = 256) -> Prepared:
    rgba = render_rgba(src, size)
    rgb = on_white(rgba)
    return Prepared(rgba, rgb, _edges(rgb))


def compare(a, b, size: int = 256) -> Dict[str, float]:
    """Shape IoU, colour IoU and mean colour error between two renders.

    colour_iou: over the inked pixels that are at least one pixel away from a
    colour edge in both images, the fraction whose on-white colours agree within
    COLOR_TOL on every channel (1.0 = identical). Edge pixels are left out
    because their anti-aliased blend changes with sub-pixel shifts (rounding a
    36-unit emoji onto the 256 grid alone would cost ~2.5%); a region that is
    missing or wrongly coloured still has an interior and still counts.
    colour_err: mean of the largest per-channel difference over all inked
    pixels, edges included, so edge accuracy is not lost from view.
    Either side may be a ``prepare``d render of the same size.
    """
    pa = a if isinstance(a, Prepared) else prepare(a, size)
    pb = b if isinstance(b, Prepared) else prepare(b, size)
    ra, rb, ca, cb = pa.rgba, pb.rgba, pa.rgb, pb.rgb
    A, B = ra[..., 3] > 0.5, rb[..., 3] > 0.5
    union = (ra[..., 3] > 0.05) | (rb[..., 3] > 0.05)
    diff = np.abs(ca - cb).max(-1)
    interior = union & ~pa.edges & ~pb.edges
    return {
        "iou": float((A & B).sum() / max((A | B).sum(), 1)),
        "color_iou": float(((diff <= COLOR_TOL) & interior).sum() / max(int(interior.sum()), 1)),
        "color_err": float(diff[union].mean()) if union.any() else 0.0,
        "rmse": float(np.sqrt(np.mean((ra[..., 3] - rb[..., 3]) ** 2))),
    }


def to_png(src: Union[Doc, str], size: int = 256) -> Image.Image:
    rgb = on_white(render_rgba(src, size))
    return Image.fromarray((rgb * 255).astype(np.uint8), "RGB")
