"""Tests for the dihedral augmentation (svgclean.augment)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from svgclean.augment import TRANSFORMS, augment_clean, transform_doc, was_reoriented  # noqa: E402
from svgclean.canonical import canonicalize, canonicalize_doc  # noqa: E402
from svgclean.doc import to_svg  # noqa: E402
from svgclean.normalize import normalize  # noqa: E402
from svgclean.render import render_rgba  # noqa: E402
from svgclean.tokenizer import Vocab, encode  # noqa: E402
from test_pipeline import FACE, MIXED  # noqa: E402

# the same maps applied to a rendered image A[row = y, col = x]
ON_IMAGE = {
    "id": lambda A: A, "fx": lambda A: A[:, ::-1], "fy": lambda A: A[::-1, :], "r180": lambda A: A[::-1, ::-1],
    "t": lambda A: A.transpose(1, 0, 2), "at": lambda A: A.transpose(1, 0, 2)[::-1, ::-1],
    "r90": lambda A: A.transpose(1, 0, 2)[:, ::-1], "r270": lambda A: A.transpose(1, 0, 2)[::-1, :],
}


@pytest.mark.parametrize("src", [MIXED, FACE], ids=["mixed", "face"])
def test_every_map_draws_the_mapped_picture_in_canonical_form(src):
    c = canonicalize(normalize(src))[0]
    a = render_rgba(c, 256)
    V = Vocab()
    for name in TRANSFORMS:
        d = augment_clean(c, name, was_reoriented(c))
        b = render_rgba(d, 256)
        assert np.abs(b - ON_IMAGE[name](a)).max() < 0.1, name          # anti-aliasing only
        assert to_svg(canonicalize_doc(d)) == to_svg(d), name           # already canonical
        assert all(float(v).is_integer() for s in d.shapes for v in s.params), name
        assert abs(len(encode(d, V)) - len(encode(c, V))) <= 3, name    # a closing L may become implicit


def test_maps_compose_like_the_square_group():
    c = canonicalize(normalize(MIXED))[0]
    d = c
    for _ in range(4):
        d = augment_clean(d, "r90", True)
    assert to_svg(d) == to_svg(c)
    assert to_svg(augment_clean(augment_clean(c, "fx", True), "fx", True)) == to_svg(c)
    # mirror left-right, then rotate: (x, y) -> (g - x, y) -> (g - y, g - x), the anti-diagonal mirror
    assert to_svg(canonicalize_doc(transform_doc(transform_doc(c, "fx"), "r90"))) == \
        to_svg(canonicalize_doc(transform_doc(c, "at")))
