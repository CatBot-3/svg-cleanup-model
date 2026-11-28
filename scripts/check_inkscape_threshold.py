"""Sanity check: does the simplify threshold passed through the temporary profile take effect?

If Inkscape ignored the preference, every threshold would give the same anchor count.

    python scripts/check_inkscape_threshold.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.baselines import inkscape_baseline  # noqa: E402
from svgclean.doc import n_anchors  # noqa: E402
from svgclean.metrics import fidelity  # noqa: E402
from svgclean.normalize import normalize  # noqa: E402

import random  # noqa: E402

allp = [json.loads(l) for l in open(ROOT / "data" / "processed" / "pairs_test.jsonl", encoding="utf-8")]
pairs = random.Random(0).sample(allp, 40)
docs = [normalize(p["svg"]) for p in pairs]
print("input anchors", sum(n_anchors(d) for d in docs))
for th in (0.0005, 0.002, 0.01, 0.05):
    outs = inkscape_baseline(docs, threshold=th)
    ok = [normalize(o, skip_strokes=False) for o in outs if o]
    ious = [fidelity(o, d)["iou"] for o, d in zip(ok, docs)]
    print(f"threshold {th}: {len(ok)}/{len(docs)} outputs, anchors {sum(n_anchors(o) for o in ok)}, "
          f"mean IoU {sum(ious) / max(1, len(ious)):.3f}")
