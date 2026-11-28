"""Judge outputs on traced input by the drawing they render, not by exact coordinates.

    python scripts/traced_report.py results/eval/stage_c_emoji_more_test_last_emoji/rows.csv [more rows.csv ...]

A VTracer trace blurs the designer's coordinates, so exact-coordinate accuracy calls an
output wrong even when it draws the same picture. This report sorts each output by how
close its rendering is to the clean drawing (shape IoU, colour IoU at 512 px, from
eval_model.py's rows.csv), and also compares it with the trace itself: an output at least
as close to the clean drawing as its own input lost nothing to the cleanup.

  looks right     shape IoU >= 0.97 and colour IoU >= 0.95
  small error     shape IoU >= 0.90, not "looks right"
  real failure    shape IoU < 0.90 (a region missing, misplaced or merged)
  >= trace        shape IoU within 0.005 of the input's (identity row) or better

plus the median anchors and spurious corners, the structure the cleanup is for.
"""
from __future__ import annotations

import csv
import statistics as st
import sys
from collections import defaultdict


def f(r, k):
    v = r.get(k)
    return float(v) if v not in ("", None) else 0.0


def main():
    for path in sys.argv[1:]:
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        trace = {r["pair_id"]: r for r in rows if r["method"] == "identity"}
        by = defaultdict(list)
        for r in rows:
            by[(r["method"], r["source"])].append(r)
        print(f"== {path}")
        print(f"  {'method':21s} {'source':10s} {'n':>4s} {'looks right':>11s} {'small err':>9s} {'failure':>8s} "
              f"{'>= trace':>8s} {'anchors':>8s} {'corners':>8s}")
        for (meth, src), rs in sorted(by.items()):
            if meth not in ("identity", "model", "model+check", "model+samples+check", "inkscape:0.002"):
                continue
            n = len(rs)
            ok = sum(f(r, "iou_vs_clean") >= 0.97 and f(r, "color_iou_vs_clean") >= 0.95 for r in rs)
            fail = sum(f(r, "iou_vs_clean") < 0.90 for r in rs)
            ge = sum(f(r, "iou_vs_clean") >= f(trace[r["pair_id"]], "iou_vs_clean") - 0.005
                     for r in rs if r["pair_id"] in trace)
            print(f"  {meth:21s} {src:10s} {n:4d} {ok / n:11.0%} {(n - ok - fail) / n:9.0%} {fail / n:8.0%} "
                  f"{ge / n:8.0%} {st.median(f(r, 'anchor_ratio') for r in rs):8.2f} "
                  f"{st.median(f(r, 'spurious_corners') for r in rs):8.1f}")


if __name__ == "__main__":
    main()
