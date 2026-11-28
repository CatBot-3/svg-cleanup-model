"""Print a training run's evaluations as a table.

    python scripts/show_log.py runs/stage_a_single_path
"""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/stage_a_single_path")
rows = [json.loads(l) for l in open(run / "log.jsonl", encoding="utf-8")]
evals = [r for r in rows if "val_loss" in r]
train = [r for r in rows if "loss" in r and "val_loss" not in r]
print(f"{'step':>6} {'val loss':>9} {'val acc':>8} {'valid':>6} {'finished':>8} {'IoU':>6} "
      f"{'colour IoU':>10} {'anchors/clean':>13} {'spurious':>8}")
for r in evals:
    f = lambda k, fmt: (fmt % r[k]) if r.get(k) is not None else "-"
    print(f"{r['step']:>6} {f('val_loss', '%.3f'):>9} {f('val_acc', '%.3f'):>8} {f('decode_valid', '%.2f'):>6} "
          f"{f('decode_finished', '%.2f'):>8} {f('decode_iou_vs_clean', '%.3f'):>6} "
          f"{f('decode_color_iou_vs_clean', '%.3f'):>10} {f('decode_anchor_ratio', '%.2f'):>13} "
          f"{f('decode_spurious_corners', '%.1f'):>8}")
if train:
    t = train[-1]
    extra = "".join(f", {k} {t[k]:.2f}" for k in ("copy_weight", "fresh", "data_wait", "ram_gb", "workers_ram_gb")
                    if t.get(k) is not None)
    print(f"latest train step {t['step']}: loss {t['loss']:.3f}, acc {t['acc']:.3f}, "
          f"{t['tgt_tok_per_s'] / 1e3:.0f}k target tokens/s, {t['mem_gb']:.2f} GiB{extra}")
