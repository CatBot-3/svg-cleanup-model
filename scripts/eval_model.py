"""Score a trained checkpoint on held-out pairs, next to baselines run on exactly the same pairs.

    python scripts/eval_model.py --ckpt runs/stage_a_single_path/best.pt --split test --n 300
    python scripts/eval_model.py --ckpt runs/stage_a_single_path_v2/last.pt --dirs data/tokens/icons \
        --sets material-symbols --tag material     # the exact pairs another run was scored on
    python scripts/eval_model.py --ckpt runs/stage_b_icons/last.pt --dirs data/tokens/icons --sets material-symbols \
        --max-elements 1 --max-src-len 768 --max-tgt-len 512 --tag material   # stage A's pairs, for a stage B model

The pairs come from the checkpoint's own data filter (same sets, element limit
and length caps it trained under), so the baseline numbers here are comparable
with the model's, unlike the Phase 1 baseline table, which covers every icon.
Every output gets the metrics of run_baselines.py, plus:

  finished   the model emitted EOS before the length limit (did not run away)
  exact      the output equals the clean target token for token
  repeat     share of the output's 16-token windows that already appeared earlier in it
  out_len    output length in tokens

It also scores the render-checked model (svgclean.cleanup) as "model+check":
the greedy output if it passes the check against the input, else --fallback,
else the input. With --samples K, "model+samples+check" also draws K sampled
outputs per input and keeps the simplest candidate that passes. Every
candidate's check scores go to candidates.csv, for choosing thresholds on val.

Writes results/eval/<run>_<split>/rows.csv, summary.md and preview.png
(messy input | model output | clean target, anchors drawn).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import random
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.baselines import run_baseline  # noqa: E402
from svgclean.cleanup import Check, check_scores, passes, completed_candidate  # noqa: E402
from svgclean.data import DataFilter, PairDataset, check_layout, collate  # noqa: E402
from svgclean.splits import policy_for
from svgclean.render import compare, prepare  # noqa: E402
from svgclean.doc import n_anchors  # noqa: E402
from svgclean.metrics import evaluate  # noqa: E402
from svgclean.model import COUNT_LIMITS, ModelConfig, Seq2Seq  # noqa: E402
from svgclean.tokenizer import EOS, Vocab, decode  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _score(job):
    out, messy, clean = job
    return evaluate(out, messy, clean)


def _check(job):
    """Check scores of every candidate against the input, and each candidate's IoU with the clean target."""
    cands, messy, clean, size, radius = job
    ref = prepare(messy, size)
    out = []
    for c in cands:
        if c is None or not c.shapes:
            out.append(None)
            continue
        s = check_scores(c, ref, size, radius)
        s["iou_vs_clean"] = compare(c, clean, 512)["iou"]
        s["anchors"] = n_anchors(c)
        out.append(s)
    return out


def repeat_share(t, n: int = 16) -> float:
    """Share of the n-token windows of ``t`` that already appeared earlier in it (loops score high)."""
    t = list(t)
    seen, rep = set(), 0
    for i in range(len(t) - n + 1):
        w = tuple(t[i:i + n])
        rep += w in seen
        seen.add(w)
    return rep / max(1, len(t) - n + 1)


METRICS = ["valid", "finished", "exact", "repeat", "out_len", "iou_vs_input", "iou_vs_clean", "color_iou_vs_clean", "anchor_ratio", "colour_ratio",
           "extrema_covered", "smooth_preserved", "spurious_corners", "primitives_recovered"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--baselines", nargs="*", default=["identity", "oracle", "inkscape:0.002", "rdp_schneider:1.0"],
                    help="method[:setting] from run_baselines.py")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--dirs", nargs="*", default=None, help="token directories instead of the checkpoint's")
    ap.add_argument("--sets", nargs="*", default=None, help="icon/emoji sets instead of the checkpoint's")
    ap.add_argument("--tag", default=None, help="suffix of the output folder")
    ap.add_argument("--max-elements", type=int, default=None, help="element limit instead of the checkpoint's")
    ap.add_argument("--max-src-len", type=int, default=None)
    ap.add_argument("--max-tgt-len", type=int, default=None, help="length caps of the pairs (not of generation)")
    ap.add_argument("--pairs-from", default=None,
                    help="rows.csv of an earlier evaluation: score exactly its pairs (by pair id), e.g. after a "
                         "tokenizer change has moved some pairs across the length caps")
    ap.add_argument("--fallback", default="inkscape:0.002", help="baseline used when the model fails the check")
    ap.add_argument("--check-iou", type=float, default=Check.min_iou)
    ap.add_argument("--check-color-iou", type=float, default=Check.min_color_iou)
    ap.add_argument("--check-thick", type=float, default=Check.max_thick)
    ap.add_argument("--check-radius", type=int, default=Check.radius)
    ap.add_argument("--samples", type=int, default=0, help="sampled candidates per input for the check")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--out", default=None)
    ap.add_argument("--crawl-limit", type=int, default=None,
                    help="decode with the rule against crawling after this many identical tiny steps (off by default)")
    ap.add_argument("--no-count-limits", action="store_true",
                    help="decode without the count head's caps on shapes, contours and length")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg, vocab = ck["config"], Vocab(**ck["vocab"])
    model = Seq2Seq(ModelConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    step = ck["step"]
    del ck
    d = cfg["data"]
    flt = DataFilter(sets=args.sets if args.sets is not None else d.get("sets"), sources=d.get("eval_sources"),
                     max_elements=args.max_elements if args.max_elements is not None else d.get("max_elements"),
                     max_src_len=args.max_src_len or d["max_src_len"], max_tgt_len=args.max_tgt_len or d["max_tgt_len"])
    if args.pairs_from:  # the earlier run's pairs, whatever their length in this layout
        flt = DataFilter(max_src_len=10 ** 6, max_tgt_len=10 ** 6)
    directories = args.dirs or d.get("eval_dirs", d["dirs"])
    policy = policy_for(d, ROOT, directories)
    ds = PairDataset([str(ROOT / x) for x in directories], args.split, flt, split_policy=policy)
    check_layout(ds, vocab)
    if args.pairs_from:
        want = list(dict.fromkeys(r["pair_id"] for r in csv.DictReader(open(args.pairs_from, encoding="utf-8"))))
        where = {str(ds.parts[p]["pair_id"][i]): k for k, (p, i, _, _) in enumerate(ds.index)}
        missing = [w for w in want if w not in where]
        if missing:
            print(f"{len(missing)} of the {len(want)} pairs are not in these token files, e.g. {missing[:3]}")
        idx = [where[w] for w in want if w in where]
    else:
        idx = random.Random(args.seed).sample(range(len(ds)), min(args.n, len(ds)))
    if not idx:
        ap.error(f"No eligible pairs for split {args.split} and the supplied filters")
    items = [ds[i] for i in idx]
    gen_len = d["max_tgt_len"]
    messy = [decode(it["src"], vocab) for it in items]
    clean = [decode(it["tgt"], vocab) for it in items]
    print(f"{cfg.get('name')} step {step}: {len(items)} {args.split} pairs of {len(ds)} matching its filter")

    # model outputs, decoded in length-sorted batches
    t0 = time.time()
    order = sorted((k for k, it in enumerate(items) if len(it["src"]) <= d["max_src_len"]),
                   key=lambda k: len(items[k]["src"]))
    toks = [[] for _ in items]
    for b0 in range(0, len(order), args.batch):
        ks = order[b0:b0 + args.batch]
        b = collate([items[k] for k in ks])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outs = model.generate(b["src"].to(device), b["src_role"].to(device), vocab, max_len=gen_len,
                                  count_limits=None if args.no_count_limits else COUNT_LIMITS,
                                  crawl_limit=args.crawl_limit)
        for k, o in zip(ks, outs):
            toks[k] = o
    gen_s = time.time() - t0
    print(f"decoded in {gen_s:.0f}s ({gen_s / len(items) * 1e3:.0f} ms per drawing)")
    samples = [[] for _ in items]
    if args.samples:
        t0 = time.time()
        gen = torch.Generator(device=device).manual_seed(args.seed)
        K = args.samples
        for b0 in range(0, len(order), max(1, args.batch // K * 2)):
            ks = order[b0:b0 + max(1, args.batch // K * 2)]
            b = collate([items[k] for k in ks])
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outs = model.generate(b["src"].to(device).repeat_interleave(K, 0),
                                      b["src_role"].to(device).repeat_interleave(K, 0), vocab,
                                      max_len=gen_len, temperature=args.temperature, top_p=args.top_p,
                                      generator=gen,
                                      count_limits=None if args.no_count_limits else COUNT_LIMITS,
                                  crawl_limit=args.crawl_limit)
            for j, k in enumerate(ks):
                samples[k] = [completed_candidate(o, vocab) for o in outs[j * K:(j + 1) * K]]
        print(f"sampled {K} per drawing in {time.time() - t0:.0f}s")

    # Keep partial geometry for raw fidelity diagnostics. Only completed outputs enter the check.
    results = {"model": [decode(o, vocab) for o in toks]}
    greedy_candidates = [doc if o and o[-1] == EOS else None for o, doc in zip(toks, results["model"])]
    for k, seq in enumerate(toks):
        if not seq:
            samples[k] = [None] * args.samples
    specs = list(args.baselines) + ([args.fallback] if args.fallback and args.fallback not in args.baselines else [])
    for spec in specs:
        name, _, val = spec.partition(":")
        results[spec] = list(clean) if name == "oracle" else run_baseline(name, float(val) if val else None, messy)

    # render check: greedy alone, and greedy plus samples
    chk = Check(args.check_iou, args.check_color_iou, args.check_thick, radius=args.check_radius)
    fb = results.get(args.fallback) if args.fallback else None
    with Pool(args.workers) as pool:
        # candidates: greedy, samples, fallback, and the clean target (how the check treats a perfect output)
        cscores = pool.map(_check, [([greedy_candidates[k]] + samples[k] + [fb[k] if fb else None, clean[k]],
                                     messy[k], clean[k], chk.size, chk.radius) for k in range(len(items))],
                           chunksize=2)
    picks = {}
    for method, n_c in (("model+check", 1), ("model+samples+check", 1 + args.samples)):
        if method == "model+samples+check" and not args.samples:
            continue
        docs, why = [], []
        for k in range(len(items)):
            cands = [greedy_candidates[k]] + samples[k]
            sc = cscores[k][:n_c]
            ok = [j for j in range(n_c) if sc[j] is not None and passes(sc[j], chk)]
            if ok:
                j = min(ok, key=lambda j: (sc[j]["anchors"], -sc[j]["iou"]))
                docs.append(cands[j]); why.append("model" if j == 0 else "sample")
            elif fb and cscores[k][-2] is not None and passes(cscores[k][-2], chk):
                docs.append(fb[k]); why.append("fallback")
            else:
                docs.append(messy[k]); why.append("input")
        results[method], picks[method] = docs, why

    rows = []
    with Pool(args.workers) as pool:
        for method, outs in results.items():
            scored = pool.map(_score, list(zip(outs, messy, clean)), chunksize=4)
            for k, r in enumerate(scored):
                if r.get("anchors") is not None:
                    r["anchor_ratio"] = r["anchors"] / max(1, n_anchors(clean[k]))
                    r["colour_ratio"] = r["colours"] / max(1, len({s.fill for s in clean[k].shapes}))
                if method == "model":
                    r["in_src_cap"] = int(len(items[k]["src"]) <= d["max_src_len"])
                    r["finished"] = float(bool(toks[k]) and toks[k][-1] == EOS)
                    r["exact"] = float(list(toks[k]) == list(items[k]["tgt"]))
                    r["repeat"], r["out_len"] = repeat_share(toks[k]), float(len(toks[k]))
                if method in picks:
                    pick = picks[method][k]
                    r.update(picked=pick, model_accepted=int(pick in ("model", "sample")),
                             fallback_used=int(pick == "fallback"), input_retained=int(pick == "input"))
                r.update({"method": method, "source": items[k]["source"], "pair_id": items[k]["pair_id"]})
                rows.append(r)

    out = Path(args.out) if args.out else \
        ROOT / "results" / "eval" / f"{cfg.get('name')}_{args.split}{'_' + args.tag if args.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "source", "pair_id", "picked", "in_src_cap"] + METRICS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(out / "candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "source", "candidate", "check_iou", "check_color_iou", "check_thick",
                    "check_thick2", "anchors", "iou_vs_clean"])
        for k in range(len(items)):
            names = ["greedy"] + [f"sample{j}" for j in range(len(samples[k]))] + ["fallback", "oracle"]
            for nm, sc in zip(names, cscores[k]):
                if sc is None:
                    w.writerow([items[k]["pair_id"], items[k]["source"], nm, "", "", "", "", "", 0.0])
                else:
                    w.writerow([items[k]["pair_id"], items[k]["source"], nm, f"{sc['iou']:.4f}",
                                f"{sc['color_iou']:.4f}", f"{sc['thick']:.5f}", f"{sc['thick2']:.5f}", sc["anchors"],
                                f"{sc['iou_vs_clean']:.4f}"])

    def table(rs_by_key, title):
        lines = [f"### {title}", "", "| method | n | " + " | ".join(METRICS) + " |", "|" + "---|" * (len(METRICS) + 2)]
        for key, rs in rs_by_key.items():
            cells = []
            for m in METRICS:
                vals = [r[m] for r in rs if r.get(m) is not None]
                cells.append(f"{np.mean(vals):.3f}" if vals else "")
            lines.append(f"| {key} | {len(rs)} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    by_method = defaultdict(list)
    by_ms = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)
        by_ms[f"{r['method']} / {r['source']}"].append(r)
    pick_lines = [f"* {m}: " + ", ".join(f"{w} {v.count(w)}" for w in ("model", "sample", "fallback", "input")
                                          if v.count(w)) for m, v in picks.items()]
    md = (f"# {cfg.get('name')}, step {step}, {args.split} split, {len(items)} pairs\n\n"
          f"Render check: IoU >= {chk.min_iou}, colour IoU >= {chk.min_color_iou}, thick difference <= "
          f"{chk.max_thick} against the input, fallback {args.fallback}"
          + (f", {args.samples} samples at temperature {args.temperature}" if args.samples else "") + "\n\n"
          + "Empty outputs contribute zero to IoU. Model adoption and fallback rates use all pairs.\n\n"
          + "\n".join(pick_lines) + "\n\n"
          + table(by_method, "All pairs") + "\n\n" + table(dict(sorted(by_ms.items())), "By mess source") + "\n")
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)

    # preview: messy | model | clean for a few pairs
    pp = _load_script("preview_pairs")
    from PIL import Image, ImageDraw
    S, picks = 220, list(range(min(8, len(items))))
    sheet = Image.new("RGB", (3 * S, len(picks) * (S + 14)), "white")
    for row, k in enumerate(picks):
        y = row * (S + 14)
        ImageDraw.Draw(sheet).text((2, y + 1), items[k]["pair_id"], fill=(0, 0, 0))
        outd = results["model"][k]
        for col, (doc, lab) in enumerate([(messy[k], "messy input"), (outd, "model"), (clean[k], "clean target")]):
            if doc is not None and doc.shapes:
                sheet.paste(pp.panel(doc, S, f"{lab}  {n_anchors(doc)}a"), (col * S, y + 14))
    sheet.save(out / "preview.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
