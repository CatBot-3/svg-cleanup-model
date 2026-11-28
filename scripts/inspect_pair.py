"""Look inside one pair: what the model did, where it went wrong, and whether sampling recovers it.

    python scripts/inspect_pair.py --ckpt runs/stage_a_single_path_v2/last.pt \
        --pair material-symbols/rounded/bluetooth_searching-fill#t --dirs data/tokens/icons

Prints, for the messy input, the model's greedy output and the clean target:
  * each contour's anchors, direction (cw / ccw on screen) and nesting depth;
    under nonzero fill a hole must run opposite to the contour around it, so a
    hole drawn the wrong way is filled in;
  * teacher-forced errors on the clean target (would the model pick the right
    token if every earlier token were right?) and the copy gate on them;
  * the first step where greedy decoding leaves the clean target: the token it
    chose, the token it should have chosen, both probabilities and the gate;
  * --samples sampled outputs scored against input and clean, as the render
    check would see them.
Writes results/inspect/<pair>.png: messy | greedy | best sample | clean.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from svgclean.data import DataFilter, PairDataset, check_layout, collate  # noqa: E402
from svgclean.doc import n_anchors  # noqa: E402
from svgclean.geometry import contour_depths, contour_poly, signed_area  # noqa: E402
from svgclean.model import ModelConfig, Seq2Seq  # noqa: E402
from svgclean.render import compare  # noqa: E402
from svgclean.tokenizer import ROLE_NAMES, Vocab, decode  # noqa: E402


def contours(doc, label):
    print(f"  {label}: {len(doc.shapes)} element(s), {n_anchors(doc)} anchors")
    for si, sh in enumerate(doc.shapes):
        if sh.kind != "path":
            print(f"    element {si}: {sh.kind} {sh.params}")
            continue
        polys = [contour_poly(c) for c in sh.contours]
        depths = contour_depths(sh.contours, polys)
        for ci, (c, p, dep) in enumerate(zip(sh.contours, polys, depths)):
            a = signed_area(p)
            x0, y0 = p.min(0)
            x1, y1 = p.max(0)
            want = "cw" if dep % 2 == 0 else "ccw"
            got = "cw" if a > 0 else "ccw"
            flag = "" if want == got else "   <-- wrong direction for its depth"
            print(f"    contour {ci}: {len(c.segs):3d} anchors, {got:3s}, depth {dep}, "
                  f"bbox ({x0:.0f},{y0:.0f})-({x1:.0f},{y1:.0f}), area {abs(a):7.0f}{flag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pair", required=True, help="pair id, e.g. material-symbols/rounded/mail#t")
    ap.add_argument("--split", default="test")
    ap.add_argument("--dirs", nargs="*", default=None)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    cfg, vocab = ck["config"], Vocab(**ck["vocab"])
    model = Seq2Seq(ModelConfig(**ck["model_config"])).to(device).eval()
    model.load_state_dict(ck["model"])
    d = cfg["data"]
    ds = PairDataset([str(ROOT / x) for x in (args.dirs or d["dirs"])], args.split,
                     DataFilter(max_src_len=10 ** 6, max_tgt_len=10 ** 6))
    check_layout(ds, vocab)
    ids = {str(ds.parts[p]["pair_id"][i]): n for n, (p, i, _, _) in enumerate(ds.index)}
    if args.pair not in ids:
        sys.exit(f"{args.pair} is not in the {args.split} split of {args.dirs or d['dirs']}")
    k = ids[args.pair]
    it = ds[k]
    messy, clean = decode(it["src"], vocab), decode(it["tgt"], vocab)
    b = {x: v.to(device) if torch.is_tensor(v) else v for x, v in collate([it]).items()}
    print(f"{args.pair}: source {it['source']}, input {len(it['src'])} tokens, target {len(it['tgt'])} tokens "
          f"(training caps {d['max_src_len']} / {d['max_tgt_len']})")
    f = compare(messy, clean, 512)
    print(f"input vs clean: IoU {f['iou']:.3f}  (the mess itself already changed this much of the picture)")

    with torch.no_grad():
        greedy = model.generate(b["src"], b["src_role"], vocab, max_len=d["max_tgt_len"])[0]
    out = decode(greedy, vocab)
    print("\ncontours")
    contours(messy, "messy input")
    contours(out, "model, greedy")
    contours(clean, "clean target")

    # teacher forcing on the clean target
    with torch.no_grad():
        mem, keep = model.encode(b["src"], b["src_role"])
        h = model.decode(b["tgt_in"], b["tgt_role"], mem, keep)
        logp = model.head(h, b["src"], keep, model.pointer_keys(mem))[0]
        gate = torch.sigmoid(-model.gate(h.float()))[0, :, 0] if model.c.copy else None
    tgt = b["tgt_out"][0]
    pred = logp.argmax(-1)
    wrong = (pred != tgt).nonzero().flatten().tolist()
    roles = it["tgt_role"][1:]
    print(f"\nteacher-forced on the clean target: {len(wrong)} of {len(tgt)} tokens wrong, "
          f"mean NLL {(-logp.gather(-1, tgt[:, None])).mean().item():.3f}")
    for j in wrong[:8]:
        g = f", copy weight {gate[j].item():.2f}" if gate is not None else ""
        print(f"    pos {j + 1:4d} ({ROLE_NAMES[roles[j]]}): wanted {vocab.name(int(tgt[j]))} "
              f"p={logp[j, tgt[j]].exp().item():.2f}, picked {vocab.name(int(pred[j]))} "
              f"p={logp[j, pred[j]].exp().item():.2f}{g}")

    # first divergence of free-running greedy decoding
    full = list(it["tgt"])
    j = next((i for i in range(min(len(full), len(greedy))) if full[i] != greedy[i]), None)
    if j is None:
        print("\ngreedy output equals the target" if len(full) == len(greedy) else "\ngreedy is a prefix/extension")
    else:
        ctx = " ".join(vocab.name(t) for t in greedy[max(0, j - 12):j])
        prefix = torch.tensor([greedy[:j]], device=device)
        from svgclean.tokenizer import roles as roles_of
        pr = torch.tensor([roles_of(greedy[:j], vocab)], device=device)
        with torch.no_grad():
            hh = model.decode(prefix, pr, mem, keep)
            lp = model.head(hh, b["src"], keep, model.pointer_keys(mem))[0, -1]
            gg = torch.sigmoid(-model.gate(hh.float()))[0, -1, 0].item() if model.c.copy else float("nan")
        top = lp.exp().topk(5)
        print(f"\ngreedy leaves the target at token {j} of {len(full)} (role {ROLE_NAMES[roles_of(full[:j + 1], vocab)[-1]]}), "
              f"after: ... {ctx}")
        print(f"    wanted {vocab.name(full[j])} p={lp[full[j]].exp().item():.3f}, chose {vocab.name(greedy[j])} "
              f"p={lp[greedy[j]].exp().item():.3f}, copy weight {gg:.2f}")
        print("    top 5: " + ", ".join(f"{vocab.name(int(t))} {p:.3f}" for p, t in zip(top.values.tolist(),
                                                                                    top.indices.tolist())))
        src_vals = set(int(t) for t in it["src"])
        print(f"    wanted token present in the input: {full[j] in src_vals}; chosen token present: {greedy[j] in src_vals}")
    print(f"greedy output: {len(greedy)} tokens, finished {greedy[-1] == 2}")

    # sampled candidates, scored as the render check would see them
    best, best_doc = None, None
    if args.samples:
        gen = torch.Generator(device=device).manual_seed(0)
        rows = []
        src = b["src"].repeat(args.samples, 1)
        srole = b["src_role"].repeat(args.samples, 1)
        with torch.no_grad():
            outs = model.generate(src, srole, vocab, max_len=d["max_tgt_len"], temperature=args.temperature,
                                  top_p=args.top_p, generator=gen)
        for o in [greedy] + outs:
            dd = decode(o, vocab)
            if not dd.shapes:
                rows.append((0.0, 0.0, 0, dd))
                continue
            rows.append((compare(dd, messy, 512)["iou"], compare(dd, clean, 512)["iou"], n_anchors(dd), dd))
        print(f"\n{args.samples} samples at temperature {args.temperature}, top-p {args.top_p} (first row: greedy)")
        print("    IoU vs input  IoU vs clean  anchors")
        for r in rows:
            print(f"    {r[0]:11.3f}  {r[1]:12.3f}  {r[2]:7d}")
        ok = [r for r in rows[1:] if r[0] >= 0.97]
        print(f"    {len(ok)} of {args.samples} samples pass IoU >= 0.97 against the input")
        if ok:
            best = max(ok, key=lambda r: r[0])
            best_doc = best[3]

    from PIL import Image
    import preview_pairs as pp
    S = 260
    panels = [(messy, "messy input"), (out, "model greedy"), (best_doc, "best sample"), (clean, "clean target")]
    sheet = Image.new("RGB", (S * len(panels), S), "white")
    for col, (doc, lab) in enumerate(panels):
        if doc is not None and doc.shapes:
            sheet.paste(pp.panel(doc, S, f"{lab}  {n_anchors(doc)}a"), (col * S, 0))
    dst = ROOT / "results" / "inspect" / (re.sub(r"[^A-Za-z0-9_.-]+", "_", args.pair) + ".png")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dst)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
