"""Check a config's warm start without training: load train.init into the config's model, run the
training loss on a few real training batches (with the config's collate), print each loss term.

    python scripts/check_init.py --config configs/stage_c_mmsvg_fix.toml

No optimizer exists here, so no weights change and nothing is saved.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from train import fwd, load_config, make_dataset, to_device  # noqa: E402
from svgclean.data import TokenBudgetSampler, collate  # noqa: E402
from svgclean.decoder_aug import make_decoder_aug  # noqa: E402
from svgclean.model import ModelConfig, Seq2Seq  # noqa: E402
from svgclean.tokenizer import N_ROLES, Vocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batches", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config(args.config)
    t = cfg["train"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocab(**cfg.get("tokenizer", {}))
    model = Seq2Seq(ModelConfig(vocab_size=vocab.size, n_roles=N_ROLES, **cfg["model"])).to(dev)
    ck = torch.load(str(ROOT / t["init"]), map_location=dev)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print(f"init {t['init']} step {ck['step']}: missing {missing}, unexpected {unexpected}")
    ds = make_dataset(cfg, "train", limit=4000, vocab=vocab)
    smp = TokenBudgetSampler(ds.src_lens, ds.tgt_lens, t["max_tokens"], shuffle=True, seed=1)
    daug = make_decoder_aug(cfg, vocab)
    model.eval()                                   # no dropout, so the two passes below differ only in the loss terms
    for i, idx in enumerate(list(smp)[:args.batches]):
        b = to_device((daug or collate)([ds[j] for j in idx]), dev)
        extra = {}
        with torch.no_grad():
            loss, acc = fwd(model, b, t, True, extra)
        plain = {**t, "ul_weight": 0.0, "count_weight": 0.0, "cov_weight": 0.0}
        with torch.no_grad():
            nll, _ = fwd(model, b, plain, True)
        print(f"batch {i}: {len(idx)} pairs, loops {b.get('n_loops', 0)}, total {loss.item():.3f}, "
              f"likelihood {nll.item():.3f}, acc {acc.item():.3f}, {extra}")
        if model.c.count_head:
            with torch.no_grad():
                mem, keep = model.encode(b["src"], b["src_role"])
                pred = torch.expm1(model.predict_counts(mem, keep))[:3].tolist()
            print(f"   counts true {b['counts'][:3].tolist()}  predicted (untrained head) {[[round(v) for v in p] for p in pred]}")


if __name__ == "__main__":
    main()
