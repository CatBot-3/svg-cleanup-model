"""Train model 1 (encoder-decoder transformer) on tokenized pairs.

    python scripts/train.py --config configs/stage_a_single_path.toml --dry-run   # check, no training
    python scripts/train.py --config configs/stage_a_single_path.toml             # train
    python scripts/train.py --config configs/stage_a_single_path.toml --resume runs/stage_a_single_path/last.pt
    python scripts/train.py --config configs/stage_b_icons.toml --resume auto   # last.pt if there is one
    python scripts/train.py --config configs/stage_a_single_path.toml --set name=smoke train.max_steps=20

--dry-run builds the data, the model and the optimizer, then runs forward and
backward on the largest batch the sampler will ever produce (to check memory)
and on a typical one (to estimate speed). It never calls optimizer.step(), so
no weights change, and it decodes two validation inputs with the untrained
model to check that generation produces SVGs that parse.

With data.online_mess = true, synthetic training inputs are regenerated from
their clean targets every time they are drawn (data.OnlineMessDataset); the
dry run then also times the data loader against the GPU.

Training logs to runs/<name>/ (TensorBoard events, log.jsonl) and saves
last.pt every save_every steps and best.pt whenever validation loss improves.
Each evaluation also decodes n_decode validation inputs and scores them with
the same metrics as the baselines (IoU and colour IoU with the clean target,
anchor ratio, validity), so a run can be compared to Inkscape mid-training.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svgclean.data import (DataFilter, OnlineMessDataset, PairDataset, TokenBudgetSampler, check_layout,  # noqa: E402
                           collate)
from svgclean.cleanup import Check, check_scores, passes
from svgclean.render import prepare
from svgclean.splits import atomic_json, policy_for, validation_panel
from svgclean.training import TrainingBatches, legacy_cursor, restore_rng, rng_state, sampling_signature, stage_seed
from svgclean.decoder_aug import make_decoder_aug  # noqa: E402
from svgclean.doc import n_anchors  # noqa: E402
from svgclean.metrics import evaluate  # noqa: E402
from svgclean.model import ModelConfig, Seq2Seq, coverage_loss, loss_fn  # noqa: E402
from svgclean.tokenizer import EOS, PAD, N_ROLES, Vocab, decode  # noqa: E402


def load_config(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def apply_overrides(cfg: dict, items) -> dict:
    """--set section.key=value (value parsed as int, float, true/false, else string)."""
    for it in items or []:
        key, _, raw = it.partition("=")
        *path, leaf = key.split(".")
        d = cfg
        for k in path:
            d = d.setdefault(k, {})
        low = raw.lower()
        if low in ("true", "false"):
            val = low == "true"
        else:
            try:
                val = int(raw)
            except ValueError:
                try:
                    val = float(raw)
                except ValueError:
                    val = raw
        d[leaf] = val
    return cfg


def make_dataset(cfg: dict, split: str, limit=None, vocab=None, policy=None) -> PairDataset:
    """Training data regenerates synthetic mess on the fly when data.online_mess is true;
    validation always uses the stored pairs, so its numbers stay comparable across runs."""
    d = cfg["data"]
    sources = d.get("sources") if split == "train" else d.get("eval_sources")
    flt = DataFilter(sets=d.get("sets"), sources=sources, max_elements=d.get("max_elements"),
                     max_src_len=d["max_src_len"], max_tgt_len=d["max_tgt_len"])
    dirs = [str(ROOT / x) for x in (d["dirs"] if split == "train" else d.get("eval_dirs", d["dirs"]))]
    if split != "train" and policy is None:
        policy = policy_for(d, ROOT)
    if split == "train" and d.get("online_mess", False):
        return OnlineMessDataset(dirs, split, flt, vocab, check_size=d.get("online_check_size", 128),
                                 tries=d.get("online_tries", 3), p_fresh=d.get("online_p_fresh", 1.0),
                                 augment_p=d.get("augment_p", 0.0), repeat=d.get("repeat"),
                                 limit=limit, seed=cfg["train"]["seed"])
    return PairDataset(dirs, split, flt, limit=limit, repeat=d.get("repeat") if split == "train" else None,
                       split_policy=policy)


def lr_at(step: int, t: dict) -> float:
    if step < t["warmup"]:
        return t["lr"] * (step + 1) / t["warmup"]
    p = min(1.0, (step - t["warmup"]) / max(1, t["max_steps"] - t["warmup"]))
    return t["min_lr"] + 0.5 * (t["lr"] - t["min_lr"]) * (1 + math.cos(math.pi * p))


def make_optimizer(model, t: dict):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and "tok." not in n and "role." not in n else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": t["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=t["lr"], betas=(0.9, 0.98), eps=1e-8)


def host_memory_gb():
    """Committed (private) memory of this process and of its DataLoader workers, in GiB.

    On Windows a process can only allocate what fits under the commit limit
    (RAM + page file), and every worker that imports torch commits a lot, so
    this is the number to watch, not the working set.
    """
    try:
        import psutil
    except ImportError:
        return None, None
    def private(p):
        m = p.memory_info()
        return getattr(m, "private", m.rss)
    me = psutil.Process()
    kids = 0
    for c in me.children(recursive=True):
        try:
            kids += private(c)
        except psutil.Error:
            pass
    return private(me) / 2**30, kids / 2**30


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def objectives(model, b, t, amp):
    """Token-normalized terms and the separate per-design count objective."""
    count_weight = t.get("count_weight", 0.1) if model.c.count_head else 0.0
    cov_weight, ul_weight = t.get("cov_weight", 0.0), t.get("ul_weight", 0.0)
    model.keep_att = cov_weight > 0
    try:
        with torch.autocast(device_type=b["src"].device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(b["src"], b["src_role"], b["tgt_in"], b["tgt_role"], return_counts=bool(count_weight))
    finally:
        model.keep_att = False
    logp, pred = out if count_weight else (out, None)
    loss, acc = loss_fn(logp, b["tgt_out"], t.get("label_smoothing", 0.0))
    parts = {"nll": loss.detach()}
    if cov_weight:
        cov = coverage_loss(model.last_att, b["tgt_out"])
        model.last_att = None
        loss = loss + cov_weight * cov
        parts["coverage"] = cov.detach()
    if ul_weight and b.get("ul_cand") is not None:
        mask = b["ul_cand"] != PAD
        probs = logp.gather(-1, b["ul_cand"][..., None]).squeeze(-1).exp()
        penalty = -torch.log1p(-probs.clamp(max=1 - 1e-5))
        ul = ul_weight * (penalty * mask).sum() / (b["tgt_out"] != PAD).sum().clamp(min=1)
        loss = loss + ul
        parts["ul"] = ul.detach()
    count = None
    if pred is not None:
        count = torch.nn.functional.smooth_l1_loss(pred, torch.log1p(b["counts"]))
    return loss, acc, count, parts


def fwd(model, b, t, amp, extra=None):
    token_loss, acc, count, parts = objectives(model, b, t, amp)
    if count is not None:
        token_loss = token_loss + t.get("count_weight", 0.1) * count
        parts["count_loss"] = count.detach()
    if extra is not None:
        extra.update({k: float(v) for k, v in parts.items()})
    return token_loss, acc


def backward_group(model, batches, device, t, amp, sums):
    tokens = [int((b["tgt_out"] != PAD).sum()) for b in batches]
    group_tokens = sum(tokens)
    group_items = sum(len(b["source"]) for b in batches)
    if not group_tokens:
        raise ValueError("An accumulation group has no supervised tokens")
    for batch, nt in zip(batches, tokens):
        b = to_device(batch, device)
        loss, acc, count, parts = objectives(model, b, t, amp)
        items = len(b["source"])
        scaled = loss * (nt / group_tokens)
        if count is not None:
            scaled = scaled + t.get("count_weight", 0.1) * count * (items / group_items)
            sums["count_loss"] += float(count.detach()) * items
        scaled.backward()
        sums["token_loss"] += float(loss.detach()) * nt
        sums["correct"] += float(acc) * nt
        for k, v in parts.items():
            sums[k] += float(v) * nt
        if model.last_copy is not None:
            sums["copy_weight"] += float(model.last_copy) * nt
        sums["tokens"] += nt
        sums["items"] += items
        sums["syn"] += batch["source"].count("synthetic")
        sums["fresh"] += sum(batch["fresh"])
        sums["aug"] += sum(a != "id" for a in batch["aug"])
        sums["loops"] += batch.get("n_loops", 0)
        threshold = t.get("long_vtracer_min_src", 1025)
        lengths = (batch["src"] != PAD).sum(1).tolist()
        sums["long_vtracer"] += sum(s == "vtracer" and n >= threshold for s, n in zip(batch["source"], lengths))


def validation_batches(ds, indices, max_tokens):
    groups = defaultdict(list)
    for k in indices:
        p, i, _, _ = ds.index[k]
        groups[str(ds.parts[p]["pair_source"][i])].append(k)
    batches = []
    for ix in groups.values():
        packed = TokenBudgetSampler(ds.src_lens[ix], ds.tgt_lens[ix], max_tokens, shuffle=False)
        batches.extend([ix[j] for j in batch] for batch in packed)
    return batches


@torch.no_grad()
def validate(model, loader, device, t, amp):
    t = {**t, "ul_weight": 0.0, "count_weight": 0.0, "cov_weight": 0.0, "label_smoothing": 0.0}
    model.eval()
    totals = defaultdict(lambda: np.zeros(3))
    for batch in loader:
        nt = int((batch["tgt_out"] != PAD).sum())
        loss, acc = fwd(model, to_device(batch, device), t, amp)
        row = (float(loss) * nt, float(acc) * nt, nt)
        totals["all"] += row
        totals[batch["source"][0]] += row
    result = {}
    for source, (loss, correct, nt) in totals.items():
        prefix = "val" if source == "all" else "val_" + source
        result.update({prefix + "_loss": float(loss / nt), prefix + "_acc": float(correct / nt), prefix + "_tokens": int(nt)})
    model.train()
    return result


@torch.no_grad()
def decode_eval(model, ds, idx, vocab, device, max_len, amp, batch=12):
    rows = defaultdict(list)
    check = Check()
    for k in range(0, len(idx), batch):
        items = [ds[i] for i in idx[k:k + batch]]
        b = to_device(collate(items), device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            outs = model.generate(b["src"], b["src_role"], vocab, max_len=max_len)
        for it, o in zip(items, outs):
            messy, clean, out = decode(it["src"], vocab), decode(it["tgt"], vocab), decode(o, vocab)
            r = evaluate(out, messy, clean, size=256)
            if r.get("anchors") is not None:
                r["anchor_ratio"] = r["anchors"] / max(1, n_anchors(clean))
            finished = bool(o and o[-1] == EOS)
            accepted = finished and bool(out.shapes) and passes(
                check_scores(out, prepare(messy, check.size), check.size, check.radius), check)
            r.update(finished=float(finished), model_accepted=float(accepted), needs_fallback=float(not accepted))
            rows["all"].append(r)
            rows[it["source"]].append(r)
    model.train()
    keys = ("valid", "finished", "model_accepted", "needs_fallback", "iou_vs_clean", "color_iou_vs_clean",
            "anchor_ratio", "spurious_corners")
    result = {}
    for source, group in rows.items():
        prefix = "decode_" if source == "all" else "decode_" + source + "_"
        result[prefix + "pairs"] = len(group)
        for key in keys:
            values = [r[key] for r in group if r.get(key) is not None]
            result[prefix + key] = float(np.mean(values)) if values else None
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prepare-data", action="store_true", help="prepare and verify evaluation IDs and sampling only")
    ap.add_argument("--resume", default=None, help="checkpoint to continue from, or auto for runs/<name>/last.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. --set train.max_steps=20 name=smoke")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    t = cfg["train"]
    name = cfg.get("name", Path(args.config).stem)
    run = ROOT / "runs" / name
    random.seed(t["seed"]); np.random.seed(t["seed"]); torch.manual_seed(t["seed"])
    device = torch.device(args.device)
    amp = device.type == "cuda" and t.get("bf16", True)
    vocab = Vocab(**cfg.get("tokenizer", {}))

    d = cfg["data"]
    if args.resume == "auto":
        args.resume = str(run / "last.pt") if (run / "last.pt").exists() else None
    ck = torch.load(args.resume, map_location="cpu") if args.resume else None
    if ck is not None and ck["step"] >= t["max_steps"] and not (args.prepare_data or args.dry_run):
        print(f"{name} already reached step {ck['step']}")
        return
    sampler_seed = stage_seed(t) if ck is None else ck.get("sampler_seed", ck["config"]["train"]["seed"])
    policy = policy_for(d, ROOT)
    train_ds = make_dataset(cfg, "train", vocab=vocab)
    val_ds = make_dataset(cfg, "val", policy=policy)
    check_layout(train_ds, vocab)
    check_layout(val_ds, vocab)
    if not len(train_ds):
        raise ValueError("No training pairs match the config")
    val_idx, decode_idx, panels, panel_hash = validation_panel(val_ds, policy, cfg, ROOT)
    cadence = t.get("long_vtracer_every", 0)
    focus = (train_ds.source_mask("vtracer") & (train_ds.src_lens >= t.get("long_vtracer_min_src", 1025))
             if cadence else None)
    sampler = TokenBudgetSampler(train_ds.src_lens, train_ds.tgt_lens, t["max_tokens"], seed=sampler_seed,
                                 focus=focus, focus_every=cadence, seed_draws=True)
    n_batches = len(sampler)
    print(f"[{name}] train pairs {len(train_ds)} ({train_ds.counts}), {n_batches} microbatches per epoch, "
          f"sampler seed {sampler_seed}")
    sources = Counter(str(val_ds.parts[p]["pair_source"][i]) for p, i, _, _ in val_ds.index[val_idx])
    print(f"[{name}] validation {len(val_idx)}/{len(val_ds)} {dict(sources)}, decode {len(decode_idx)}, "
          f"panel {panel_hash[:16]}, reserved final designs {len(policy.eligible['final'])}")
    if focus is not None:
        print(f"[{name}] {int(focus.sum())} long VTracer slots; one dedicated batch in {cadence}")
    if args.prepare_data:
        return

    nw = t.get("num_workers", 2)
    daug = make_decoder_aug(cfg, vocab)
    loader = torch.utils.data.DataLoader(train_ds, batch_sampler=sampler, collate_fn=daug or collate, num_workers=nw,
                                         pin_memory=device.type == "cuda" and t.get("pin_memory", True),
                                         persistent_workers=nw > 0, generator=torch.Generator().manual_seed(sampler_seed))
    val_loader = torch.utils.data.DataLoader(val_ds, batch_sampler=validation_batches(val_ds, val_idx, t["max_tokens"]),
                                             collate_fn=collate, generator=torch.Generator().manual_seed(0))
    mcfg = ModelConfig(vocab_size=vocab.size, n_roles=N_ROLES, **cfg["model"])
    model = Seq2Seq(mcfg).to(device)
    opt = make_optimizer(model, t)
    print(f"[{name}] model {model.n_params() / 1e6:.1f}M params, device {device}, bf16 {amp}")

    if args.dry_run:
        dry_run(model, train_ds, val_ds, sampler, t, vocab, device, amp, n_batches, loader, daug or collate)
        return

    step, epoch, next_batch, best = 0, 0, 0, float("inf")
    accum = t.get("grad_accum", 1)
    if accum < 1:
        raise ValueError("grad_accum must be positive")
    signature = sampling_signature(train_ds, cfg, sampler)
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        if "next_batch" in ck:
            if ck["sampling_signature"] != signature:
                raise ValueError("Training corpus or sampling settings changed since this checkpoint")
            epoch, next_batch = ck["epoch"], ck["next_batch"]
            restore_rng(ck["rng"], device)
        else:
            # Legacy writers saved the epoch even when stopping midway through it.
            if cadence or accum != ck["config"]["train"].get("grad_accum", 1):
                raise ValueError("Use train.init to change sampling or accumulation from a legacy checkpoint")
            epoch, next_batch = legacy_cursor(sampler, step, accum)
            print("Legacy checkpoint: reconstructed data position from step count; old worker RNG was not saved.")
        if ck.get("validation_panel_hash") == panel_hash:
            best = ck["best_val"]
        print(f"resumed from {args.resume} at step {step}, epoch {epoch}, next batch {next_batch}")
    elif t.get("init"):
        # warm start: weights from another run, fresh optimizer and schedule (train.init in the config)
        ck = torch.load(str(ROOT / t["init"]), map_location="cpu")
        theirs, mine = dict(ck["model_config"]), asdict(mcfg)
        addable = {"count_head": False, "shape_index": False, "max_shape_index": 64}   # parts a warm start may add
        for k, v in addable.items():
            theirs.setdefault(k, v)
        if {k: v for k, v in theirs.items() if k not in addable} != {k: v for k, v in mine.items() if k not in addable}:
            sys.exit(f"train.init {t['init']} has model config {ck['model_config']}, this run {mine}")
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if unexpected or any(not k.startswith(("count.", "src_shape.", "tgt_shape.")) for k in missing):
            sys.exit(f"train.init {t['init']}: missing {missing}, unexpected {unexpected}")
        new = f"; new: {sorted({k.split('.')[0] for k in missing})} (fresh weights)" if missing else ""
        print(f"initialised from {t['init']} (its step {ck['step']}); optimizer and schedule start fresh{new}")
    del ck
    run.mkdir(parents=True, exist_ok=True)
    atomic_json(run / "config.json", cfg)
    atomic_json(run / "validation_panel.json", panels)
    from torch.utils.tensorboard import SummaryWriter
    stream = TrainingBatches(loader, sampler, epoch, next_batch)
    sums = defaultdict(float)

    def save(path):
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": stream.epoch,
                    "next_batch": stream.next_batch, "sampler_seed": sampler_seed, "sampling_signature": signature,
                    "rng": rng_state(device), "validation_panel_hash": panel_hash,
                    "best_val": best, "config": cfg, "model_config": asdict(mcfg), "vocab": asdict(vocab)}, tmp)
        os.replace(tmp, path)

    def log_record(rec, prefix):
        for k, v in rec.items():
            if k != "step" and v is not None:
                tb.add_scalar(f"{prefix}/{k}", v, step)
        line = json.dumps(rec)
        logf.write(line + "\n")
        logf.flush()
        print(line, flush=True)

    with SummaryWriter(str(run)) as tb, open(run / "log.jsonl", "a", encoding="utf-8") as logf:
        model.train()
        t0 = time.perf_counter()
        while step < t["max_steps"]:
            batches = [stream.next() for _ in range(accum)]
            backward_group(model, batches, device, t, amp, sums)
            del batches
            lr = lr_at(step, t)
            for g in opt.param_groups:
                g["lr"] = lr
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("clip", 1.0))
            opt.step()
            opt.zero_grad(set_to_none=True)
            sums["grad_norm"] += float(gn)
            sums["steps"] += 1
            step += 1
            if step % t["log_every"] == 0 or step == t["max_steps"]:
                elapsed = time.perf_counter() - t0
                nt, ni = sums["tokens"], sums["items"]
                ram = host_memory_gb()
                record = {"step": step, "loss": sums["token_loss"] / nt, "acc": sums["correct"] / nt, "lr": lr,
                          "grad_norm": sums["grad_norm"] / sums["steps"], "tgt_tok_per_s": nt / elapsed,
                          "target_tokens": int(nt), "items": int(ni), "data_wait": stream.wait / elapsed,
                          "mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0,
                          "ram_gb": ram[0], "workers_ram_gb": ram[1], "fresh": sums["fresh"] / max(1, sums["syn"]),
                          "augmented": sums["aug"] / ni, "long_vtracer_pair_share": sums["long_vtracer"] / ni}
                for k in ("nll", "coverage", "ul", "copy_weight"):
                    if k in sums:
                        record[k] = sums[k] / nt
                if "count_loss" in sums:
                    record["count_loss"] = sums["count_loss"] / ni
                    record["loss"] += t.get("count_weight", 0.1) * record["count_loss"]
                if daug:
                    record["looped"] = sums["loops"] / ni
                log_record(record, "train")
                sums.clear()
                stream.wait = 0.0
                t0 = time.perf_counter()
            # Exclude validation and checkpoint writes from training throughput.
            pause = time.perf_counter()
            if step % t["eval_every"] == 0 or step == t["max_steps"]:
                metrics = validate(model, val_loader, device, t, amp)
                metrics.update(decode_eval(model, val_ds, decode_idx, vocab, device, d["max_tgt_len"], amp))
                log_record({"step": step, **metrics}, "val")
                if metrics["val_loss"] < best:
                    best = metrics["val_loss"]
                    save(run / "best.pt")
            if step % t["save_every"] == 0 or step == t["max_steps"]:
                save(run / "last.pt")
            t0 += time.perf_counter() - pause
    print(f"done: {step} steps, best val loss {best:.4f}")


def dry_run(model, train_ds, val_ds, sampler, t, vocab, device, amp, n_batches, loader=None, train_collate=collate):
    """Memory and speed check plus a generation check. No optimizer step: weights stay as initialized."""
    other_gb = 0.0
    if device.type == "cuda":
        free0, total0 = torch.cuda.mem_get_info()
        other_gb = (total0 - free0 - torch.cuda.memory_reserved()) / 2**30  # display, other apps

    def time_batch(idx, reps=3):
        b = to_device(train_collate([train_ds[i] for i in idx]), device)
        if device.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(reps):
            s = time.time()
            loss, _ = fwd(model, b, t, amp)
            loss.backward()
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - s)
        mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        shape = (len(idx), int(b["src"].shape[1]), int(b["tgt_in"].shape[1]))
        return min(times[1:] or times), mem, shape, loss.item()

    model.train()
    worst = sampler.worst_batch()
    tw, mw, sw, lw = time_batch(worst)
    batches = sampler._batches()
    typical = sorted(batches, key=len)[len(batches) // 2]
    tt, mt, st, lt = time_batch(typical)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if device.type == "cuda" else 0
    # AdamW keeps two fp32 moments per parameter; they only appear at the first real step
    opt_gb = 8 * sum(p.numel() for p in model.parameters()) / 2**30
    peak = mw + opt_gb
    print(f"worst batch   (batch, src, tgt) = {sw}: {tw:.3f}s fwd+bwd, peak memory {mw:.2f} GiB "
          f"+ {opt_gb:.2f} GiB optimizer state = {peak:.2f} of {total_gb:.1f} GiB")
    print(f"typical batch (batch, src, tgt) = {st}: {tt:.3f}s fwd+bwd, peak memory {mt:.2f} GiB")
    print(f"initial loss {lt:.3f} (uniform guess would be {math.log(vocab.size):.3f})")
    accum = t.get("grad_accum", 1)
    per_step = tt * accum * 1.15  # optimizer step and data loading on top
    print(f"estimated {n_batches * tt * 1.15 / 60:.1f} min per epoch, "
          f"{t['max_steps'] * per_step / 3600:.1f} h for max_steps={t['max_steps']} (grad_accum {accum})")
    if device.type == "cuda":
        # what the card must really hold: the allocator's reserved pool, optimizer state, other apps.
        # Past the physical size, Windows spills into shared system memory and steps get ~10x slower.
        need = torch.cuda.max_memory_reserved() / 2**30 + opt_gb + other_gb
        print(f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB + optimizer {opt_gb:.2f} "
              f"+ other apps {other_gb:.2f} = {need:.2f} of {total_gb:.1f} GiB; "
              f"{sum(sw[0:1]) * (sw[1] + sw[2]) / tw / 1e3:.0f}k positions/s on the worst batch")
        if need > 0.85 * total_gb:
            print("WARNING: close to the card's memory; on Windows this spills into system RAM and "
                  "slows training ~10x. Lower train.max_tokens and raise grad_accum instead.")
    # generation check with the untrained model
    items = [val_ds[i] for i in range(min(2, len(val_ds)))]
    b = to_device(collate(items), device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        outs = model.generate(b["src"], b["src_role"], vocab, max_len=64)
    for o in outs:
        d = decode(o, vocab)
        print(f"untrained decode: {len(o)} tokens, parses into {len(d.shapes)} shape(s)")
    if loader is not None:
        # the loader (with on-the-fly mess, the CPU side) must deliver batches faster than the GPU eats them
        nb = min(40, len(loader) - 1)
        if nb < 1:
            print("dry run complete")
            return
        it = iter(loader)
        next(it)  # worker start-up
        s, syn, fresh = time.time(), 0, 0
        for _ in range(nb):
            b = next(it)
            syn += sum(x == "synthetic" for x in b["source"])
            fresh += sum(b["fresh"])
        per = (time.time() - s) / nb
        print(f"data loader: {per:.3f}s per batch with {t.get('num_workers', 2)} workers "
              f"(GPU needs {tt * 1.15:.3f}s per typical batch); {fresh}/{syn} synthetic inputs made on the fly")
        if per > tt:
            print("WARNING: the data loader is slower than the GPU; raise train.num_workers")
    print("dry run complete: no optimizer step was taken")


if __name__ == "__main__":
    main()
