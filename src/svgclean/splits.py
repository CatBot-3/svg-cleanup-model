"""Design-disjoint evaluation splits and reproducible validation panels."""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np

from .archives import open_arrays


def effective_family(row):
    if row.get("split_key"):
        return row["split_key"]
    family = row["family"]
    if row.get("domain", "icon") == "icon" and ":" in family:
        return "material-symbols:" + family.split(":", 1)[1]
    return family


class SplitPolicy:
    """Keep old training examples in train. Exclude colliding held-out families, including
    transitive aliases, rather than assigning previously trained drawings to a new holdout.
    Only test designs in designated fresh directories can enter the final split.
    """

    def __init__(self, dirs, final_dirs=(), manifest=None):
        final_dirs = {Path(d).resolve() for d in final_dirs}
        parents = {}
        first_by_hash = {}
        first_by_id = {}
        records = []
        legacy = None
        self.unknown_families = 0

        def root(key):
            while parents[key] != key:
                parents[key] = parents[parents[key]]
                key = parents[key]
            return key

        def join(first, value, family):
            other = first.setdefault(value, family)
            parents[root(other)] = root(family)

        for d in dict.fromkeys(Path(d).resolve() for d in dirs):
            for split in ("train", "val", "test_designer", "test"):
                file = d / f"{split}.npz"
                if not file.exists():
                    continue
                arrays = open_arrays(file, {"clean_tok", "clean_off", "clean_id", "clean_family"})
                ids, offsets, tokens = arrays["clean_id"], arrays["clean_off"], arrays["clean_tok"]
                families = arrays.get("clean_family")
                if families is None and legacy is None:
                    legacy = {}
                    if manifest and Path(manifest).is_file():
                        with open(manifest, encoding="utf-8") as rows:
                            for line in rows:
                                row = json.loads(line)
                                legacy[row["id"]] = effective_family(row)
                label = "final" if split == "test" and d in final_dirs else split
                for i, cid in enumerate(ids.tolist()):
                    family = str(families[i]) if families is not None else legacy.get(cid)
                    if family is None:
                        self.unknown_families += 1
                        family = "id/" + cid
                    parents.setdefault(family, family)
                    digest = hashlib.blake2b(tokens[offsets[i]:offsets[i + 1]], digest_size=20).digest()
                    join(first_by_hash, digest, family)
                    join(first_by_id, cid, family)
                    records.append((label, cid, family))
        priority = {"train": 0, "val": 1, "test_designer": 2, "test": 3, "final": 4}
        owner = {}
        for label, _, family in records:
            component = root(family)
            owner[component] = min(priority[label], owner.get(component, priority[label]))
        self.eligible = defaultdict(set)
        self.rejected = defaultdict(set)
        for label, cid, family in records:
            target = self.eligible if owner[root(family)] == priority[label] else self.rejected
            target[label].add(cid)
        if final_dirs and (self.unknown_families or not self.eligible["final"]):
            raise ValueError("Cannot reserve a family-disjoint final set. Supply family metadata and fresh test designs.")

    def mask(self, split, clean_ids):
        allowed = self.eligible[split]
        return np.fromiter((cid in allowed for cid in clean_ids.tolist()), bool, count=len(clean_ids))


def policy_for(data, root_dir, extra_dirs=()):
    dirs = list(data["dirs"]) + list(data.get("eval_dirs", ())) + list(data.get("final_dirs", ())) + list(extra_dirs)
    return SplitPolicy([root_dir / d for d in dirs], [root_dir / d for d in data.get("final_dirs", ())],
                       root_dir / "data/raw/manifest.jsonl")


def panel_order(dataset, seed, edges=(512, 1024, 1536)):
    """Round-robin across collection, mess source and source length. Stable across file ordering."""
    groups = defaultdict(list)
    for p, i, src_len, _ in dataset.index:
        z = dataset.parts[p]
        group = (Path(dataset._files[p]).parent.name, str(z["pair_source"][i]), bisect_left(edges, int(src_len)))
        groups[group].append(str(z["pair_id"][i]))
    rng = random.Random(seed)
    active = sorted(groups)
    rng.shuffle(active)
    for pairs in groups.values():
        pairs.sort()
    for group in sorted(groups):
        rng.shuffle(groups[group])
    while active:
        for group in active:
            yield groups[group].pop()
        active = [group for group in active if groups[group]]


def atomic_json(path, value, create_only=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(value, out, ensure_ascii=False, indent=2)
            out.write("\n")
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if create_only:
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def validation_panel(ds, policy, cfg, root_dir):
    from .data import TokenBudgetSampler

    t, data = cfg["train"], cfg["data"]
    where = {str(ds.parts[p]["pair_id"][i]): k for k, (p, i, _, _) in enumerate(ds.index)}
    if not where or len(where) != len(ds):
        raise ValueError("Validation requires a nonempty set of unique pair IDs")
    seed = t.get("validation_seed", 0)
    path = data.get("validation_manifest")
    path = root_dir / path if path else None
    n_decode = t.get("n_decode", 64)
    final_ids = sorted(policy.eligible["final"])
    if path and path.exists():
        pinned = json.loads(path.read_text(encoding="utf-8"))
    else:
        order = list(panel_order(ds, seed))
        n = t.get("val_pairs")
        if n is None:
            # Preserve the evaluation compute budget of older configs. Select the
            # stratified prefix first; length sorting is only for packing that prefix.
            budget = t.get("eval_batches", 50)
            if budget < 1:
                raise ValueError("eval_batches must be positive")
            lo, hi = 1, len(order)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                ix = [where[p] for p in order[:mid]]
                if len(TokenBudgetSampler(ds.src_lens[ix], ds.tgt_lens[ix], t["max_tokens"], shuffle=False)) <= budget:
                    lo = mid
                else:
                    hi = mid - 1
            n = lo
        pinned = {"version": 1, "seed": seed, "validation": order[:n], "decode": order[:n_decode],
                  "final_designs": final_ids}
        if path:
            atomic_json(path, pinned, create_only=True)
            pinned = json.loads(path.read_text(encoding="utf-8"))
    if pinned["version"] != 1 or pinned["seed"] != seed or pinned["final_designs"] != final_ids:
        raise ValueError("The pinned evaluation protocol changed. Use a new manifest for a different experiment.")
    n_val = min(t.get("val_pairs", len(pinned["validation"])), len(ds))
    if n_val < 1 or len(pinned["validation"]) < n_val or len(pinned["decode"]) < min(n_decode, len(ds)):
        raise ValueError("The pinned manifest does not cover the requested validation sample sizes")
    ids = {"validation": pinned["validation"][:n_val], "decode": pinned["decode"][:n_decode]}
    for group in ids.values():
        if len(set(group)) != len(group) or any(k not in where for k in group):
            raise ValueError("Pinned validation pairs are missing, duplicated or overlap another split")
    digest = hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()
    return [where[k] for k in ids["validation"]], [where[k] for k in ids["decode"]], ids, digest
