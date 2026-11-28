"""Reproducible data order and optimizer-step checkpoints for the training loop."""
import hashlib
import json
import random
import time
from zipfile import ZipFile

import numpy as np
import torch


def stage_seed(train):
    if "sampler_seed" in train:
        return int(train["sampler_seed"])
    if not train.get("init"):
        return train["seed"]
    parent = str(train["init"]).replace("\\", "/")
    salt = int.from_bytes(hashlib.sha256(parent.encode()).digest()[:4], "little")
    return train["seed"] ^ salt


def sampling_signature(ds, cfg, sampler):
    archives = []
    for path in ds._files:
        with ZipFile(path) as z:
            archives.append([(i.filename, i.CRC, i.file_size) for i in z.infolist()])
    data = {k: v for k, v in cfg["data"].items()
            if k not in {"dirs", "eval_dirs", "final_dirs", "validation_manifest", "eval_sources"}}
    train = cfg["train"]
    settings = (archives, data, sampler.seed, sampler.max_tokens, sampler.focus_every, train.get("long_vtracer_min_src"),
                train.get("grad_accum", 1), train.get("decoder_aug"), train["seed"])
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


class TrainingBatches:
    """Cursor advances only when the trainer consumes a batch, including across epoch boundaries."""

    def __init__(self, loader, sampler, epoch=0, next_batch=0):
        self.loader, self.sampler = loader, sampler
        self.epoch, self.next_batch = epoch, next_batch
        self.iterator = None
        self.wait = 0.0

    def next(self):
        start = time.perf_counter()
        while True:
            if self.iterator is None:
                self.sampler.set_epoch(self.epoch, self.next_batch)
                total = len(self.sampler._batches())
                if not total or not 0 <= self.next_batch <= total:
                    raise ValueError(f"Invalid data cursor {self.next_batch} for {total} batches")
                self.iterator = iter(self.loader)
            try:
                batch = next(self.iterator)
            except StopIteration:
                self.epoch += 1
                self.next_batch = 0
                self.iterator = None
                continue
            self.next_batch += 1
            self.wait += time.perf_counter() - start
            return batch


def legacy_cursor(sampler, step, accum):
    """Old checkpoints only recorded the step. Reconstruct the uninterrupted sampler position."""
    epoch, remaining = 0, step * accum
    while True:
        sampler.set_epoch(epoch)
        size = len(sampler)
        if not size:
            raise ValueError("No training batches")
        if remaining < size:
            return epoch, remaining
        epoch += 1
        remaining -= size


def rng_state(device):
    name, keys, pos, gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (name, keys.tolist(), pos, gauss, cached),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, pos, gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, np.uint32), pos, gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)
