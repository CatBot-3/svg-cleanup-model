"""Regressions for the training and evaluation protocol."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train
from svgclean.archives import open_arrays
from svgclean.cleanup import completed_candidate
from svgclean.data import DataFilter, PairDataset, TokenBudgetSampler, collate
from svgclean.doc import Doc, Shape
from svgclean.metrics import evaluate
from svgclean.model import ModelConfig, Seq2Seq
from svgclean.splits import SplitPolicy, validation_panel
from svgclean.tokenizer import Vocab, encode, roles

V = Vocab(inline_color=True)


def circle(n):
    return Doc([Shape("circle", [], (20.0 + n, 40.0, 6.0), "#112233")])


def archive(folder, split, rows):
    folder.mkdir(exist_ok=True)
    ids, families, values, sources = zip(*rows)
    seqs = [encode(circle(x), V) for x in values]
    off = np.array([0] + list(np.cumsum([len(x) for x in seqs])), np.int64)
    toks = np.array([t for seq in seqs for t in seq], np.int16)
    ro = np.array([r for seq in seqs for r in roles(seq, V)], np.int8)
    np.savez(folder / (split + ".npz"), clean_tok=toks, src_tok=toks, src_off=off, clean_off=off,
             clean_role=ro, src_role=ro, clean_id=ids, clean_family=families, clean_set=["icons"] * len(ids),
             clean_elements=np.ones(len(ids)), pair_clean=np.arange(len(ids)), pair_source=sources,
             pair_id=[k + "#0" for k in ids], layout="inline")


def test_family_and_geometry_grouping_is_transitive(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    archive(old, "train", [("a", "family-a", 1, "synthetic")])
    archive(old, "val", [("alias", "family-b", 1, "synthetic"), ("neighbor", "family-b", 2, "vtracer"),
                         ("unseen", "family-c", 3, "vtracer")])
    archive(new, "test", [("old-val", "family-d", 3, "synthetic"), ("final", "family-e", 4, "vtracer")])
    policy = SplitPolicy([old, new], [new])
    assert policy.eligible["val"] == {"unseen"}
    assert policy.eligible["final"] == {"final"}
    assert not len(PairDataset([new], "test", DataFilter(), split_policy=policy))
    assert PairDataset([new], "final", DataFilter(), split_policy=policy)[0]["pair_id"] == "final#0"
    ds = PairDataset([old], "train", DataFilter())
    clone = pickle.loads(pickle.dumps(ds))
    assert isinstance(clone.parts[0]["src_tok"], np.memmap)
    assert not clone.parts[0]["src_tok"].flags.writeable
    np.testing.assert_array_equal(ds[0]["tgt"], clone[0]["tgt"])
    other = tmp_path / "compressed.npz"
    original = np.asfortranarray(np.arange(12).reshape(3, 4))
    np.savez_compressed(other, x=original)
    np.testing.assert_array_equal(open_arrays(other)["x"], original)


def test_panel_is_pinned_across_training_arms(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for k, d in enumerate([a, b]):
        archive(d, "val", [(str(i), str(i), i, ["vtracer", "synthetic"][i % 2])
                            for i in range(k * 8, (k + 1) * 8)])
    policy = SplitPolicy([a, b])
    cfg = {"train": {"val_pairs": 8, "n_decode": 4}, "data": {"validation_manifest": "panel.json"}}
    ds = PairDataset([a, b], "val", DataFilter(), split_policy=policy)
    other = PairDataset([b, a], "val", DataFilter(), split_policy=policy)
    first = validation_panel(ds, policy, cfg, tmp_path)
    second = validation_panel(other, policy, cfg, tmp_path)
    assert first[2:] == second[2:]
    assert [ds[i]["pair_id"] for i in first[1]] == [other[i]["pair_id"] for i in second[1]]
    assert {ds[i]["source"] for i in first[1]} == {"vtracer", "synthetic"}
    smaller = PairDataset([a], "val", DataFilter(), split_policy=policy)
    with pytest.raises(ValueError):
        validation_panel(smaller, policy, cfg, tmp_path)


def test_sampler_quota_and_next_batch():
    lengths = np.arange(20) + 16
    focus = np.arange(20) >= 17
    s = TokenBudgetSampler(lengths, lengths, 130, seed=23, focus=focus, focus_every=4, seed_draws=True)
    original = list(s)
    assert all(all(focus[i] == (n % 4 == 3) for i, _ in batch) for n, batch in enumerate(original))
    s.set_epoch(0, 3)
    assert list(s) == original[3:]
    s.set_epoch(1)
    assert list(s) != original


def test_weighted_accumulation_matches_combined_batch():
    torch.manual_seed(4)
    c = ModelConfig(vocab_size=V.size, d_model=16, n_heads=2, enc_layers=1, dec_layers=1,
                    d_ff=32, dropout=0.0, count_head=True, copy=True)
    a, b = Seq2Seq(c), Seq2Seq(c)
    b.load_state_dict(a.state_dict())
    items = []
    for count in (1, 2, 4):
        ts = np.array(encode(Doc([circle(i).shapes[0] for i in range(count)]), V))
        rs = np.array(roles(ts, V))
        items.append(dict(src=ts, src_role=rs, tgt=ts, tgt_role=rs, pair_id=str(count), source="synthetic"))
    from collections import defaultdict
    t = {"count_weight": 0.3, "cov_weight": 0.1}
    train.backward_group(a, [collate(items[:1]), collate(items[1:])], torch.device("cpu"), t, False, defaultdict(float))
    loss, _ = train.fwd(b, collate(items), t, False)
    loss.backward()
    for x, y in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(x.grad, y.grad, atol=2e-6, rtol=2e-5)


def test_incomplete_candidates_and_empty_iou():
    ts = encode(circle(2), V)
    assert completed_candidate(ts[:-1], V) is None
    assert completed_candidate(ts, V).shapes
    assert evaluate(None, circle(2), circle(2))["iou_vs_clean"] == 0
    assert evaluate(Doc([]), circle(2), circle(2))["color_iou_vs_clean"] == 0


def test_resume_matches_uninterrupted_weights(tmp_path, monkeypatch):
    d = tmp_path / "tokens"
    archive(d, "train", [(str(i), str(i), i, "identity") for i in range(3)])
    archive(d, "val", [("v", "v", 11, "synthetic")])
    config = tmp_path / "train.toml"
    config.write_text(f"""[data]
dirs = [{json.dumps(str(d))}]
max_src_len = 64
max_tgt_len = 64
online_mess = true
augment_p = 0.7
[tokenizer]
inline_color = true
[model]
d_model = 16
n_heads = 2
enc_layers = 1
dec_layers = 1
d_ff = 32
dropout = 0.15
[train]
max_steps = 3
grad_accum = 2
max_tokens = 22
lr = 0.001
min_lr = 0.0001
warmup = 1
weight_decay = 0.0
num_workers = 0
seed = 13
n_decode = 0
log_every = 1
save_every = 1
eval_every = 2
[train.decoder_aug]
jitter_p = 0.1
""", encoding="utf-8")
    def run(name, resume=False):
        argv = ["train.py", "--config", str(config), "--device", "cpu", "--set", "name=" + str(tmp_path / name)]
        if resume:
            argv += ["--resume", "auto"]
        monkeypatch.setattr(sys, "argv", argv)
        train.main()

    run("full")
    replace = train.os.replace
    class Interrupted(Exception):
        pass
    def after_first_checkpoint(src, dest):
        replace(src, dest)
        if Path(dest).name == "last.pt":
            raise Interrupted()
    with monkeypatch.context() as patch:
        patch.setattr(train.os, "replace", after_first_checkpoint)
        with pytest.raises(Interrupted):
            run("continued")
    first = torch.load(tmp_path / "continued/last.pt", weights_only=True)
    assert (first["step"], first["epoch"], first["next_batch"]) == (1, 0, 2)
    run("continued", resume=True)
    full, resumed = [torch.load(tmp_path / name / "last.pt", weights_only=True) for name in ("full", "continued")]
    assert (full["epoch"], full["next_batch"]) == (resumed["epoch"], resumed["next_batch"])
    for key, value in full["model"].items():
        assert torch.equal(value, resumed["model"][key]), key
