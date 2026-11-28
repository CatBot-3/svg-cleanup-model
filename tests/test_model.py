"""Tests for the tokenizer, data batching and model 1. Model tests need PyTorch (skipped without it)."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from svgclean.canonical import canonicalize  # noqa: E402
from svgclean.corrupt import make_messy  # noqa: E402
from svgclean.doc import from_svg, to_svg  # noqa: E402
from svgclean.normalize import normalize  # noqa: E402
from svgclean.tokenizer import (BOS, CIRCLE, END_PALETTE, EOS, M, PALETTE, PATH, R_CH_B, R_CH_G, R_CH_R, RECT,  # noqa: E402
                                Grammar, TokenizeError, Vocab, decode,
                                encode, roles)
from test_pipeline import FACE, MIXED  # noqa: E402

V = Vocab()


def docs():
    out = []
    for src in (MIXED, FACE):
        c = canonicalize(normalize(src))[0]
        out.append(c)
        out.append(make_messy(c, random.Random(0))[0])
    return out


def test_roundtrip_exact():
    for d in docs():
        t = encode(d, V)
        assert t[0] == BOS and t[1] == PALETTE and t[-1] == EOS
        assert to_svg(decode(t, V, strict=True)) == to_svg(d)
        assert len(roles(t, V)) == len(t)
        assert to_svg(from_svg(to_svg(d))) == to_svg(d)


def test_palette_dedupes_and_references():
    c = canonicalize(normalize(FACE))[0]
    t = encode(c, V)
    n_pal = (t.index(4) - 2) // 3      # END_PALETTE = 4
    assert n_pal == 3                   # yellow, brown, red; brown used twice


def test_grammar_rejects_bad_sequences():
    g = Grammar(V)
    g.step(BOS)
    with pytest.raises(TokenizeError):
        g.step(M)                       # PALETTE must come first
    with pytest.raises(TokenizeError):
        encode(normalize('<svg viewBox="0 0 10 10"><path d="M0 0H90V9H0Z"/></svg>'), V)  # far off grid


def test_random_grammar_walk_always_decodes():
    rng = random.Random(0)
    for _ in range(50):
        g, seq = Grammar(V), []
        while not g.done and len(seq) < 400:
            lo, hi = rng.choice(g.allowed())
            t = rng.randint(lo, hi)
            g.step(t)
            seq.append(t)
        d = decode(seq, V)
        assert to_svg(d).startswith("<svg")


def test_inline_colour_layout():
    """Colours on the shapes: same drawings, no palette header, grammar-complete, colours copied per shape."""
    VI = Vocab(inline_color=True)
    for d in docs():
        t = encode(d, VI)
        assert t[0] == BOS and PALETTE not in t and END_PALETTE not in t and t[-1] == EOS
        assert to_svg(decode(t, VI, strict=True)) == to_svg(d)
        r = roles(t, VI)
        # every shape opener is followed by its own red, green, blue
        for i, tok in enumerate(t):
            if tok in (PATH, CIRCLE, RECT):
                assert r[i + 1:i + 4] == [R_CH_R, R_CH_G, R_CH_B]
    rng = random.Random(1)
    for _ in range(30):
        g, seq = Grammar(VI), []
        while not g.done and len(seq) < 300:
            lo, hi = rng.choice(g.allowed())
            seq.append(rng.randint(lo, hi))
            g.step(seq[-1])
        assert to_svg(decode(seq, VI)).startswith("<svg")
    with pytest.raises(TokenizeError):
        Grammar(VI).step(PALETTE)           # no palette in this layout


def test_token_budget_sampler():
    pytest.importorskip("torch")
    from svgclean.data import TokenBudgetSampler
    rng = np.random.default_rng(0)
    s, t = rng.integers(20, 800, 1000), rng.integers(20, 500, 1000)
    smp = TokenBudgetSampler(s, t, max_tokens=8000, seed=0)
    batches = list(smp)
    assert sorted(i for b in batches for i in b) == list(range(1000))
    for b in batches:
        if len(b) > 1:
            assert len(b) * (max(s[i] for i in b) + max(t[i] for i in b)) <= 8000


def _tiny(copy=False):
    torch = pytest.importorskip("torch")
    from svgclean.model import ModelConfig, Seq2Seq
    torch.manual_seed(0)
    return torch, Seq2Seq(ModelConfig(vocab_size=V.size, d_model=64, n_heads=4, enc_layers=2, dec_layers=2,
                                      d_ff=128, dropout=0.0, copy=copy))


def _batch(torch):
    from svgclean.data import collate
    items = []
    for d in docs()[:2]:
        t = np.array(encode(d, V)); r = np.array(roles(t.tolist(), V))
        items.append({"src": t, "src_role": r, "tgt": t, "tgt_role": r, "pair_id": "x", "source": "s"})
    return collate(items)


@pytest.mark.parametrize("copy", [False, True])
def test_model_forward_and_constrained_generation(copy):
    torch, model = _tiny(copy)
    from svgclean.model import loss_fn
    b = _batch(torch)
    logp = model(b["src"], b["src_role"], b["tgt_in"], b["tgt_role"])
    assert logp.shape == (*b["tgt_in"].shape, V.size)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(logp.shape[:2]), atol=1e-4)  # a distribution
    loss, acc = loss_fn(logp, b["tgt_out"])
    assert torch.isfinite(loss)
    outs = model.generate(b["src"], b["src_role"], V, max_len=80)
    for o in outs:
        roles(o, V)                      # an untrained model still emits a grammatical prefix
        decode(o, V)


def test_sampled_generation_is_grammatical_and_varies():
    torch, model = _tiny(copy=True)
    b = _batch(torch)
    src, srole = b["src"].repeat(4, 1), b["src_role"].repeat(4, 1)
    outs = model.generate(src, srole, V, max_len=60, temperature=1.0, top_p=0.9,
                          generator=torch.Generator().manual_seed(0))
    for o in outs:
        roles(o, V)
        decode(o, V)
    assert len({tuple(o) for o in outs}) > 1


@pytest.mark.parametrize("copy", [False, True])
def test_kv_cache_matches_full_decode(copy):
    torch, model = _tiny(copy)
    model.eval()
    b = _batch(torch)
    src = b["src"][:1]
    mem, keep = model.encode(src, b["src_role"][:1])
    pk = model.pointer_keys(mem)
    tin, trole = b["tgt_in"][:1, :30], b["tgt_role"][:1, :30]
    full = model.head(model.decode(tin, trole, mem, keep), src, keep, pk)
    caches = [dict() for _ in model.dec]
    steps = [model.head(model.decode(tin[:, i:i + 1], trole[:, i:i + 1], mem, keep, caches=caches, pos0=i),
                        src, keep, pk) for i in range(30)]
    inc = torch.cat(steps, dim=1)
    assert torch.allclose(full, inc, atol=1e-4)


def test_copy_head_can_point_at_source_tokens():
    """With the gate fully on copying, all probability lands on tokens present in the source."""
    torch, model = _tiny(copy=True)
    model.eval()
    with torch.no_grad():
        model.gate.bias.fill_(-30.0)
    b = _batch(torch)
    logp = model(b["src"][:1], b["src_role"][:1], b["tgt_in"][:1], b["tgt_role"][:1])
    in_src = torch.zeros(V.size, dtype=torch.bool)
    in_src[b["src"][0]] = True
    assert torch.allclose(logp[0].exp()[:, in_src].sum(-1), torch.ones(logp.shape[1]), atol=1e-4)


@pytest.mark.parametrize("copy", [False, True])
def test_training_steps_reduce_loss(copy):
    torch, model = _tiny(copy)
    from svgclean.model import loss_fn
    b = _batch(torch)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        loss, _ = loss_fn(model(b["src"], b["src_role"], b["tgt_in"], b["tgt_role"]), b["tgt_out"])
        opt.zero_grad(); loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    # Two sequences seen over and over is a memorisation task. The copy model starts lower (pointing
    # uniformly at the input already beats an untrained vocabulary), its gate swings to copying, and
    # memorising then goes slower. On unseen random sequences the order reverses: in a 400-step check
    # the copy model reached 86% token accuracy and the plain one 26%.
    assert loss.item() < (0.9 if copy else 0.5) * first


def test_online_mess_dataset(tmp_path):
    """Synthetic slots get a new messy input on each draw, within the length budget; others stay stored."""
    pytest.importorskip("torch")
    from svgclean.data import DataFilter, OnlineMessDataset, PairDataset

    cleans = [canonicalize(normalize(src))[0] for src in (MIXED, FACE)]
    ct = [encode(c, V) for c in cleans]
    src, psrc, pcl = [], [], []
    for k, c in enumerate(cleans):
        for j in range(3):
            src.append(encode(make_messy(c, random.Random(10 * k + j))[0], V)); psrc.append("synthetic"); pcl.append(k)
        src.append(ct[k]); psrc.append("identity"); pcl.append(k)

    def pack(seqs):
        off = np.zeros(len(seqs) + 1, np.int64)
        off[1:] = np.cumsum([len(x) for x in seqs])
        return np.concatenate([np.asarray(x) for x in seqs]), off

    ctok, coff = pack(ct)
    stok, soff = pack(src)
    np.savez(tmp_path / "train.npz", clean_tok=ctok.astype(np.int16),
             clean_role=pack([roles(x, V) for x in ct])[0].astype(np.int8), clean_off=coff,
             clean_id=np.array(["a", "b"]), clean_set=np.array(["t", "t"]), clean_domain=np.array(["icon"] * 2),
             clean_elements=np.array([len(c.shapes) for c in cleans], np.int16),
             src_tok=stok.astype(np.int16), src_role=pack([roles(x, V) for x in src])[0].astype(np.int8),
             src_off=soff, pair_clean=np.array(pcl, np.int32), pair_id=np.array([str(i) for i in range(len(src))]),
             pair_source=np.array(psrc))
    flt = DataFilter(max_src_len=4096, max_tgt_len=4096)
    stored = PairDataset([str(tmp_path)], "train", flt)
    ds = OnlineMessDataset([str(tmp_path)], "train", flt, V, check_size=96)
    assert len(ds) == len(stored) == 8
    for k in range(len(ds)):
        a, b = ds[k], ds[k]
        if ds.synthetic[k]:
            longest = max(len(src[i]) for i in range(len(src)) if pcl[i] == pcl[k] and psrc[i] == "synthetic")
            assert ds.src_lens[k] == longest
            for it in (a, b):
                assert len(it["src"]) <= ds.src_lens[k]
                roles(it["src"].tolist(), V)            # grammatical
                assert np.array_equal(it["tgt"], stored[k]["tgt"])
        else:
            assert a["fresh"] == 0 and np.array_equal(a["src"], stored[k]["src"])
    fresh = [ds[k] for k in range(len(ds)) if ds.synthetic[k]]
    assert sum(it["fresh"] for it in fresh) >= len(fresh) // 2
    assert any(not np.array_equal(ds[k]["src"], stored[k]["src"]) for k in range(len(ds)) if ds.synthetic[k])

    # rotated and mirrored draws: the target is one of the eight maps of the stored clean drawing,
    # in canonical form, and the input is a valid sequence within its budget
    from svgclean.augment import augment_clean, was_reoriented
    aug = OnlineMessDataset([str(tmp_path)], "train", flt, V, check_size=96, augment_p=1.0)
    names = set()
    for k in range(len(aug)):
        for _ in range(3):
            it = aug[k]
            names.add(it["aug"])
            clean = decode(stored[k]["tgt"].tolist(), V)
            want = to_svg(augment_clean(clean, it["aug"], was_reoriented(clean)))
            assert to_svg(decode(it["tgt"].tolist(), V)) == want
            assert len(it["src"]) <= aug.src_lens[k] and len(it["tgt"]) <= aug.tgt_lens[k]
            roles(it["src"].tolist(), V)
            if it["source"] == "identity":
                assert np.array_equal(it["src"], it["tgt"])
    assert len(names - {"id"}) >= 3
    # repeat lists a directory's pairs several times per epoch
    assert len(PairDataset([str(tmp_path)], "train", flt, repeat=[3])) == 3 * len(stored)


# ---- decoder-side training changes against runaway outputs (svgclean.decoder_aug, count head)

VI = Vocab(inline_color=True)


def _items_inline():
    items = []
    for d in docs():
        t = np.array(encode(d, VI)); r = np.array(roles(t.tolist(), VI))
        items.append({"src": t, "src_role": r, "tgt": t, "tgt_role": r, "pair_id": "x", "source": "s"})
    return items


def test_loop_insertion_is_grammatical_and_masks_the_copies():
    pytest.importorskip("torch")
    from svgclean.decoder_aug import DecoderAug
    aug = DecoderAug(VI, 4096, loop_p=1.0)
    rng = random.Random(0)
    made = 0
    for x in _items_inline():
        t = x["tgt"].tolist()
        spans, seg_spans = aug.loop_spans(t)
        assert spans or seg_spans
        for _ in range(20):
            res = aug.add_loop(t, rng)
            if res is None:
                continue
            seq, keep, cand = res
            roles(seq, VI)                                   # still a valid sequence
            decode(seq, VI, strict=True)
            k = len(seq) - len(t)                            # inserted tokens
            assert (~keep).sum() == k and k > 0
            assert [s for s, kp in zip(seq, keep) if kp] == t  # without the copies: the target
            assert all(c == 0 or c != s for c, s in zip(cand, seq))  # never penalise the true token
            made += 1
    assert made > 0


def test_decoder_aug_batch_keeps_targets_and_jitters_only_values():
    torch = pytest.importorskip("torch")
    from svgclean.data import collate
    from svgclean.decoder_aug import DecoderAug
    items = _items_inline()
    plain = collate(items)
    b = DecoderAug(VI, 4096, jitter_p=0.5)(items)            # no loops: shapes line up with plain
    assert torch.equal(b["tgt_out"], plain["tgt_out"]) and torch.equal(b["tgt_role"], plain["tgt_role"])
    diff = b["tgt_in"] != plain["tgt_in"]
    assert diff.any()
    assert (plain["tgt_role"][diff] >= 2).all()              # only channels and coordinates moved
    assert ((b["tgt_in"] - plain["tgt_in"]).abs()[diff] <= 8).all()
    assert (b["ul_cand"] == 0).all()
    assert torch.equal(plain["counts"][:, 0], torch.tensor([float(np.isin(x["tgt"], (PATH, CIRCLE, RECT)).sum())
                                                             for x in items]))
    lb = DecoderAug(VI, 4096, loop_p=1.0)(items)
    assert lb["n_loops"] > 0 and (lb["ul_cand"] > 0).any()


def test_unlikelihood_term_penalises_the_candidate():
    torch = pytest.importorskip("torch")
    from svgclean.model import loss_fn
    logp = torch.log_softmax(torch.zeros(1, 3, 10), -1)
    tgt = torch.tensor([[1, 2, 3]])
    base, _ = loss_fn(logp, tgt)
    cand = torch.tensor([[0, 5, 0]])
    with_ul, _ = loss_fn(logp, tgt, ul_cand=cand, ul_weight=1.0)
    assert torch.isclose(with_ul - base, -torch.log1p(torch.tensor(-0.1)) / 3)
    sharp = logp.clone(); sharp[0, 1] = torch.log_softmax(torch.tensor([0.] * 5 + [9.] + [0.] * 4), -1)
    worse, _ = loss_fn(sharp, tgt, ul_cand=cand, ul_weight=1.0)
    base2, _ = loss_fn(sharp, tgt)
    assert worse - base2 > with_ul - base                    # more mass on the loop token, more penalty


def test_count_head_caps_generation():
    torch = pytest.importorskip("torch")
    from svgclean.data import collate
    from svgclean.model import ModelConfig, Seq2Seq
    torch.manual_seed(0)
    model = Seq2Seq(ModelConfig(vocab_size=VI.size, d_model=64, n_heads=4, enc_layers=1, dec_layers=1,
                                d_ff=128, dropout=0.0, copy=True, count_head=True))
    b = collate(_items_inline())
    logp, pred = model(b["src"], b["src_role"], b["tgt_in"], b["tgt_role"], return_counts=True)
    assert pred.shape == (len(b["src"]), 3)
    with torch.no_grad():                                    # predict 1 shape, 1 contour, 30 tokens
        model.count[-1].weight.zero_()
        model.count[-1].bias.copy_(torch.log1p(torch.tensor([1.0, 1.0, 30.0])))
    outs = model.generate(b["src"], b["src_role"], VI, max_len=400, count_limits=(1.0, 1.0, 1.0, 0.0))
    for o in outs:
        roles(o, VI)
        assert sum(t in (PATH, CIRCLE, RECT) for t in o) <= 2
        assert sum(t == M for t in o) <= 2 + 1               # the last shape's first contour is always allowed
        assert len(o) <= 31
    free = model.generate(b["src"], b["src_role"], VI, max_len=400, count_limits=None)
    assert max(len(o) for o in free) > 31


# ---- against loops: the crawl rule, shape numbers, coverage loss

def test_crawl_guard_masks_only_a_long_identical_tiny_run():
    from svgclean.model import CrawlGuard
    from svgclean.tokenizer import L as TL, R_STRUCT, R_X, R_Y
    c0 = VI.coord0
    g = CrawlGuard(3)
    g.update(M, R_STRUCT); g.update(c0 + 10, R_X); g.update(c0 + 10, R_Y)      # start (10, 10)
    assert g.forbidden_y() is None
    for k in range(1, 4):                                                    # three steps of (0, +1)
        g.update(TL, R_STRUCT); g.update(c0 + 10, R_X); g.update(c0 + 10 + k, R_Y)
    g.update(TL, R_STRUCT); g.update(c0 + 10, R_X)                           # a 4th is being written
    assert g.forbidden_y() == c0 + 14
    g2 = CrawlGuard(3)                                                       # big steps never count
    g2.update(M, R_STRUCT); g2.update(c0, R_X); g2.update(c0, R_Y)
    for k in range(1, 6):
        g2.update(TL, R_STRUCT); g2.update(c0, R_X); g2.update(c0 + 5 * k, R_Y)
    g2.update(TL, R_STRUCT); g2.update(c0, R_X)
    assert g2.forbidden_y() is None
    g.update(c0 + 20, R_Y); g.update(M, R_STRUCT); g.update(c0, R_X)         # a new contour resets
    assert g.forbidden_y() is None


def test_shape_numbers_match_between_teacher_forcing_and_generation():
    """Incremental decoding with the shape numbers generate() tracks gives the full-prefix result."""
    torch = pytest.importorskip("torch")
    from svgclean.data import collate
    from svgclean.model import ModelConfig, Seq2Seq
    torch.manual_seed(0)
    model = Seq2Seq(ModelConfig(vocab_size=VI.size, d_model=64, n_heads=4, enc_layers=1, dec_layers=1,
                                d_ff=128, dropout=0.0, copy=True, shape_index=True, max_shape_index=8)).eval()
    with torch.no_grad():                                                    # make the embeddings matter
        model.tgt_shape.weight.normal_(0, 1.0)
        model.src_shape.weight.normal_(0, 1.0)
    b = collate(_items_inline()[:1])
    tin, tr = b["tgt_in"][:, :60], b["tgt_role"][:, :60]
    with torch.no_grad():
        mem, keep = model.encode(b["src"], b["src_role"])
        full = model.decode(tin, tr, mem, keep)
        caches, n, steps = [dict() for _ in model.dec], 0, []
        for i in range(tin.shape[1]):
            t = int(tin[0, i])
            n += t in (PATH, CIRCLE, RECT)
            sid = torch.tensor([[max(0, n - 1)]])
            steps.append(model.decode(tin[:, i:i + 1], tr[:, i:i + 1], mem, keep, caches=caches, pos0=i, shape_ids=sid))
    assert torch.allclose(full, torch.cat(steps, 1), atol=1e-4)
    ids = model.shape_ids(torch.tensor([[1, PATH, 20, 21, CIRCLE, 30, PATH]]))
    assert ids.tolist() == [[0, 0, 0, 0, 1, 1, 2]]
    outs = model.generate(b["src"], b["src_role"], VI, max_len=80)
    roles(outs[0], VI)


def test_coverage_loss_is_zero_for_fresh_reading_and_one_for_rereading():
    torch = pytest.importorskip("torch")
    from svgclean.model import coverage_loss
    eye = torch.eye(4)[None]                                                 # step t reads position t
    tgt = torch.ones(1, 4, dtype=torch.long)
    assert coverage_loss(eye, tgt).item() == 0.0
    same = torch.zeros(1, 4, 4); same[..., 0] = 1.0                          # every step reads position 0
    assert abs(coverage_loss(same, tgt).item() - 0.75) < 1e-6                # steps 2..4 re-read: 3 of 4
