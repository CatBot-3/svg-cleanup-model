# SVG Cleanup Model: research log

> The full working record: setup, every build, training and evaluation command, and every experiment with its numbers, in the order they happened. Paths and commands are relative to the repository root. For an overview start with the [README](../README.md).

A small learned model that cleans up the messy SVG an image vectorizer produces, keeping its appearance, for icons and flat colour emoji, compared against rule-based simplifiers. This repository holds the data side of the plan (weeks 1 to 3: pipeline, canonical targets, mess generators for synthetic, potrace and VTracer mess, metrics, baselines) and model 1 (tokenizer, encoder-decoder transformer with a copy head, training script, stage configs). Stage A, single-path icons, has been trained twice; see Results.

## Setup (Windows, Anaconda)

```powershell
conda create -n svgclean python=3.11 -y
conda activate svgclean                # env lives at F:\Anaconda\envs\svgclean
cd "F:\SVG Cleanup Model"
pip install -r requirements.txt
npm install                            # SVGO, for the SVGO baseline
.\tools\install_inkscape.ps1           # portable Inkscape 1.4.4 -> F:\Inkscape (no admin, sha256 checked)
.\tools\install_training_libs.ps1      # CUDA PyTorch + requirements-train.txt
python -m pytest -q
python scripts/check_gpu.py            # GPU, bf16 and 4-bit sanity check
```

The Inkscape baseline finds Inkscape through `$env:INKSCAPE`, the PATH, `C:\Program Files\Inkscape` or `F:\Inkscape`; without it that baseline is skipped. PyTorch is installed from PyTorch's CUDA 13.0 index because the PyPI wheel for Windows is CPU-only.

## Pipeline

```powershell
python scripts/fetch_icons.py                 # icon and emoji sets -> data/raw (pinned versions, sha512 checked)
python scripts/build_dataset.py --limit 300   # smoke run; drop --limit for the full build

# icons -> data/processed (Material) and data/processed_icons_new (the other icon sets), emoji -> data/processed_emoji
python scripts/build_dataset.py --sets material-symbols carbon
python scripts/build_dataset.py --sets carbon mdi fluent phosphor bootstrap tabler-filled octicons heroicons mingcute `
    --out data/processed_icons_new
python scripts/build_dataset.py --sets twemoji fluent-emoji-flat emojione fxemoji noto --out data/processed_emoji

python scripts/quantization_study.py          # the grid-size open question
python scripts/run_baselines.py --n 300       # icons: fidelity-simplicity table and plot -> results/baselines
python scripts/run_baselines.py --processed data/processed_emoji --out results/baselines_emoji `
    --methods identity oracle rdp_schneider vtracer svgo inkscape --ymetric color_iou_vs_clean
python scripts/preview_pairs.py --processed data/processed_emoji --out results/preview_emoji.png
```

## Model 1: tokenize, check, train

```powershell
python scripts/tokenize_dataset.py --processed data/processed --out data/tokens/icons
python scripts/tokenize_dataset.py --processed data/processed --out data/tokens/material --sets material-symbols
python scripts/tokenize_dataset.py --processed data/processed_icons_new --out data/tokens/icons_new
python scripts/tokenize_dataset.py --processed data/processed_emoji --out data/tokens/emoji

# 3 more potrace traces per training icon (traces_train.jsonl, read by tokenize_dataset.py)
python scripts/add_traces.py --processed data/processed --sets material-symbols --extra 3
python scripts/add_traces.py --processed data/processed_icons_new --extra 3
.\tools\run_stage_b.ps1     # both add_traces runs, re-tokenize, then train stage B (logs in runs\stage_b_icons)
.\tools\run_stage_b.ps1 -TrainOnly   # (re)start training only; resumes from last.pt, retries after a crash
.\tools\eval_stage_b.ps1 -Ckpt last    # Material pairs, Stage B's full scope and Carbon; render check, 8 samples
.\tools\run_stage_b.ps1 -TrainOnly -Config configs\stage_b_icons_aug.toml -Name stage_b_icons_aug
.\tools\eval_stage_b.ps1 -Run stage_b_icons_aug -Ckpt last

# Stage C: more VTracer traces per training emoji, re-tokenize, then train and score
python scripts/add_traces.py --processed data/processed_emoji --tracer vtracer --extra 3
python scripts/tokenize_dataset.py --processed data/processed_emoji --out data/tokens/emoji
.\tools\run_stage_b.ps1 -TrainOnly -Config configs\stage_c_emoji_flat_warm.toml -Name stage_c_emoji_flat_warm
.\tools\eval_stage_c.ps1 -Run stage_c_emoji_flat_warm

python scripts/train.py --config configs/stage_a_single_path.toml --dry-run   # memory, speed; no weight updates
python scripts/train.py --config configs/stage_a_single_path.toml             # start training
tensorboard --logdir runs
python scripts/show_log.py runs/stage_a_single_path_v2                         # evaluations as a table

python scripts/eval_model.py --ckpt runs/stage_a_single_path_v2/last.pt --n 300  # test pairs + baselines
python scripts/eval_model.py --ckpt runs/stage_a_single_path_v2/last.pt --n 300 `
    --dirs data/tokens/icons --sets material-symbols --tag material              # the pairs v1 was scored on
python scripts/eval_model.py --ckpt runs/stage_a_single_path_v2/last.pt --n 300 --samples 8   # + render check

python scripts/clean_svg.py --ckpt runs/stage_a_single_path_v2/last.pt my_icons/ --out results/cleaned
python scripts/inspect_pair.py --ckpt runs/stage_a_single_path_v2/last.pt --dirs data/tokens/icons `
    --pair "material-symbols/rounded/bluetooth_searching-fill#t"                # why one output went wrong
python scripts/loss_by_source.py --ckpt runs/stage_a_single_path_v2/last.pt    # memorising or underfitting?
python scripts/colour_check.py --ckpt runs/stage_c_emoji_flat_inline/last.pt --dirs data/tokens_inline/emoji   # colour errors by cause
python scripts/traced_report.py results/eval/stage_c_emoji_more_test_last_emoji/rows.csv   # traced input judged by rendering
python scripts/split_stats.py                                                   # how many inputs are over the cap
python scripts/eval_split.py --ckpt runs/stage_c_emoji_more/last.pt --tag long_v2 `
    --sets data/tokens_inline/emoji:test data/tokens_inline/emoji:test_designer data/tokens_inline/emoji_more:test
.\tools\build_mmsvg.ps1                                                        # MMSVG illustrations -> data/tokens_inline/mmsvg
.\tools\run_stage_b.ps1 -TrainOnly -Config configs\stage_c_mmsvg.toml -Name stage_c_mmsvg
.\tools\eval_mmsvg.ps1                                                         # stage_c_mmsvg against stage_c_emoji_more
```

**Render check** (`src/svgclean/cleanup.py`). Every model output is rendered and compared with the rendered input, because a model can fail silently: a valid SVG that dropped a contour or filled a hole. An output passes with shape IoU >= 0.93, colour IoU >= 0.95 and a thick difference (disagreeing pixels after a one-pixel erosion, which removes boundary jitter but keeps a missing dot or a filled hole) of at most 0.2% of the input's ink. If the greedy output and the sampled candidates all fail, Inkscape's Simplify cleans the input instead (RDP + Schneider when Inkscape is not installed), and if that fails too the input is returned unchanged. The IoU threshold is lower than the 0.97 used for training pairs because a traced input is itself off: the perfect clean drawing scores only 0.93 to 0.98 against it.

| Config | What it trains | Parameters | Train pairs | Peak GPU memory incl. other apps | Rough time |
|---|---|---|---|---|---|
| `stage_a_single_path` | Single-path Material Symbols (week 4, first run) | 16.8M | 66,966 | 3.8 of 8 GiB | ~1 h for 20k steps |
| `stage_a_single_path_v2` | Single-path icons from all ten icon sets, copy head, fresh mess | 17.1M | 175,803 | 4.3 of 8 GiB | ~1.6 h for 20k steps |
| `stage_b_icons` | All icons incl. multi-element and primitives, copy head, fresh mess, 4 traces per icon | 45.0M | 303,153 | 5.0 of 8 GiB | ~9.5 h for 60k steps |
| `stage_b_icons_aug` | As `stage_b_icons`, plus half the draws rotated or mirrored (dihedral augmentation) | 45.0M | 303,153 | 4.9 of 8 GiB | ~9.5 h for 60k steps |
| `stage_c_emoji_flat_warm` | Icons + emoji (emoji listed 3x), rotations and mirrors, started from `stage_b_icons_aug` | 45.0M | 415,752 | 4.4 of 8 GiB | ~6.6 h for 40k steps (7 data workers) |
| `stage_c_emoji_flat` | Icons + emoji up to 2,048 tokens (probe before week 6) | 44.5M | 118,868 | 3.8 of 8 GiB | ~10 to 30 h for 80k steps |

Times come from the dry run and vary up to 3x with what else is using the GPU. Real runs have taken about twice the dry-run estimate.

**Host memory on Windows.** Each DataLoader worker is a separate process that loads torch and its own copy of the data. Measured on stage B: about 2 GiB of committed memory per worker, plus about 9 GiB for the main process. Windows refuses allocations once total commit reaches RAM + page file, and the first stage B run crashed that way at step 36,200 when other programs grew. The configs therefore use 10 workers, no pinned memory and a checkpoint every 1,000 steps, and `train.py --resume auto` continues from `last.pt`. `ram_gb` and `workers_ram_gb` in the training log show the commit as it goes. Keep `max_tokens` where the configs have it: on Windows, a batch that pushes the card past its 8 GB does not fail, it spills into system RAM and runs about 10x slower; `--dry-run` warns when that is close.

**Token layout** (`src/svgclean/tokenizer.py`): `BOS PALETTE r g b ... END_PALETTE`, then per element `PATH COL_k [EVENODD] M x y L x y C x1 y1 x2 y2 x y ... Z` (or `CIRCLE COL_k cx cy r`, `RECT COL_k x y w h`), then `EOS`. Each drawing lists its own palette, so merging a vectorizer's near-duplicate colours is an explicit step: the clean palette is shorter and several shapes point at one entry. Vocabulary: 13 structure tokens, 64 palette references, 256 channel values, coordinates -32 to 288 (654 tokens). With `[tokenizer] inline_color = true` there is no palette: each element starts with its own colour, `PATH r g b [EVENODD] M ...` (`CIRCLE r g b cx cy r`, `RECT r g b x y w h`), so the model writes a shape's colour right where it copies that shape. Token files record their layout, and training, evaluation and `loss_by_source.py` refuse files in the other layout (`tokenize_dataset.py --inline-color` writes the inline form).

**Model** (`src/svgclean/model.py`): pre-layer-norm encoder-decoder, rotary positions, a role embedding per token (x, y, handle, radius, channel...), tied embeddings. Generation is greedy with a key/value cache and masked by the token grammar, so every output parses.

**Copy head** (`copy = true`). Most coordinates of a clean drawing are already in the messy input. Without a way to copy them, the decoder has to retype every number from the vocabulary, and one wrong digit moves an anchor. With the pointer-generator head it can point at an input position and copy that token, and a learned gate decides per token between copying and generating. On unseen random sequences, a task only copying can solve, a tiny copy model reached 86% token accuracy in 400 steps where the plain one reached 26%.

**Rotations and mirrors** (`data.augment_p`, `src/svgclean/augment.py`). Stage B learned its 34,000 clean training drawings almost perfectly, and fresh mess cannot add new targets. The eight rotations by multiples of 90 degrees and mirrors of the square are the only maps that keep every point on the integer grid and keep horizontal and vertical tangents horizontal and vertical, so they turn each drawing into up to eight valid clean drawings with the designer's construction intact. A transformed drawing is re-canonicalized (mirroring reverses every contour), its traced input is transformed with it, and its synthetic input is made fresh from it. A draw whose transformed form would overrun its length budget stays upright.

**Mix and warm start.** `data.repeat` (one number per directory) lists a small domain's pairs several times per epoch, and `train.init` starts a run from another run's weights with a fresh optimizer and schedule.

**Fresh mess** (`data.online_mess = true`, `OnlineMessDataset`). A stored synthetic pair is one sample of the corruption process, and many epochs over it let the model memorise that particular mess. With fresh mess, every draw of a synthetic pair decodes the clean target, applies a new random recipe and tokenizes the result, so no messy input repeats. Traced pairs stay as stored, because tracing on the fly would be too slow. Batches are planned from lengths that do not exist yet, so a synthetic slot is budgeted at the longest stored copy of the same drawing, and a fresh copy longer than that is drawn again. Validation always uses the stored pairs.

## Results

Stage A, single-path icons, scored on the same 300 Material Symbols test pairs (`results/eval/stage_a_last_test` and `results/eval/stage_a_single_path_v2_test_material`). Empty outputs count as IoU 0.

| Method | Mean IoU with clean | IoU >= 0.99 | IoU < 0.70 | Exact match | Anchors / clean | Extrema covered | Spurious corners |
|---|---|---|---|---|---|---|---|
| Model, first run (`stage_a_single_path`) | 0.783 | 28% | 27% | 13.7% | 1.04 | 0.979 | 4.4 |
| Model, rerun (`stage_a_single_path_v2`) | 0.954 | 61% | 4.7% | 22.3% | 1.00 | 0.979 | 1.6 |
| Inkscape Simplify (0.002) | 0.987 | 61% | 0% | 0% | 0.97 | 0.776 | 7.7 |
| RDP + Schneider (tol 1.0) | 0.984 | 42% | 0% | 0% | 1.02 | 0.581 | 6.6 |

The first run memorized its training icons (training accuracy 0.98, validation 0.90) and retyped every coordinate. The rerun has the copy head, eight more icon sets and fresh mess, at the same model size and step count. It matches Inkscape on near-perfect outputs and keeps the designer's construction (anchors on extremes, few spurious corners), but 4.7% of its outputs still lose part of the drawing, which the rule-based tools never do. On 300 test pairs from all ten icon sets (`results/eval/stage_a_single_path_v2_test`) it scores mean IoU 0.944, with 59% of outputs at IoU 0.99 or above (Inkscape 50%).

Behind the render check (`results/eval/stage_a_single_path_v2_test_material_check`, thresholds chosen on validation):

| Method | Mean IoU with clean | IoU >= 0.99 | IoU < 0.70 | Anchors / clean | Extrema covered | Spurious corners | Model output kept |
|---|---|---|---|---|---|---|---|
| Rerun + check | 0.990 | 70% | 0% | 0.99 | 0.897 | 3.2 | 74% |
| Rerun + 8 samples + check | 0.991 | 73% | 0% | 0.98 | 0.930 | 2.5 | 86% |

The check makes the system safe: nothing falls below Inkscape, and most icons keep the model's construction. Traced (potrace) input is still the weak spot. Its trace never holds the designer's coordinates, so copying cannot help, and a third of those pairs end up with the fallback. Teacher-forced loss says the rerun underfits traced input (coordinate accuracy 0.81 on its own training pairs), while the first run memorised.

### Stage B (all icons, 45M parameters)

`runs/stage_b_icons`, scored with `tools/eval_stage_b.ps1` (`results/eval/stage_b_icons_test_*`). The final checkpoint (step 60,000) is the Stage B model. Step 20,000 has the lower validation loss, but it is worse on every test set: validation loss rose late because the model grew more confident on the tokens it still gets wrong, not because its outputs got worse.

| Model alone, same 300 Material pairs | Stage A rerun | Stage B step 20k | Stage B step 60k | Inkscape |
|---|---|---|---|---|
| Mean IoU with clean | 0.954 | 0.957 | 0.973 | 0.987 |
| IoU < 0.70 | 4.7% | 4.0% | 1.3% | 0% |
| Traced pairs: mean IoU | 0.886 | 0.932 | 0.943 | 0.967 |

Behind the check with 8 samples, Stage B keeps the model's output on 89% of those pairs: mean IoU 0.991, 74% at IoU 0.99 or above (Inkscape 61%), and 1.8 spurious corners (Inkscape 7.7). On 300 Carbon pairs (188 multi-element), 76% reach IoU 0.99 against Inkscape's 50%, and the model alone recovers 54% of the target's circles and rects. By the end of training the model reproduces its own training drawings almost perfectly (99% coordinate accuracy on traced training pairs, 80% on validation), so the next gain comes from more distinct clean drawings, not more parameters.

### Stage B with rotations and mirrors (`stage_b_icons_aug`)

Same model, data and steps as Stage B, with half the training draws rotated or mirrored. Validation loss kept falling (0.162 at its lowest, against Stage B's 0.216 before it rose), and every test set improved:

| Model alone | Stage B | + rotations and mirrors | Inkscape |
|---|---|---|---|
| Material pairs: mean IoU | 0.973 | 0.988 | 0.987 |
| Material pairs: IoU >= 0.99 | 66% | 79% | 61% |
| Material traced pairs: mean IoU | 0.943 | 0.972 | 0.967 |
| Carbon multi-element: IoU < 0.70 | 5.3% | 2.1% | 0% |

Behind the check with 8 samples, 82% of Material outputs reach IoU 0.99 and only 5% fall back to Inkscape; over all ten icon sets 76% reach IoU 0.99, against Inkscape's 49%. This is the icon model to build on.

### Stage C (icons + flat colour emoji, `stage_c_emoji_flat_warm`)

40,000 steps from the augmented Stage B weights (`tools/eval_stage_c.ps1`, `results/eval/stage_c_emoji_flat_warm_test_*`). Icons were not forgotten (Material: model alone 0.988, behind the check 81% near-perfect). Emoji are much weaker:

| 300 emoji test pairs | Shape IoU | Colour IoU | IoU >= 0.99 | Spurious corners |
|---|---|---|---|---|
| Model alone | 0.915 | 0.658 | 61% | 4.7 |
| Model + 8 samples + check | 0.989 | 0.994 | 61% | 17.6 |
| Inkscape | 0.987 | 0.998 | 50% | 23.1 |

Behind the check only 46% of emoji keep the model's output. The main failure is colour. The palette is written before the shapes, ordered by first use in canonical shape order, so the model would have to plan the whole shape order first. Instead it mostly copies the input's palette order, and right colours land on the wrong shapes (24% of multi-colour outputs). The next emoji step is to write colours inline per shape, or to order the palette by colour value, and retrain. VTracer input is also underfitted (coordinate accuracy 0.85 on training pairs, 0.64 on validation).

### Stage C with inline colours (`stage_c_emoji_flat_inline`)

The same run as `stage_c_emoji_flat_warm` (40,000 steps from the augmented Stage B weights, same data, mix and settings), with each shape carrying its own colour (`configs/stage_c_emoji_flat_inline.toml`, token files in `data/tokens_inline`, `tools/run_stage_c_inline.ps1`). Scored with `tools/eval_stage_c.ps1 -SamePairs` on exactly the drawings the palette run was scored on (`results/eval/stage_c_emoji_flat_inline_test_*`).

| Model alone | Palette | Inline | Inkscape |
|---|---|---|---|
| Emoji: shape IoU | 0.915 | 0.927 | 0.987 |
| Emoji: colour IoU | 0.658 | 0.841 | 0.998 |
| Emoji: colour IoU >= 0.95 | 37% | 57% | |
| Emoji on VTracer input: colour IoU | 0.569 | 0.718 | 0.994 |
| Designer set: colour IoU | 0.585 | 0.776 | 0.998 |
| Material: mean IoU | 0.988 | 0.989 | 0.987 |

| Behind the check, 8 samples | Palette | Inline | Inkscape |
|---|---|---|---|
| Emoji: model output kept | 46% | 69% | |
| Emoji: IoU >= 0.99 | 61% | 65% | 50% |
| Emoji: spurious corners | 17.6 | 12.0 | 23.1 |
| Designer set: model output kept | 43% | 66% | |
| Designer set: IoU >= 0.99 | 51% | 50% | 50% |
| Designer set: spurious corners | 17.2 | 12.2 | 24.0 |
| Material: IoU >= 0.99 | 81% | 79% | 61% |

Where the colour errors went (`tools/colour_compare.ps1`, which runs `scripts/colour_check.py` on 120 emoji test drawings with greedy decoding; two colours match when no channel differs by more than the colour IoU's tolerance of 15/255):

| Multi-colour outputs | Palette | Inline |
|---|---|---|
| Right colours, colour IoU >= 0.95 | 36% | 50% |
| Right colours, colour IoU < 0.95 | 31% | 17% |
| Wrong colour set | 33% | 33% |

The inline layout fixed what it was meant to fix. Right colours on the wrong shapes fell by about half; the rest of that row also holds drawings whose shapes are off, since misplaced geometry lowers colour IoU too. The wrong colour set did not change, and almost every such output drops a colour that the input has: a region is left out or painted in a neighbour's colour. That is the geometry weakness again, not a colour one. Teacher-forced coordinate accuracy on VTracer input is where the palette run left it (0.84 on training pairs against 0.85, 0.64 on validation), and on the held-out designer set only 2 of 24 multi-colour VTracer outputs get every colour right. Icons were not forgotten (Material 2 points below the palette run behind the check, 6 of 300 pairs, and level without it). Both models decode at the same speed (58 and 64 s for the 120 drawings), so the inline layout costs nothing at inference. The inline model is the emoji model to build on; what limits it now is fitting long traced emoji, which is the capacity and hierarchical-model question.

### Stage C at 100M, and with more emoji (`stage_c_100m_local`, `stage_c_emoji_more`)

**100M** (`configs/stage_c_100m_local.toml`: width 768, 6 + 6 layers, from scratch, stopped at step 70,000 of 80,000). It fitted its training emoji almost completely (teacher-forced coordinate accuracy on VTracer training pairs 0.95 to 0.99, against 0.81 to 0.88 at 45M) but not unseen ones (0.64 to 0.70 at both sizes). On the emoji test pairs it matched the 45M model (shape IoU 0.922 vs 0.927, colour IoU 0.832 vs 0.841) and decoded 1.3 times slower. Input length costs only 5 to 8 points at either size (`loss_by_source.py --length-bins`), and inputs under 512 tokens are as poor on unseen emoji, so splitting long drawings would not help accuracy either. The limit is the number of distinct designs.

**More emoji** (`tools/build_emoji_more.ps1`, `configs/stage_c_emoji_more.toml`). Noto v1, EmojiOne v1 and OpenMoji (strokes turned into fills by picosvg, `fetch_icons.py`) add 3,780 training emoji (5,180 to 8,960), in their own folders (`data/tokens_inline/emoji_more`) so the earlier test pairs are unchanged. The 45M model was retrained exactly as `stage_c_emoji_flat_inline` with them; `tools/eval_emoji_more.ps1` scores it.

| Model alone | 45M inline | + more emoji |
|---|---|---|
| Emoji test: shape / colour IoU | 0.927 / 0.841 | 0.934 / 0.884 |
| Emoji test, VTracer input: shape / colour | 0.833 / 0.718 | 0.848 / 0.748 |
| Unseen designer (fxemoji): shape / colour | 0.927 / 0.776 | 0.937 / 0.843 |
| Unseen designer: IoU >= 0.99 | 41% | 51% |
| New sets' test emoji: shape / colour | 0.880 / 0.641 | 0.914 / 0.816 |

| Behind the check, 8 samples | 45M inline | + more emoji |
|---|---|---|
| Emoji test: IoU >= 0.99 / sent to Inkscape | 65% / 93 | 67% / 83 |
| Unseen designer: IoU >= 0.99 / sent to Inkscape | 50% / 101 | 55% / 74 |
| Material: IoU >= 0.99 | 79% | 83% |

More designs helped where size did not, most on colour and on the unseen designer, with no forgetting of icons. OpenMoji did not visibly hurt (spurious corners fell), though only a run without it could isolate it. VTracer coordinate accuracy on unseen emoji is still 0.62 to 0.71; the train-to-validation gap narrowed (about 18 to 12 points) only because the larger training set is fitted less tightly. Part of that limit may be the task itself: a trace blurs the designer's coordinates, and token accuracy counts any departure from the designer's file as wrong even when the rendering matches. `stage_c_emoji_more` is now the emoji model to build on.

Windows note: with the extra token files the pickled dataset passed 2 GB, which Windows refuses to send to DataLoader workers (OSError 22). `PairDataset` now pickles file names and each worker loads the arrays itself.

### Judging traced input by rendering, more data, and long drawings

**Render-based scoring for traced input** (`scripts/traced_report.py`). Token accuracy counts any departure from the designer's coordinates as wrong, but a VTracer trace has already blurred them, so an output can draw the same picture and still score badly. The report sorts each output by its rendering against the clean drawing: *looks right* (shape IoU >= 0.97 and colour IoU >= 0.95), *small error*, *failure* (shape IoU < 0.90), and *>= trace* (within 0.005 of the trace's own IoU, or better: the cleanup lost nothing). On `stage_c_emoji_more`'s emoji test pairs with VTracer input, the trace itself looks right 71% of the time (fxemoji 61%), because tracing at a few hundred pixels already misses thin parts. The model alone looks right on 39% and fails on 30%, and is at least as good as its input on 55% (fxemoji 49%, from 31% before the extra emoji). Behind the render check with 8 samples, 74% look right and 100% are at least as good as the trace, because whatever fails the check goes to Inkscape. So on traced input the model is not yet better than a rule-based simplifier on fidelity; the check is what makes it safe.

**MMSVG flat illustrations** (`scripts/fetch_mmsvg.py`, `tools/build_mmsvg.ps1`, own folders `data/processed_mmsvg` and `data/tokens_inline/mmsvg`). MMSVG-Illustration (OmniSVG) is CC BY-NC-SA 4.0, so it is for research and demo only and must not ship in anything commercial. Three of its parquet shards (30,000 drawings) gave 20,000 that the pipeline can take: 7,063 were too long for the 1,536-token target, 734 used gradients, strokes, masks or text, 196 failed to tokenize. After canonicalization 19,644 remain: 15,732 train, 1,973 val, 1,939 test drawings, with 129,416 training pairs (62,922 synthetic, 50,762 VTracer, 15,732 identity). Their clean drawings are longer than emoji (p50 876 tokens, p90 1,361) and their traces much longer (p50 1,915, p90 3,625), so only 76% of training pairs fit the 2,048-token input. Nothing has been trained on them yet.

**Long drawings: the shape-group splitter** (`Cleaner.split` in `src/svgclean/cleanup.py`, `scripts/eval_split.py`, `scripts/split_stats.py`). About one in six emoji test inputs is longer than the model's 2,048-token input (16% of emoji test, 18% of the new sets, 12% of fxemoji), and until now these went straight to Inkscape. The splitter cuts such a drawing into runs of consecutive shapes in drawing order, each short enough for the model, cleans each run behind its own check and fallback, puts the results back in the same order, and checks the joined drawing against the whole input; if that fails, the whole drawing goes to Inkscape as before. Runs are contiguous so stacking and overlaps stay exactly as they were, and a shape is never cut, because its contours and holes must stay together for the fill to stay the same. A single shape longer than the cap becomes a run of its own and goes to the fallback (18 of 3,800 emoji test inputs have one). Most long drawings need 2 runs (90th percentile 3, at most 6).

Tested on 100 long test inputs from each of three sets (300 in all, `results/eval/split_long_v2`):

| Long inputs, 300 | Whole drawing to Inkscape (before) | Split, greedy runs | Split, balanced runs |
|---|---|---|---|
| Shape IoU / IoU >= 0.99 | 0.982 / 34% | 0.983 / 37% | 0.983 / 37% |
| Colour IoU | 0.996 | 0.994 | 0.994 |
| Anchors / clean anchors (median) | 0.78 | 0.92 | 0.94 |
| Spurious corners (median) | 67 | 62 | 60.5 |
| Extrema covered | 0.48 | 0.61 | 0.61 |
| Joined result failed, whole to Inkscape | | 3 | 3 |

Fidelity is unchanged and the construction is closer to the designer's: Inkscape drops too many anchors (0.78 of the clean count) and puts the rest away from curve extrema. Two effects are mixed in this table. Inkscape scales its simplification threshold with the size of what it simplifies, so on a smaller group it is gentler; the 196 drawings where the model passed on no run still moved from 0.86 to 0.93 anchors and 0.48 to 0.53 extrema. The model's own part shows in the 101 drawings where at least one run was the model's (balanced): IoU >= 0.99 51% to 60%, spurious corners 61 to 32, extrema 0.50 to 0.77. Colour IoU drops slightly (at most 0.054 on one drawing), because the check lets colour pass from 0.95. The model cleaned every run of only 18 to 19 drawings and at least one run of 101 to 111, mostly synthetic mess; on traced input it rarely passed. Balanced runs (the same number of runs, longest as short as possible) came out even with greedy runs, which fill each run up to the cap, so greedy stays the default (`balanced=True` turns it on). The splitter does not make the model better on long traced input; it lets the model work on the parts it can do and leaves the rest to Inkscape at a finer scale.

### Stage C with MMSVG illustrations (`stage_c_mmsvg`)

`configs/stage_c_mmsvg.toml`: `stage_c_emoji_more`'s weights, 40,000 more steps on icons, emoji (3x) and the 98,431 MMSVG training pairs that fit 2,048 input tokens (592,535 pairs in all; about 7.2 h on the laptop, with a pause at step 30,000). `tools/eval_mmsvg.ps1` scores it on the same pairs as `stage_c_emoji_more`, and scores both models on 300 MMSVG test pairs. All numbers below are recomputed from the rows files the same way for both models, so a few differ slightly from the earlier table.

| Model alone (greedy) | `stage_c_emoji_more` | `stage_c_mmsvg` |
|---|---|---|
| Emoji test: shape / colour IoU, IoU >= 0.99 | 0.934 / 0.878, 62% | 0.934 / 0.894, 66% |
| Unseen designer (fxemoji): shape / colour, IoU >= 0.99 | 0.937 / 0.838, 51% | 0.914 / 0.880, 54% |
| New emoji sets: shape / colour, IoU >= 0.99 | 0.914 / 0.816, 59% | 0.915 / 0.863, 62% |
| MMSVG test: shape / colour, IoU >= 0.99 | 0.876 / 0.704, 30% | 0.886 / 0.817, 46% |
| Traced input, output never finished (emoji / fxemoji / new sets / MMSVG) | 7 / 14 / 20 / 23 | 13 / 25 / 25 / 34 |

| Behind the check | `stage_c_emoji_more` | `stage_c_mmsvg` |
|---|---|---|
| Emoji test, 8 samples: IoU >= 0.99 / sent to Inkscape | 67% / 83 | 66% / 65 |
| Unseen designer, 8 samples: IoU >= 0.99 / sent to Inkscape | 55% / 74 | 59% / 49 |
| Material, 8 samples: IoU >= 0.99 | 83% | 82% |
| New emoji sets, greedy: IoU >= 0.99 / sent to Inkscape | 61% / 134 | 66% / 118 |
| MMSVG test, greedy: IoU >= 0.99 / sent to Inkscape / spurious corners | 40% / 238 / 32 | 51% / 165 / 18.5 |

On synthetic mess the illustrations helped everywhere: more outputs exact enough to pass, better colour, and on MMSVG the model went from mostly handing work to Inkscape to cleaning 45% itself. No forgetting of icons. On traced input it got worse in one specific way: more outputs never reach their end token within the 1,536-token output, so the model alone scores lower on average shape IoU (fxemoji traced 0.866 to 0.772) while its finished outputs are better. Long traced inputs from MMSVG (half its traces are over 1,900 tokens) seem to have taught it to write long. Behind the check this costs nothing, because an unfinished output never passes; but on traced MMSVG the model alone still fails on 65% and is useful only through the fallback. Next steps that follow: stop decoding a drawing early once it is clearly longer than its input needs, or train with a penalty on length; and measure whether traced input needs its own training weight. `stage_c_mmsvg` is now the model to use behind the check.

### Against runaway outputs: decoder jitter, inserted loops, a count head (`stage_c_mmsvg_fix`)

`stage_c_mmsvg` leaves more traced inputs unfinished (the output reaches 1,536 tokens without EOS). `scripts/probe_unfinished.py` showed two kinds: loops (the same 16-token windows again and again, about two thirds) and one contour that never closes; the clean targets of these drawings are a third of the cap, so the cap is not too small. Three changes, all in `stage_c_mmsvg_fix` (`src/svgclean/decoder_aug.py`, `Seq2Seq.count_head`):

1. jitter: 5% of the decoder input's coordinates and colour channels moved by a few units, targets unchanged, so the model sees prefixes with mistakes;
2. inserted loops: a quarter of the pairs get the previous shape or the last 1 to 4 segments written again; no loss on the copies, the true continuation right after, and an unlikelihood penalty on continuing the loop unless the clean drawing itself continues that way;
3. a count head predicting the output's shapes, contours and length from the encoder, used to cap decoding at 3 x predicted + 8 shapes and contours and 2 x predicted + 128 tokens (`COUNT_LIMITS`, calibrated with `scripts/calibrate_counts.py`: 1.5 x + 3 would have cut 11% of correct traced outputs, these cut 0.7%).

The control `stage_c_mmsvg_ctrl` trains the same 15,000 steps from `stage_c_mmsvg` with none of them (`tools/run_fix_experiment.ps1`, `tools/eval_fix.ps1`).

| Traced input, model alone | `stage_c_mmsvg` | control | fix | fix, no caps |
|---|---|---|---|---|
| Emoji: unfinished / IoU >= 0.99 (89 pairs) | 13 / 51% | 12 / 49% | 9 / 51% | not run |
| fxemoji: unfinished / IoU >= 0.99 (94) | 25 / 18% | 20 / 21% | 19 / 21% | 15 / 22% |
| New emoji sets (78) | 25 / 37% | 18 / 35% | 22 / 36% | 24 / 36% |
| MMSVG (57) | 34 / 9% | 24 / 11% | 28 / 11% | 28 / 11% |
| Mean repeat share of outputs (emoji / fxemoji / new / MMSVG) | not measured | 0.09 / 0.11 / 0.10 / 0.22 | 0.08 / 0.09 / 0.11 / 0.24 | 0.10 / 0.14 / 0.26 (no emoji run) |

Behind the check, control and fix are the same within a few drawings on every set (emoji IoU >= 0.99 66% / 65%, fxemoji 59% / 58%, Material 83% / 83%, new sets 65% / 67%, MMSVG 49% / 49%), and on synthetic mess both match or slightly beat `stage_c_mmsvg`.

**The fix did not work.** Its differences from the control go both ways and are a few drawings in 57 to 94, about the size of the noise. What did reduce unfinished outputs was the extra 15,000 steps both runs had (fxemoji 25 to about 20, new sets 25 to about 20, MMSVG 34 to about 26). The caps change only how soon a runaway output is stopped (MMSVG median output 999 tokens with caps, 1,364 without), which makes decoding faster but rescues nothing, and on fxemoji they cut off 4 outputs that would have finished. A likely reason, seen before training: the inserted loops were easy for the model to leave (the unlikelihood term was near zero from the start), so the loops it makes on its own come from states that a copied span does not reproduce. Penalising its own generated loops (sequence-level unlikelihood) would target them, at the cost of decoding during training. `stage_c_mmsvg_ctrl` is the model to use behind the check; the count head and decoder changes stay in the code, off by default.

### What looping is, and two follow-ups

Re-decoding every unfinished output of `stage_c_mmsvg_ctrl` on the four test sets (88; 14 finished on a re-run) sorted the other 74 into three kinds (`scripts/trace_loops.py`, `scripts/contour_laps.py`): 28 crawl (an open contour whose segments each move the pen one grid unit the same way, e.g. (53,144), (53,145), (53,146), ... for 200 segments, or along x = 257 outside the drawing up to the coordinate limit 288); 24 repeat whole shapes (a clock with two same-coloured hands got 35 identical 42-token hands, each written while the copy pointer read the same input shapes in the same proportions); 13 repeat segments inside one shape; 9 other. While crawling the model copies 2 to 4% of tokens against 10 to 17% in normal shapes: it no longer reads the input.

**A decoding rule against crawling does not work.** Clean test drawings never have more than 13 identical tiny steps in a row, so `CrawlGuard` (`src/svgclean/model.py`) masks the y that would make a 17th. On the same pairs it changed nothing (fxemoji traced: 20 unfinished with and without, MMSVG 24 and 24, new sets 18 and 17; `tools/eval_crawl.ps1`): the model writes one zero or two-unit step, which resets the count, and crawls on. It stays in the code, off (`CRAWL_LIMIT = None`, `eval_model.py --crawl-limit`).

**Prepared, not trained: shape numbers and coverage** (`configs/stage_c_cov.toml` against the control `configs/stage_c_cov_ctrl.toml`, both 15,000 steps from `stage_c_mmsvg_ctrl`, `tools/run_cov_experiment.ps1`). `shape_index` adds an embedding of each token's shape number (1st, 2nd, ...) on the input and output sides, zero at the start, so the decoder can tell how many shapes it has written; `cov_weight` adds the coverage loss of See et al. (2017) on the copy pointer's attention, which charges for re-reading input already read. At the warm start the coverage loss is 0.25 to 0.45 per step, as large as the likelihood, so its weight is 0.1. The dry run estimates 4.5 h for the coverage run and about 3 h for the control.

### Shape numbers and coverage (`stage_c_cov` vs `stage_c_cov_ctrl`)

Both 15,000 steps from `stage_c_mmsvg_ctrl` (`tools/run_cov_experiment.ps1`, `tools/eval_cov.ps1`); `stage_c_cov` adds the shape-number embeddings and the coverage loss (weight 0.1; it fell from about 0.44 to 0.30 per step during training).

| Model alone | `stage_c_mmsvg_ctrl` | control | coverage |
|---|---|---|---|
| Traced unfinished (emoji / fxemoji / new sets / MMSVG) | 12 / 20 / 18 / 24 | 9 / 24 / 16 / 29 | 11 / 21 / 22 / 27 |
| Synthetic unfinished (same sets) | 2 / 0 / 6 / 6 | 1 / 2 / 5 / 8 | 1 / 0 / 3 / 2 |
| New sets, synthetic: shape / colour IoU | 0.966 / 0.935 | 0.975 / 0.946 | 0.989 / 0.979 |
| Behind the check, sent to Inkscape (new sets / MMSVG) | 117 / 158 | 105 / 152 | 87 / 146 |

| Unfinished outputs by kind (all four sets, `scripts/classify_unfinished.py`) | control | coverage |
|---|---|---|
| Repeats whole shapes | 24 | 15 |
| Crawl | 30 | 23 |
| Repeats segments inside one shape | 17 | 26 |
| Other / finished on a re-run | 13 / 10 | 13 / 10 |

Behind the check with 8 samples the two runs are the same within a few drawings (emoji IoU >= 0.99 66% / 65%, fxemoji 59% / 58%, Material 82% / 81%).

The shape numbers did what they were for: whole-shape repeats fell from 24 to 15. But on traced input the loops moved inside a shape (17 to 26 repeating segments), and traced unfinished outputs stayed where they were (78 control, 81 coverage). On synthetic mess the change helped: unfinished 16 to 6, better colour on the new sets, and fewer drawings sent to Inkscape. Training longer alone has stopped helping traced input (`stage_c_mmsvg_ctrl` 74, its continuation 78). On traced input, blocking one kind of loop moves the model into another; the model loses its place in a long traced input, and the loop is only how that shows. `stage_c_cov` is the model to use behind the check (same on traced input, better on synthetic mess).

### More distinct designs (`data/tokens_inline/more`)

`tools/build_more_designs.ps1` (Nov 27, about 2 h) adds 43,120 drawings in their own folders: 39,162 MMSVG illustrations from shards 3 to 8 (40,000 kept of 60,000: 14,179 too long, 1,499 with unsupported features, 363 not tokenizable; 838 more failed the normalize check) and 3,958 colour icons and emoji from seven Iconify sets (table under Data). All are traced with VTracer (59,512 extra traces). Split by design: 34,546 train, 4,313 val, 4,259 test drawings; 284,679 training pairs (138,177 synthetic, 111,956 VTracer, 34,546 identity), 78% of them within 2,048 input tokens. Streamline Emojis mostly did not survive: 705 of 776 use partial opacity, which the pipeline does not handle. The matched experiment uses `configs/stage_c_more.toml` against `configs/stage_c_more_ctrl.toml`, both 20,000 steps from `stage_c_cov` (`tools/run_more_experiment.ps1`).

### Training and evaluation for the more-designs experiment

Run `python scripts/train.py --config configs/stage_c_more.toml --prepare-data` to build the shared evaluation manifest. Both arms validate on the same 512 stored pairs, stratified by collection, corruption source and input length, and greedily decode the same 48. The manifest is created automatically on the first training run. The best checkpoint minimizes NLL per supervised token on these pairs. Training logs include source-specific validation NLL, EOS completion and the fraction of greedy outputs accepted by the production render check. Empty outputs contribute zero to shape and colour IoU.

Both arms start from `stage_c_cov/last.pt` with sampler seed 20261128 and reserve one in four microbatches for VTracer inputs of 1,025 to 2,048 tokens. Run `powershell -NoProfile -ExecutionPolicy Bypass -File tools/run_more_experiment.ps1` to train the control and then the expanded corpus, 20,000 optimizer steps each. New checkpoints record the next consumed microbatch and the RNG state. Token arrays in uncompressed NPZ files are shared read-only by the Windows workers. Gradients and interval logs use supervised token counts, and the optional count-head objective uses the number of drawings.

Historic test sets are development benchmarks. Evaluation groups designs by split family and exact canonical target, including transitive aliases. When an old split crosses a group used for training, its held-out members are excluded. The `final` split uses previously unused designs from `more/test` whose groups occur in no earlier split. Reserve it for the model selected using validation. For separately evaluating inputs above the source cap, use `scripts/eval_split.py` with `data/tokens_inline/more:val` and the same input list for both arms.

## Layout

| Path | What it does |
|---|---|
| `src/svgclean/doc.py` | The normalized representation (`Doc` of shapes and closed contours) and the SVG writer |
| `src/svgclean/normalize.py` | Any SVG to M/L/C/Z on an integer grid, keeping `<circle>` and `<rect>` as primitives |
| `src/svgclean/canonical.py` | One standard form per drawing, with a render check |
| `src/svgclean/corrupt.py` | Synthetic mess, each operation guarded by a render check |
| `src/svgclean/render.py` | Renders, plus the shape and colour comparison every check uses |
| `src/svgclean/trace.py` | Rasterize and trace: potrace for icons, VTracer for colour (mess sources and baselines) |
| `src/svgclean/metrics.py` | Fidelity, complexity, construction quality, validity |
| `src/svgclean/baselines/` | RDP + Schneider, potrace and VTracer re-tracing, SVGO, Inkscape Simplify |
| `src/svgclean/tokenizer.py` | Doc to tokens and back, and the grammar used for roles and constrained decoding |
| `src/svgclean/data.py` | Token datasets (stored or with fresh synthetic mess), length-grouped batches by token budget |
| `src/svgclean/model.py` | Model 1 |
| `src/svgclean/cleanup.py` | Render check and fallback around the model, and the shape-group splitter for long drawings |
| `src/svgclean/augment.py` | Rotations and mirrors of clean drawings (training augmentation) |
| `configs/` | Training stages |
| `scripts/` | Fetch, build, tokenize, train, study, evaluate |
| `tests/` | Unit tests on hand-written SVGs |

## Data

| Set | Version | License | Icons | Why it is here |
|---|---|---|---|---|
| Material Symbols (outlined, rounded, sharp; filled and unfilled) | `@material-symbols/svg-400` 0.48.2 | Apache 2.0 | 23,622 files | The plan's main clean set |
| IBM Carbon (32 px masters) | `@carbon/icons` 11.91.0 | Apache 2.0 | 2,640 | Has real `<circle>` elements and exact arcs; Material Symbols has no primitives at all, so without a second set the model could never learn primitive recovery |
| Material Design Icons | `@mdi/svg` 7.4.47 | Apache 2.0 | 7,447 | A second large single-path set from a different design team |
| Fluent UI System Icons (24 px, filled and regular) | `@fluentui/svg-icons` 1.1.345 | MIT | 4,992 | Microsoft's drawing habits |
| Phosphor (fill and regular) | `@phosphor-icons/core` 2.1.1 | MIT | 3,024 | |
| MingCute (fill and line) | `@iconify-json/mingcute` 1.2.9 | Apache 2.0 | 4,531 | |
| Bootstrap Icons | `bootstrap-icons` 1.13.2 | MIT | 2,078 | |
| Tabler (filled only; the outline set is strokes) | `@tabler/icons` 3.50.0 | MIT | 1,054 | |
| Octicons (24 px) | `@primer/octicons` 19.42.0 | MIT | 366 | |
| Heroicons (24 px solid; outline is strokes) | `heroicons` 2.2.0 | MIT | 324 | |

The eight sets after Carbon were added for stage A v2, because v1 overfit 12,745 Material drawings (train accuracy 0.98, validation 0.90). Icons drawn in `currentColor` are set to black, and single-colour icons are all recoloured black, so colour carries no information in the icon domain.

| Emoji set | Version | License | Kept | Note |
|---|---|---|---|---|
| Twemoji | `@iconify-json/twemoji` 1.2.5 | CC BY 4.0, credit required | 2,442 | Flat colour |
| Fluent Emoji Flat | `@iconify-json/fluent-emoji-flat` 1.2.6 | MIT | 1,891 | Flat colour |
| EmojiOne 2 | `@iconify-json/emojione` 1.2.3 | CC BY 4.0, credit required | 1,466 | Flat colour |
| Noto Emoji | `@iconify-json/noto` 1.2.10 | Apache 2.0 | 1,012 | Only the 26% without gradients, masks or strokes |
| Firefox OS emoji | `@iconify-json/fxemoji` 1.2.2 | Apache 2.0 | 1,030 | Held out entirely (`test_designer` split): a designer never trained on |
| Noto Emoji v1 | `@iconify-json/noto-v1` 1.2.5 | Apache 2.0 | 940 | Added with `emoji_more` |
| EmojiOne v1 | `@iconify-json/emojione-v1` 1.2.3 | CC BY-SA 4.0 | 1,177 | Added with `emoji_more` |
| OpenMoji | `@iconify-json/openmoji` 1.2.31 | CC BY-SA 4.0 | 2,694 | Added with `emoji_more`; strokes turned into fills by picosvg |
| MMSVG-Illustration | OmniSVG on Hugging Face, 3 shards | CC BY-NC-SA 4.0, non-commercial | 19,644 | Flat illustrations, research and demo only |
| MMSVG-Illustration, more (`mmsvg2`) | shards 3 to 8, no drawing repeated from `mmsvg` | CC BY-NC-SA 4.0, non-commercial | 39,162 | Added with `more` (Nov 27) |
| Streamline Color, Flex Color, Plump Color | `@iconify-json/streamline-color`, `-flex-color`, `-plump-color` 1.2.2, "-flat" variants | CC BY 4.0 | 998 / 498 / 499 | Colour icons, traced as illustrations; added with `more` |
| Streamline Ultimate Color | `@iconify-json/streamline-ultimate-color` 1.2.2 | CC BY 4.0 | 981 | Strokes turned into fills by picosvg; added with `more` |
| Streamline Emojis | `@iconify-json/streamline-emojis` 1.2.4 | CC BY 4.0 | 71 | Strokes turned into fills; 705 of 776 use partial opacity, out of scope; added with `more` |
| Marketeq | `@iconify-json/marketeq` 1.2.2 | MIT | 588 | Strokes turned into fills; added with `more` |
| Flat Color Icons | `@iconify-json/flat-color-icons` 1.2.3 | MIT | 323 | Added with `more` |

"Kept" counts emoji after folding skin tones: each emoji keeps its base form and one skin tone, because the other tones differ only in skin colour and would weight people emoji five times over.

Credits, required by CC BY 4.0: Twemoji graphics by Twitter, Inc. and other contributors; EmojiOne 2 graphics by EmojiOne. CC BY-SA 4.0 sets also need credit, and anything built from them shared under the same licence: EmojiOne v1 graphics by EmojiOne; OpenMoji graphics by the OpenMoji project (openmoji.org). MMSVG-Illustration by the OmniSVG authors, CC BY-NC-SA 4.0, non-commercial. Streamline Color, Flex Color, Plump Color, Ultimate Color and Emojis by Streamline (streamlinehq.com), CC BY 4.0. Marketeq icons and Flat Color Icons, MIT. The demo and any released data must show these credits.

Splits hold out whole families. An icon's family is the first token of its name (`battery_1_bar` through `battery_6_bar` share `battery`), and every style and fill variant of an icon lands in the same family, so near-duplicates cannot straddle train and test. The family key is shared across icon sets (`home` from MDI hashes like Material's `home`), because two sets' drawings of the same object are near-duplicates too. The family name is hashed into train / val / test at 80 / 10 / 10. An emoji's family is its name with skin-tone markers removed, shared across sets, so the same emoji drawn by different designers lands in one split.

## Design decisions and why

**Grid and vocabulary.** Coordinates are rounded to a 256 x 256 grid and commands are limited to M, L, C, Z. Quadratics become cubics by exact degree elevation; arcs become one cubic per started 90 degrees, so a full circle is the standard 4 cubics with anchors at its extremes. The grid size is a parameter; `quantization_study.py` measures what each choice costs.

**Explicit closure.** Internally every contour ends with a segment back to its start, so a contour with n segments has exactly n anchors. Rotating the start and reversing the direction become plain list operations; the writer drops the final line because `Z` draws it.

**Canonical form.** Outer contours run clockwise on screen and holes counter-clockwise, since under nonzero fill a hole only cuts out when it winds opposite to its boundary. Each contour starts at its top-most anchor (ties to the left-most), contours inside one element are sorted (always safe: fill depends on the summed winding, not order), and elements move only past elements they commute with (same fill, or disjoint bounding boxes). A drawing that relies on nonzero winding in a way that conflicts with this (two same-direction nested contours) fails the render check and keeps its original directions instead.

**Mess that keeps the picture.** Some corruptions are exact: de Casteljau subdivision, lines written as cubics with handles at one and two thirds of the chord, and chord cuts (a contour split along a chord into two pieces whose shared chord runs in opposite directions, so the winding numbers add back to the original). Others are approximate on purpose: jitter, slightly broken smooth joins, curves replaced by polylines, fragments as separate elements. Every messy copy must keep IoU of at least 0.97 with the clean icon, and potrace copies at least 0.92. For emoji two colour corruptions are added: palette fragmentation (one region split into pieces whose colours differ by a few levels per channel, as colour vectorizers produce) and stacked layers (holes that later shapes cover completely are filled in). Colour copies must also keep a colour IoU of 0.95 (synthetic) or 0.90 (VTracer).

**Colour comparison.** Colour IoU compares pixels at least one pixel away from any colour edge in both renders. Edge pixels are anti-aliased blends whose value changes with sub-pixel shifts: counting them, just rounding a 36-unit emoji onto the grid scored 0.97. A missing or wrongly coloured region still has an interior and still counts, and the mean colour error over all pixels keeps edges in view.

**Metrics.** Construction quality is measured relative to the clean target rather than as an absolute score, because inflections and corners legitimately sit away from extremes. `smooth_preserved` counts a smooth target anchor as kept if the output has no kink near it (an output with no anchor there is smooth by construction), and `spurious_corners` counts kinks the output adds where the target has none.
