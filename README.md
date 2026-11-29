# SVG Cleanup Model

A Transformer, trained from scratch, that turns the messy SVG an image vectorizer produces into a simpler, editable SVG that renders the same.

**Try it in your browser:** [catbot-3.com/pages/tools/svg-cleanup](https://catbot-3.com/pages/tools/svg-cleanup/). The model runs on your device with ONNX Runtime Web; nothing is uploaded.

![A pixel-art emoji before and after cleanup: 135 anchors become 76, and four shapes become two, with an identical rendering](docs/demo.png)

## The problem

Vectorizers such as potrace and VTracer, and generative SVG models, produce files that look right but are hard to edit: hundreds of extra anchors, one shape split into fragments, a colour region broken into a dozen near-identical shades, anchors that no longer sit on the curve's extreme points. Rule-based simplifiers (Inkscape's Simplify, Douglas-Peucker plus curve fitting) remove points that barely move the outline, but they cannot make the structural decisions a designer makes: merge the fragments, notice that 40 Béziers are a circle, put the anchors at the extremes.

This project treats cleanup as translation. A sequence-to-sequence model reads the messy drawing as tokens and writes a clean one, trained on pairs whose clean side is a designer-drawn icon, emoji or illustration and whose messy side is a synthetic corruption or a real trace of it.

## How it works

1. **Normalize.** Any SVG becomes shapes made of closed M/L/C/Z contours on a 256 x 256 integer grid; `<circle>` and `<rect>` stay primitives. Strokes, gradients, masks, text and partial opacity are rejected rather than approximated.
2. **Canonicalize.** One drawing can be written many ways (start point, direction, contour and shape order). Training compares tokens one by one, so every clean drawing is put in one standard form, and each canonical drawing is checked by rendering it against the original.
3. **Make mess.** Twelve corruption operations (subdivision, jitter, broken smooth joins, curves as polylines, fragments, split colour regions, stacked layers and more), each kept only if the picture survives a render check, plus potrace and VTracer traces of the clean drawing. Synthetic mess is regenerated on every training draw, so no messy input repeats.
4. **Tokenize.** `BOS`, then per shape `PATH r g b [EVENODD] M x y C x1 y1 x2 y2 x y ... Z` (or `CIRCLE`, `RECT`), then `EOS`: a 654-token vocabulary. A grammar tracks what may come next, gives each token a role (x, y, handle, colour channel...) and masks decoding, so every output parses.
5. **Model.** A 45M-parameter encoder-decoder Transformer (d_model 512, 8 heads, 6 + 6 layers): pre-layer-norm, rotary positions, a role embedding per token, tied embeddings, and a pointer-generator copy head, because most coordinates of the clean drawing are already in the input and copying them beats retyping them. Trained on one 8 GB laptop GPU.
6. **Render check.** A model can fail silently, with a valid SVG that dropped a dot or filled a hole. Every output is rendered and compared with the input: it is accepted with shape IoU >= 0.93, colour IoU >= 0.95 and at most 0.2% of the input's ink differing after a one-pixel erosion. If the greedy output fails, sampled outputs are tried; if they all fail, Inkscape's Simplify cleans the input instead (the browser demo keeps the input unchanged).

## Results

Held-out test sets of 300 pairs each, split by design family so near-duplicates never straddle train and test. Model behind the render check with 8 sampled candidates (`stage_c_cov`, the model selected before the latest experiment). "IoU >= 0.99" counts outputs whose rendering matches the designer's clean file to within 1%; anchors are relative to the designer's file.

| Test set | Method | IoU >= 0.99 | Anchors / designer's | Spurious corners | Sent to fallback |
|---|---|---|---|---|---|
| Emoji | Model + check | **68%** | **1.03** | **8.4** | 57 of 300 |
| | Inkscape Simplify | 50% | 1.43 | 23.1 | |
| | Input unchanged | 57% | 2.80 | 23.2 | |
| Emoji by an unseen designer (Firefox OS, held out entirely) | Model + check | 61% | 1.00 | 7.5 | 42 of 300 |
| | Inkscape Simplify | 50% | 1.03 | 24.0 | |
| Material Symbols icons | Model + check | **82%** | 0.99 | **0.7** | 11 of 300 |
| | Inkscape Simplify | 61% | 0.97 | 7.7 | |
| | Input unchanged | 72% | 1.73 | 4.7 | |

How to read this: the messy inputs were built to keep the picture, so they already score high on fidelity (57% of emoji inputs are within 1% unchanged). The result is fidelity at least as good as Inkscape's together with a much simpler construction: on emoji the anchor count drops from 2.8x the designer's to 1.03x (Inkscape leaves 1.43x), with about a third of Inkscape's spurious corners. Nothing falls below IoU 0.70 on any test set, because whatever fails the check goes to the fallback.

Where it is weak: on traced input the model alone is not better than a rule-based simplifier. In the last render-based report on VTracer traces of test emoji (`stage_c_emoji_more`, `scripts/traced_report.py`), the model alone looked right on 39% of drawings and failed on 30%, and long traced illustrations sometimes never finish (the output loops until the length cap). Behind the check every result was at least as good as the trace, but on that input most of the work is done by the fallback.

The experiments behind these numbers, each against a matched control on the same test pairs, are in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md). The ones that decided the design:

| Change | Effect (model alone) |
|---|---|
| Rotations and mirrors of the clean drawings (the only maps that keep the integer grid and axis-aligned tangents) | Material icons at IoU >= 0.99: 66% to 79% |
| Each shape's colour written inline instead of a palette first | Emoji colour IoU 0.66 to 0.84 |
| 3,780 more distinct emoji designs | Emoji colour IoU 0.84 to 0.88 |
| Twice the width (100M parameters) instead | Emoji colour IoU 0.83: no gain. The limit was distinct designs, not capacity |

Three attempts to stop runaway outputs on long traced input (decoder-input jitter with inserted loops and a count head, a decoding rule against crawling contours, shape-number embeddings with a coverage loss) each came out level with its control; the log records them as negative results.

**Latest experiment** (`stage_c_more` against `stage_c_more_ctrl`, both trained 20,000 more steps from `stage_c_cov`): 43,120 more distinct drawings, mostly MMSVG illustrations. `stage_c_more` was selected on validation loss (0.414 against 0.427) and is the model the browser demo runs. On the MMSVG test pairs, scored for both arms, the extra drawings helped where they came from: illustrations within 1% of the clean drawing, model alone, 52.7% against the control's 47.3% (298 pairs; 25 improve, 9 get worse), and 55.4% against 52.0% behind the check. The control is level with `stage_c_cov`, so the gain is the data's, not the extra training's. Against `stage_c_cov`, emoji, the unseen designer and Material icons are level; on the newer emoji sets `stage_c_more` is 3.4 points below its control alone (not significant on 238 pairs) and level behind the check; traced input is unchanged. The reserved `final` split (300 never-used designs, mostly MMSVG), read once: behind the check with 8 samples, 59% within 1% against Inkscape's 43% and the unchanged input's 60%, at 0.93x the designer's anchors (input 1.78x) with 14 spurious corners per drawing against Inkscape's 37.

## Quick start

Python 3.11. Data, checkpoints and run outputs are not in the repository; the scripts fetch the open-license sets at pinned versions and build everything.

```bash
conda create -n svgclean python=3.11 -y && conda activate svgclean
pip install -r requirements.txt
python -m pytest -q                     # 58 tests; 2 more need SVGO (npm install) and Inkscape

python scripts/fetch_icons.py           # icon and emoji sets -> data/raw (pinned versions, sha512-checked)
python scripts/build_dataset.py --sets twemoji fluent-emoji-flat emojione fxemoji noto --out data/processed_emoji
python scripts/tokenize_dataset.py --processed data/processed_emoji --out data/tokens_inline/emoji --inline-color
```

Training needs PyTorch with CUDA (`tools/install_training_libs.ps1`, `requirements-train.txt`). Every stage is a TOML file in `configs/`:

```bash
python scripts/train.py --config configs/stage_c_cov.toml --dry-run   # memory and speed, no weight updates
python scripts/train.py --config configs/stage_c_cov.toml
python scripts/eval_model.py --ckpt runs/stage_c_cov/last.pt --n 300 --samples 8 --baselines identity oracle inkscape:0.002
python scripts/clean_svg.py --ckpt runs/stage_c_cov/last.pt my_icons/ --out results/cleaned
```

The full pipeline, with every build, training and evaluation command used so far (several are PowerShell wrappers, because training ran on a Windows laptop), is in the research log.

## Running in the browser

```bash
python scripts/save_weights.py runs/stage_c_more/best.pt export/stage_c_more_weights.pt   # drop optimizer state
python scripts/export_onnx.py export/stage_c_more_weights.pt export/onnx                   # encoder + one decoder step
python scripts/onnx_generate.py export/onnx export/stage_c_more_weights.pt --check 20      # same tokens as PyTorch?
python scripts/pack_web_model.py export/stage_c_more_weights.pt export/onnx export/web_model
```

The decoder graph takes one step with a key/value cache; the copy distribution is mixed outside the graph so the graph uses only common operators. `pack_web_model.py` quantizes the weights to 8 bits per output channel (53 MB instead of 187 MB; per-tensor scales cost accuracy, per-channel scales matched the fp32 model) and splits them into parts under the host's 25 MiB file limit. The page that runs them (a JavaScript port of normalization, tokenizer, grammar and render check) lives in the website's repository.

## Repository layout

| Path | What it does |
|---|---|
| `src/svgclean/normalize.py`, `doc.py`, `canonical.py` | Any SVG to the normalized drawing; the canonical form |
| `src/svgclean/corrupt.py`, `trace.py`, `augment.py` | Synthetic mess, traces, rotations and mirrors |
| `src/svgclean/tokenizer.py` | Drawing to tokens and back; the grammar for roles and constrained decoding |
| `src/svgclean/model.py` | The Transformer, copy head and decoding |
| `src/svgclean/data.py`, `training.py`, `splits.py` | Datasets with fresh mess, token-budget batches, validation manifest, family splits |
| `src/svgclean/cleanup.py`, `render.py`, `metrics.py`, `baselines/` | Render check and fallback, the shape-group splitter for long drawings, metrics, rule-based baselines |
| `scripts/` | Fetch, build, tokenize, train, evaluate, diagnose, export |
| `configs/` | One TOML file per training stage |
| `tools/` | PowerShell wrappers for the runs |
| `tests/` | pytest on hand-written SVGs and tiny models |

## Data and credits

Clean drawings come from open-license sets, fetched at pinned versions (`scripts/fetch_icons.py`, `scripts/fetch_mmsvg.py`). No data is stored in this repository.

| Sets | Licence |
|---|---|
| Material Symbols, IBM Carbon, Material Design Icons, MingCute, Noto Emoji, Noto Emoji v1, Firefox OS Emoji | Apache 2.0 |
| Fluent UI System Icons, Fluent Emoji Flat, Phosphor, Bootstrap Icons, Tabler, Octicons, Heroicons, Marketeq, Flat Color Icons | MIT |
| Twemoji, EmojiOne 2, Streamline Color, Flex Color, Plump Color, Ultimate Color and Emojis | CC BY 4.0 |
| EmojiOne v1, OpenMoji | CC BY-SA 4.0 |
| MMSVG-Illustration (OmniSVG) | CC BY-NC-SA 4.0, non-commercial |

Credits required by these licences: Twemoji graphics by Twitter, Inc. and other contributors. EmojiOne graphics by EmojiOne. OpenMoji graphics by the OpenMoji project (openmoji.org). Streamline icons by Streamline (streamlinehq.com). MMSVG-Illustration by the OmniSVG authors. Firefox OS Emoji by Mozilla; Noto Emoji and Material Symbols by Google.

Models trained with MMSVG-Illustration data (`stage_c_mmsvg` and every stage after it, including the demo's) are for research and non-commercial use only.

## Licence

The code is released under the [MIT licence](LICENSE). The data sets keep their own licences above; nothing in this repository relicenses them.
