"""Pack what a Colab training run needs into colab_bundle/ (upload that folder to Google Drive).

    python tools/make_colab_bundle.py                      # code + inline token files
    python tools/make_colab_bundle.py --ckpt runs/stage_c_emoji_flat_inline/last.pt

  colab_bundle/code.zip        src/, scripts/, configs/, tools/, requirements files
  colab_bundle/tokens.zip      data/tokens_inline/{material,icons_new,emoji} (deflated)
  colab_bundle/<run>_weights.pt  a checkpoint without its optimizer state (for train.init), if --ckpt is given

Training on Colab needs only token files: fresh synthetic mess is made from the
clean target tokens, and traced inputs are already stored.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["src", "scripts", "configs", "tools", "requirements.txt", "requirements-train.txt", "pyproject.toml"]


def add_tree(z: zipfile.ZipFile, path: Path, skip=("__pycache__", ".pytest_cache")):
    if path.is_file():
        z.write(path, path.relative_to(ROOT))
        return
    for p in sorted(path.rglob("*")):
        if p.is_file() and not any(s in p.parts for s in skip):
            z.write(p, p.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", nargs="*", default=["data/tokens_inline/material", "data/tokens_inline/icons_new",
                                                       "data/tokens_inline/emoji"])
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--out", default="colab_bundle")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(out / "code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for c in CODE:
            if (ROOT / c).exists():
                add_tree(z, ROOT / c)
    print("code.zip", round((out / "code.zip").stat().st_size / 2**20, 1), "MB", flush=True)
    with zipfile.ZipFile(out / "tokens.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        # Legacy token archives did not store the split family on each clean design.
        manifest = ROOT / "data/raw/manifest.jsonl"
        if manifest.is_file():
            z.write(manifest, "data/raw/manifest.jsonl")
        for t in args.tokens:
            add_tree(z, ROOT / t)
    print("tokens.zip", round((out / "tokens.zip").stat().st_size / 2**20, 1), "MB", flush=True)
    for c in args.ckpt:
        import torch
        ck = torch.load(ROOT / c, map_location="cpu")
        ck.pop("opt", None)       # AdamW moments: needed to resume, not to warm-start or evaluate
        name = Path(c).parent.name + "_" + Path(c).stem + "_weights.pt"
        torch.save(ck, out / name)
        print(name, round((out / name).stat().st_size / 2**20, 1), "MB", flush=True)


if __name__ == "__main__":
    main()
