"""Quantize the exported ONNX graphs and pack them for the browser demo.

    python scripts/save_weights.py runs/stage_c_more/best.pt export/stage_c_more_weights.pt
    python scripts/export_onnx.py export/stage_c_more_weights.pt export/onnx
    python scripts/pack_web_model.py export/stage_c_more_weights.pt export/onnx export/web_model

Writes encoder.int8.partN.bin / decoder.int8.partN.bin and manifest.json. The browser
fetches the parts, joins them and gives the bytes to ONNX Runtime Web.

Why these choices:
  * 8-bit weights, per output channel (onnxruntime dynamic quantization of MatMul).
    The fp32 graphs are about 187 MB; 8-bit brings them to 53 MB. Per-tensor scales were
    tried first and cost visible accuracy (more outputs failed the render check), because a
    few channels with large weights set the scale for the whole matrix. Per-channel scales
    matched the fp32 model's quality on the emoji test inputs.
  * Parts of at most 20 MiB, because the static host (Cloudflare) refuses files over 25 MiB.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PART = 20 * 1024 * 1024


def quantize(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul"])


def split(path: Path, out_dir: Path, stem: str) -> dict:
    data = path.read_bytes()
    parts = []
    for i in range(0, len(data), PART):
        chunk = data[i:i + PART]
        name = f"{stem}.part{i // PART}.bin"
        (out_dir / name).write_bytes(chunk)
        parts.append({"file": name, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "parts": parts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="file written by scripts/save_weights.py")
    ap.add_argument("onnx_dir", help="folder with encoder.onnx and decoder.onnx from scripts/export_onnx.py")
    ap.add_argument("out_dir")
    ap.add_argument("--name", default=None, help="model name recorded in the manifest (default: the weights file's stem)")
    a = ap.parse_args()

    import torch
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    cfg = ck["model_config"]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    q = out / "int8"
    for part in ("encoder", "decoder"):
        quantize(Path(a.onnx_dir) / f"{part}.onnx", q / f"{part}.onnx")

    n_params = sum(t.numel() for k, t in ck["model"].items())
    manifest = {
        "model": a.name or Path(a.weights).stem.replace("_weights", ""),
        "step": int(ck.get("step") or 0),
        "parameters": f"{n_params / 1e6:.1f}M",
        "weights": "8-bit per-channel (dynamic quantization of MatMul weights)",
        "vocab": ck["vocab"],
        "layers": cfg["dec_layers"],
        "heads": cfg["n_heads"],
        "headDim": cfg["d_model"] // cfg["n_heads"],
        "maxSrcLen": 2048,
        "maxTgtLen": 1536,
        "encoder": split(q / "encoder.onnx", out, "encoder.int8"),
        "decoder": split(q / "decoder.onnx", out, "decoder.int8"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("vocab",)}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
