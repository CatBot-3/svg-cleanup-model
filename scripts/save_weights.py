"""Save a checkpoint's model weights without the optimizer state (for export and sharing).

    python scripts/save_weights.py runs/stage_c_more/last.pt export/stage_c_more_weights.pt
"""
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu")
keep = {k: ck[k] for k in ("model", "model_config", "vocab", "config", "step") if k in ck}
torch.save(keep, dst)
print(f"saved {dst}: step {keep.get('step')}, {sum(v.numel() for v in keep['model'].values()) / 1e6:.1f}M parameters")
