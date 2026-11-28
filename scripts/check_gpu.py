"""Check the training stack: GPU visible, bf16 matmul speed, 4-bit (bitsandbytes) layer runs."""
import time

import torch

print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU", torch.cuda.get_device_name(0))
free, total = torch.cuda.mem_get_info()
print(f"memory free {free / 2**30:.1f} / {total / 2**30:.1f} GiB | bf16 supported: {torch.cuda.is_bf16_supported()}")

a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
for _ in range(3):
    a @ b
torch.cuda.synchronize()
t = time.time()
n = 20
for _ in range(n):
    a @ b
torch.cuda.synchronize()
dt = (time.time() - t) / n
print(f"bf16 4096^3 matmul: {dt * 1e3:.1f} ms  (~{2 * 4096 ** 3 / dt / 1e12:.1f} TFLOP/s)")

import bitsandbytes as bnb  # noqa: E402

lin = bnb.nn.Linear4bit(1024, 1024, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
y = lin(torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16))
print("bitsandbytes", bnb.__version__, "4-bit layer output", tuple(y.shape), "ok")
