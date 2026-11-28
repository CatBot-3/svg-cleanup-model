# Training libraries for Phase 2 and the LoRA comparison, installed into the svgclean env.
# PyTorch comes from PyTorch's own index: the PyPI wheel for Windows is CPU-only.
# cu130 = CUDA 13.0 runtime, which the RTX 4070 driver (616.92, CUDA 13.4) supports.
param([string]$Py = "F:\Anaconda\envs\svgclean\python.exe")
$ErrorActionPreference = "Stop"
& $Py -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
if ($LASTEXITCODE -ne 0) { throw "torch install failed" }
& $Py -m pip install -r (Join-Path $PSScriptRoot "..\requirements-train.txt")
if ($LASTEXITCODE -ne 0) { throw "training requirements failed" }
& $Py -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
Write-Output "ALLDONE"
