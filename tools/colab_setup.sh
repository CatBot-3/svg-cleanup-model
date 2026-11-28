#!/bin/bash
# Prepare a fresh Colab runtime for training. In the notebook, after drive.mount('/content/drive'):
#   !unzip -q -o /content/drive/MyDrive/svgclean/colab_bundle/code.zip -d /content/svg && bash /content/svg/tools/colab_setup.sh
# A newer code.zip uploaded straight to /content (Files panel) overrides the one on Drive.
# Token files are unpacked to the runtime's local disk: reading them through the Drive mount is slow.
set -e
DRIVE=${DRIVE:-/content/drive/MyDrive/svgclean}
B=$DRIVE/colab_bundle
W=/content/svg
mkdir -p $W
cd $W
if [ -f /content/code.zip ]; then unzip -q -o /content/code.zip; fi
if [ ! -f data/tokens_inline/emoji/train.npz ]; then
    echo "unpacking token files..."
    unzip -q -o $B/tokens.zip
fi
mkdir -p runs $DRIVE/runs
pip -q install resvg-py==0.5.0 svgelements==1.9.6 psutil tensorboard 2>&1 | tail -n 2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "cpus $(nproc), ram $(free -g | awk '/Mem/{print $2}') GB, disk free $(df -h /content | awk 'NR==2{print $4}')"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'bf16', torch.cuda.is_bf16_supported())"
du -sh data/tokens_inline/*
