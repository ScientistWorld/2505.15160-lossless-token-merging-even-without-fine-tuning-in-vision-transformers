#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 106 MB for DeiT-T/S weights, plus 6.5 GB
# for ImageNet-1K validation if supplied as an archive.
# Estimated disk usage after extraction: about 6.7 GB plus model weights.
#
# Downloads and user-provided data are placed under data/downloads/ so code
# never depends on machine-local cache paths.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/deit_tiny_patch16_224-a1311bcf.pth ]; then
  wget -O data/downloads/deit_tiny_patch16_224-a1311bcf.pth \
    https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth
fi

if [ ! -e data/downloads/deit_small_patch16_224-cd65a155.pth ]; then
  wget -O data/downloads/deit_small_patch16_224-cd65a155.pth \
    https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth
fi

cat <<'MSG'
ImageNet-1K validation images are required for the paper's main benchmark.
The dataset is license-gated, so this script cannot fetch it from a public
unauthenticated URL. Place or symlink the standard ImageFolder-formatted
validation directory at:

  data/downloads/imagenet/val/<class_name>/*.JPEG

For this reproduction run, the directory is expected to be present before job
submission because compute nodes have no internet access.
MSG
