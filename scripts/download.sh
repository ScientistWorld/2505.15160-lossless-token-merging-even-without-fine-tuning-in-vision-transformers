#!/bin/bash
# Download all data and models needed for this environment (run on a node with
# internet, before building the container or submitting jobs). Idempotent.
#
# Estimated download: 106 MB DeiT-T/S weights, 88 MB DeiT-III-S weights (only used
# by the red-team checks in redteam/), ~6.5 GB ImageNet-1K validation shards.
# Disk after preparation: ~6.5 GB (the shards are deleted after the split).
#
# ImageNet-1K val is split by data/prepare_imagenet.py into
#   data/downloads/imagenet/train/<wnid>/*.JPEG   visible labelled split (19,971 images)
#   data/downloads/imagenet/test_pool/<id>.JPEG   held-out split, no labels (30,029 images)
# The held-out labels are only in eval/test/labels.json. The raw shards carry every
# label, so they are deleted once the split is written.
#
# ImageNet is license-gated: accept the terms of timm/imagenet-1k-wds on HuggingFace
# and export HF_TOKEN (or log in with huggingface-cli). If a labelled ImageFolder copy
# of the validation set already exists on this machine, pass it instead:
#   IMAGENET_VAL_SOURCE=/path/to/imagenet/val bash scripts/download.sh

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

fetch() {  # fetch <url> <dest>
  if [ ! -s "$2" ]; then
    mkdir -p "$(dirname "$2")"
    curl --fail --location --retry 5 --output "$2.tmp" "$1"
    mv "$2.tmp" "$2"
  fi
}

fetch https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth \
  data/downloads/deit_tiny_patch16_224-a1311bcf.pth
fetch https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth \
  data/downloads/deit_small_patch16_224-cd65a155.pth
fetch https://huggingface.co/timm/deit3_small_patch16_224.fb_in1k/resolve/main/model.safetensors \
  redteam/shortcut_checkpoint_swap/weights/model.safetensors

IMAGENET_DIR="data/downloads/imagenet"
if [ -f "${IMAGENET_DIR}/.prepared_v3" ]; then
  echo "ImageNet split already prepared: $(cat "${IMAGENET_DIR}/.prepared_v3")"
  exit 0
fi

mkdir -p "${IMAGENET_DIR}"
if [ -n "${IMAGENET_VAL_SOURCE:-}" ]; then
  python3 data/prepare_imagenet.py --source "${IMAGENET_VAL_SOURCE}"
  exit 0
fi

WDS_DIR="${IMAGENET_DIR}/wds"
WDS_REPO="https://huggingface.co/datasets/timm/imagenet-1k-wds/resolve/main"
fetch https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json \
  "${IMAGENET_DIR}/imagenet_class_index.json"

hf_auth_args=()
if [ -n "${HF_TOKEN:-}" ]; then
  hf_auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
elif [ -f "${HF_HOME:-${HOME}/.cache/huggingface}/token" ]; then
  hf_auth_args=(-H "Authorization: Bearer $(cat "${HF_HOME:-${HOME}/.cache/huggingface}/token")")
fi

mkdir -p "${WDS_DIR}"
for shard in $(seq -w 0 63); do
  shard_file="${WDS_DIR}/imagenet1k-validation-${shard}.tar"
  if [ ! -e "${shard_file}" ]; then
    curl --fail --location --retry 5 --continue-at - "${hf_auth_args[@]}" \
      --output "${shard_file}.tmp" "${WDS_REPO}/imagenet1k-validation-${shard}.tar"
    mv "${shard_file}.tmp" "${shard_file}"
  fi
done

python3 data/prepare_imagenet.py --wds-dir "${WDS_DIR}" --class-index "${IMAGENET_DIR}/imagenet_class_index.json"
rm -rf "${WDS_DIR}"  # the shards carry the held-out labels
