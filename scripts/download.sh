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
# Estimated total download size: 106 MB for DeiT-T/S weights, plus about
# 6.5 GB for ImageNet-1K validation WebDataset shards.
# Estimated disk usage after extraction: about 13 GB plus model weights.
#
# Downloads and user-provided data are placed under data/downloads/ so code
# never depends on machine-local cache paths.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/deit_tiny_patch16_224-a1311bcf.pth ]; then
  wget -O data/downloads/deit_tiny_patch16_224-a1311bcf.pth.tmp \
    https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth
  mv data/downloads/deit_tiny_patch16_224-a1311bcf.pth.tmp \
    data/downloads/deit_tiny_patch16_224-a1311bcf.pth
fi

if [ ! -e data/downloads/deit_small_patch16_224-cd65a155.pth ]; then
  wget -O data/downloads/deit_small_patch16_224-cd65a155.pth.tmp \
    https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth
  mv data/downloads/deit_small_patch16_224-cd65a155.pth.tmp \
    data/downloads/deit_small_patch16_224-cd65a155.pth
fi

IMAGENET_VAL_DIR="data/downloads/imagenet/val"
IMAGENET_WDS_DIR="data/downloads/imagenet/wds"
IMAGENET_CLASS_INDEX="data/downloads/imagenet/imagenet_class_index.json"
IMAGENET_WDS_REPO="https://huggingface.co/datasets/timm/imagenet-1k-wds/resolve/main"

imagenet_val_count=0
if [ -d "${IMAGENET_VAL_DIR}" ]; then
  imagenet_val_count="$(find "${IMAGENET_VAL_DIR}" -type f | head -n 50000 | wc -l)"
fi

if [ "${imagenet_val_count}" -lt 50000 ]; then
  mkdir -p "${IMAGENET_WDS_DIR}"

  if [ ! -e "${IMAGENET_CLASS_INDEX}" ]; then
    curl --fail --location --retry 5 \
      --output "${IMAGENET_CLASS_INDEX}" \
      https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json
  fi

  hf_auth_args=()
  if [ -n "${HF_TOKEN:-}" ]; then
    hf_auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
  elif [ -f "${HF_HOME:-${HOME}/.cache/huggingface}/token" ]; then
    hf_auth_args=(-H "Authorization: Bearer $(cat "${HF_HOME:-${HOME}/.cache/huggingface}/token")")
  fi

  for shard in $(seq -w 0 63); do
    shard_file="${IMAGENET_WDS_DIR}/imagenet1k-validation-${shard}.tar"
    if [ ! -e "${shard_file}" ]; then
      curl --fail --location --retry 5 --continue-at - \
        "${hf_auth_args[@]}" \
        --output "${shard_file}.tmp" \
        "${IMAGENET_WDS_REPO}/imagenet1k-validation-${shard}.tar"
      mv "${shard_file}.tmp" "${shard_file}"
    fi
  done

  python3 - <<'PY'
import json
import shutil
import tarfile
from pathlib import Path

root = Path("data/downloads/imagenet")
wds_dir = root / "wds"
target = root / "val"
tmp = root / "val.tmp"

with (root / "imagenet_class_index.json").open() as f:
    class_index = json.load(f)
idx_to_wnid = {int(k): v[0] for k, v in class_index.items()}

if tmp.exists() or tmp.is_symlink():
    if tmp.is_dir() and not tmp.is_symlink():
        shutil.rmtree(tmp)
    else:
        tmp.unlink()
tmp.mkdir(parents=True)

def cls_to_wnid(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="ignore").strip()
    if text.startswith("n") and len(text) >= 9:
        return text.split()[0]
    try:
        return idx_to_wnid[int(text)]
    except ValueError:
        return idx_to_wnid[int.from_bytes(raw.strip(), byteorder="little")]

for shard_path in sorted(wds_dir.glob("imagenet1k-validation-*.tar")):
    with tarfile.open(shard_path) as tar:
        cls_by_key = {}
        image_members = []
        for member in tar.getmembers():
            if not member.isfile():
                continue
            suffix = Path(member.name).suffix.lower()
            key = str(Path(member.name).with_suffix(""))
            if suffix == ".cls":
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise RuntimeError(f"Could not read {member.name} from {shard_path}")
                cls_by_key[key] = cls_to_wnid(extracted.read())
            elif suffix in {".jpg", ".jpeg", ".png"}:
                image_members.append((key, member))

        for key, member in image_members:
            wnid = cls_by_key.get(key)
            if wnid is None:
                raise RuntimeError(f"Missing class label for {member.name} in {shard_path}")
            class_dir = tmp / wnid
            class_dir.mkdir(exist_ok=True)
            out_path = class_dir / Path(member.name).name
            extracted = tar.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Could not read {member.name} from {shard_path}")
            with out_path.open("wb") as out:
                shutil.copyfileobj(extracted, out)

count = sum(1 for _ in tmp.rglob("*") if _.is_file())
if count != 50000:
    raise RuntimeError(f"Expected 50000 ImageNet validation images, found {count}")

if target.exists() or target.is_symlink():
    if target.is_dir() and not target.is_symlink():
        shutil.rmtree(target)
    else:
        target.unlink()
tmp.replace(target)
PY
fi
