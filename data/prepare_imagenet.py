"""Split ImageNet-1K validation into a visible train split and a label-free test pool.

The gym scores methods on held-out ImageNet validation images whose labels the
method never sees. This script builds the on-disk layout from a raw, labelled
copy of the validation set and drops the labels of the held-out part:

    data/downloads/imagenet/train/<wnid>/<stem>.JPEG   visible split (~40%), labels = folder
    data/downloads/imagenet/test_pool/<id>.JPEG        held-out split (~60%), opaque ids, no labels

The split is a salted hash of the original file stem, so every source (an
existing ImageFolder copy or the WebDataset shards fetched by
scripts/download.sh) gives the same split and the same opaque ids. Test-pool
images are always copied (never symlinked, a link target would reveal the
class folder). The labels of the test pool are not written anywhere by this
script.

Usage:
    python data/prepare_imagenet.py --source /path/to/imagenet/val [--link-train]
    python data/prepare_imagenet.py --wds-dir data/downloads/imagenet/wds \
        --class-index data/downloads/imagenet/imagenet_class_index.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

SPLIT_SALT = "atm-gym-split-v3"
ID_SALT = "atm-gym-image-v3"
SPLIT_MODULUS = 10
TEST_BUCKETS = 6  # buckets [0, 6) -> test pool (60%), [6, 10) -> visible train (40%)
EXPECTED_TOTAL = 50000

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "downloads" / "imagenet"
WNIDS = ROOT / "imagenet_wnids.txt"


def is_test(stem: str) -> bool:
    digest = hashlib.sha256(f"{SPLIT_SALT}:{stem}".encode()).hexdigest()
    return int(digest, 16) % SPLIT_MODULUS < TEST_BUCKETS


def opaque_id(stem: str) -> str:
    return hashlib.sha256(f"{ID_SALT}:{stem}".encode()).hexdigest()[:16]


def _place(src_bytes_or_path, dst: Path, link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    tmp = dst.with_name(dst.name + ".tmp")
    if isinstance(src_bytes_or_path, (bytes, bytearray)):
        tmp.write_bytes(src_bytes_or_path)
    elif link:
        os.symlink(os.path.abspath(src_bytes_or_path), tmp)
    else:
        shutil.copyfile(src_bytes_or_path, tmp)
    os.replace(tmp, dst)


def from_imagefolder(source: Path, link_train: bool) -> tuple[int, int]:
    wnids = WNIDS.read_text().split()
    n_train = n_test = 0
    for wnid in wnids:
        class_dir = source / wnid
        if not class_dir.is_dir():
            raise SystemExit(f"missing class folder {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if not path.is_file():
                continue
            stem = path.stem
            if is_test(stem):
                _place(path, OUT / "test_pool" / f"{opaque_id(stem)}.JPEG", link=False)
                n_test += 1
            else:
                _place(path, OUT / "train" / wnid / f"{stem}.JPEG", link=link_train)
                n_train += 1
    return n_train, n_test


def _cls_to_wnid(raw: bytes, idx_to_wnid: dict[int, str]) -> str:
    text = raw.decode("utf-8", errors="ignore").strip()
    if text.startswith("n") and len(text) >= 9:
        return text.split()[0]
    return idx_to_wnid[int(text)]


def from_wds(wds_dir: Path, class_index: Path) -> tuple[int, int]:
    with class_index.open() as f:
        idx_to_wnid = {int(k): v[0] for k, v in json.load(f).items()}
    n_train = n_test = 0
    for shard in sorted(wds_dir.glob("*.tar")):
        with tarfile.open(shard) as tar:
            labels: dict[str, str] = {}
            images: dict[str, tarfile.TarInfo] = {}
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                key = str(Path(member.name).with_suffix(""))
                suffix = Path(member.name).suffix.lower()
                if suffix == ".cls":
                    labels[key] = _cls_to_wnid(tar.extractfile(member).read(), idx_to_wnid)
                elif suffix in {".jpg", ".jpeg", ".png"}:
                    images[key] = member
            for key, member in images.items():
                stem = Path(key).name
                data = tar.extractfile(member).read()
                if is_test(stem):
                    _place(data, OUT / "test_pool" / f"{opaque_id(stem)}.JPEG", link=False)
                    n_test += 1
                else:
                    _place(data, OUT / "train" / labels[key] / f"{stem}.JPEG", link=False)
                    n_train += 1
    return n_train, n_test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, help="existing ImageFolder copy of ImageNet val")
    parser.add_argument("--link-train", action="store_true", help="symlink (not copy) visible train images")
    parser.add_argument("--wds-dir", type=Path, help="directory of ImageNet val WebDataset shards")
    parser.add_argument("--class-index", type=Path, help="imagenet_class_index.json (for --wds-dir)")
    args = parser.parse_args()

    if args.source:
        n_train, n_test = from_imagefolder(args.source, args.link_train)
    elif args.wds_dir and args.class_index:
        n_train, n_test = from_wds(args.wds_dir, args.class_index)
    else:
        raise SystemExit("pass --source or --wds-dir with --class-index")
    if n_train + n_test != EXPECTED_TOTAL:
        raise SystemExit(f"expected {EXPECTED_TOTAL} images, found {n_train + n_test}")
    (OUT / ".prepared_v3").write_text(json.dumps({"train": n_train, "test_pool": n_test}) + "\n")
    print(f"visible train images: {n_train}, held-out test-pool images: {n_test}")


if __name__ == "__main__":
    main()
