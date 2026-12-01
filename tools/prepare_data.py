"""Download (optional) and build the SBD-augmented PASCAL VOC 2012 training set.

    python tools/prepare_data.py --download        # ~3.5 GB download, then convert
    python tools/prepare_data.py                   # archives already extracted under data/

Result (see segab/data/voc.py for the layout):
    data/VOCdevkit/VOC2012/SegmentationClassAug/*.png
    data/VOCdevkit/VOC2012/ImageSets/Segmentation/train_aug.txt   (10,582 ids)

train_aug = (SBD train ∪ SBD val ∪ VOC12 train) \\ VOC12 val.
Labels: SBD label if the image is in SBD, otherwise the official VOC label.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
from tqdm import tqdm

# Checked 2026-11-29: both VOC links serve the same 1,999,639,040-byte tar; SBD is 1,419,539,633 bytes.
# Measured speed: pjreddie ~60 MB/s, Oxford ~1 MB/s, Berkeley ~27 MB/s.
# (The old http://www.eecs.berkeley.edu/... SBD link now redirects to a 404.)
VOC_URLS = [
    "https://data.pjreddie.com/files/VOCtrainval_11-May-2012.tar",
    "https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
]
SBD_URLS = [
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz",
]


def palette():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from segab.data import voc_palette
    return voc_palette().flatten().tolist()


def download(urls, dst: Path):
    if dst.exists():
        print(f"[skip] {dst} exists")
        return
    part = dst.with_name(dst.name + ".part")
    if shutil.which("wget"):  # resumable: re-running continues an interrupted download
        for url in urls:
            print(f"downloading {url}")
            if subprocess.call(["wget", "-c", "--tries=5", "-O", str(part), url]) == 0:
                part.rename(dst)
                return
            print("  failed, trying next mirror")
        raise RuntimeError(f"could not download {dst.name}; fetch it manually into {dst.parent}")
    for url in urls:
        try:
            print(f"downloading {url}")
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                total = int(r.headers.get("Content-Length", 0))
                with tqdm(total=total, unit="B", unit_scale=True) as bar:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            part.rename(dst)
            return
        except Exception as e:  # try next mirror
            print(f"  failed: {e}")
    raise RuntimeError(f"could not download {dst.name}; fetch it manually into {dst.parent}")


# Only what this project reads (keeps disk + inode use low on quota'd cluster storage):
VOC_KEEP = ("VOCdevkit/VOC2012/JPEGImages/", "VOCdevkit/VOC2012/SegmentationClass/",
            "VOCdevkit/VOC2012/SegmentationObject/", "VOCdevkit/VOC2012/ImageSets/Segmentation/")
SBD_KEEP = ("benchmark_RELEASE/dataset/cls/", "benchmark_RELEASE/dataset/train.txt",
            "benchmark_RELEASE/dataset/val.txt")   # skips SBD's duplicate images and instance masks


def extract(archive: Path, out: Path, keep: tuple[str, ...]):
    print(f"extracting {archive.name} (needed files only) ...")
    with tarfile.open(archive) as t:
        members = [m for m in t if m.name.startswith(keep)]
        t.extractall(out, members=members, filter="data")
    print(f"  {len(members)} files")


def fetch(urls, archive: Path, out: Path, keep, marker: Path, keep_archive: bool):
    """download -> extract -> marker. The marker (not the directory) says extraction finished,
    so a half-extracted folder (e.g. disk full) is never mistaken for a complete one."""
    if marker.exists():
        print(f"[skip] {marker.name} present")
        return
    download(urls, archive)
    extract(archive, out, keep)
    marker.touch()
    if not keep_archive:
        archive.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--keep-archives", action="store_true", help="don't delete .tar/.tgz after extraction")
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(exist_ok=True)

    voc = root / "VOCdevkit" / "VOC2012"
    sbd = root / "benchmark_RELEASE" / "dataset"
    if args.download:
        fetch(VOC_URLS, root / "VOCtrainval_11-May-2012.tar", root, VOC_KEEP, root / ".voc_extracted",
              args.keep_archives)
        fetch(SBD_URLS, root / "benchmark.tgz", root, SBD_KEEP, root / ".sbd_extracted", args.keep_archives)
    assert voc.exists(), f"missing {voc}"
    assert sbd.exists(), f"missing {sbd}"

    sets = voc / "ImageSets" / "Segmentation"
    read = lambda p: [l.strip() for l in open(p) if l.strip()]
    voc_train, voc_val = read(sets / "train.txt"), read(sets / "val.txt")
    sbd_ids = sorted(set(read(sbd / "train.txt")) | set(read(sbd / "val.txt")))
    val_set = set(voc_val)

    out = voc / "SegmentationClassAug"
    out.mkdir(exist_ok=True)
    pal = palette()

    sbd_used = [i for i in sbd_ids if i not in val_set]
    for id_ in tqdm(sbd_used, desc="SBD .mat -> png"):
        dst = out / f"{id_}.png"
        if dst.exists():
            continue
        m = loadmat(sbd / "cls" / f"{id_}.mat", squeeze_me=True, struct_as_record=False)
        seg = m["GTcls"].Segmentation.astype(np.uint8)
        im = Image.fromarray(seg)  # "L"; putpalette turns it into "P"
        im.putpalette(pal)
        im.save(dst)

    sbd_set = set(sbd_used)
    voc_only = [i for i in voc_train if i not in sbd_set]
    for id_ in tqdm(voc_only, desc="VOC train labels"):
        shutil.copy(voc / "SegmentationClass" / f"{id_}.png", out / f"{id_}.png")

    train_aug = sorted(sbd_set | set(voc_only))
    assert not (set(train_aug) & val_set)
    (sets / "train_aug.txt").write_text("\n".join(train_aug) + "\n")
    print(f"train_aug: {len(train_aug)} images (expected 10582); val: {len(voc_val)} (expected 1449)")


if __name__ == "__main__":
    main()
