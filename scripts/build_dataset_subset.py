#!/usr/bin/env python3
"""
Build a stratified random subset of Fruits-360 (same Training/Test layout).

Default: copy ~10% of images per class from Dataset/fruits-360-full into
Dataset/fruits-360 (safe: full data stays in fruits-360-full).

With --in-place: resample Dataset/fruits-360 against itself (replaces Training/
Test; keep a backup of the full dataset elsewhere first).

Preserves Dataset/fruits-360/README.md and LICENSE if present (only Training/
and Test/ are rebuilt).
"""
from __future__ import annotations

import argparse
import random
import shutil
import tempfile
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def list_class_images(class_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def sample_paths(paths: list[Path], frac: float, rng: random.Random) -> list[Path]:
    if not paths:
        return []
    n = max(1, round(len(paths) * frac))
    n = min(n, len(paths))
    return rng.sample(paths, n)


def rebuild_split(
    source_root: Path,
    dest_root: Path,
    split: str,
    frac: float,
    rng: random.Random,
) -> tuple[int, int]:
    """Returns (files_copied, classes_processed)."""
    src_split = source_root / split
    if not src_split.is_dir():
        return 0, 0
    copied = 0
    classes = 0
    for class_dir in sorted(p for p in src_split.iterdir() if p.is_dir()):
        imgs = list_class_images(class_dir)
        if not imgs:
            continue
        classes += 1
        picked = sample_paths(imgs, frac, rng)
        rel_class = class_dir.name
        out_class = dest_root / split / rel_class
        out_class.mkdir(parents=True, exist_ok=True)
        for p in picked:
            shutil.copy2(p, out_class / p.name)
            copied += 1
    return copied, classes


def main() -> None:
    ap = argparse.ArgumentParser(description="Fruits-360 stratified subset (~10% default)")
    ap.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Root with Training/ and Test/ (default: fruits-360-full if it exists, else fruits-360)",
    )
    ap.add_argument(
        "--dest",
        type=Path,
        default=Path("Dataset") / "fruits-360",
        help="Output root (default: Dataset/fruits-360)",
    )
    ap.add_argument("--frac", type=float, default=0.1, help="Fraction per class (default 0.1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="Allow source == dest (deletes Training/ and Test/ under dest then repopulates).",
    )
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    dest = (repo_root / args.dest).resolve() if not args.dest.is_absolute() else args.dest

    if args.source is None:
        full = repo_root / "Dataset" / "fruits-360-full"
        default_src = repo_root / "Dataset" / "fruits-360"
        source = full if full.is_dir() else default_src
    else:
        source = (repo_root / args.source).resolve() if not args.source.is_absolute() else args.source

    if not (source / "Training").is_dir() or not (source / "Test").is_dir():
        raise SystemExit(f"Missing Training/ or Test/ under {source}")

    if source == dest and not args.in_place:
        raise SystemExit(
            "Source and dest are the same. Pass --in-place to rebuild in place, "
            "or use --source Dataset/fruits-360-full and keep a full copy there."
        )

    rng = random.Random(args.seed)

    with tempfile.TemporaryDirectory(prefix="fruits360_subset_") as tmp:
        tmp_root = Path(tmp)
        tr_copied, tr_classes = rebuild_split(source, tmp_root, "Training", args.frac, rng)
        te_copied, te_classes = rebuild_split(source, tmp_root, "Test", args.frac, rng)

        dest.mkdir(parents=True, exist_ok=True)
        for split in ("Training", "Test"):
            d = dest / split
            if d.is_dir():
                shutil.rmtree(d)
        shutil.copytree(tmp_root / "Training", dest / "Training")
        shutil.copytree(tmp_root / "Test", dest / "Test")

    print(
        f"Subset written to {dest}\n"
        f"  Training: {tr_copied} images, {tr_classes} classes\n"
        f"  Test: {te_copied} images, {te_classes} classes\n"
        f"  fraction={args.frac}, seed={args.seed}"
    )


if __name__ == "__main__":
    main()
