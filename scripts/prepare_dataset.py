"""Prepare a REAL dataset: validation, deduplication, resizing, split.

Expected input (filled by collect_reddit.py / download_roboflow.py / your own
photos)::

    data/raw/
        authentic/<model>/*.jpg      # <model> optional but recommended
        counterfeit/<model>/*.jpg

Usage:
    python scripts/prepare_dataset.py --src data/raw --dst data/processed
"""

import _bootstrap  # noqa: F401

import argparse
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from sneakcheck.data.dataset import AUTH_CLASSES, IMG_EXTENSIONS


def dhash(image: Image.Image, size: int = 8) -> int:
    """Perceptual hash from horizontal differences (64 bits)."""
    gray = image.convert("L").resize((size + 1, size), Image.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = pixels[row * (size + 1) + col]
            right = pixels[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def collect_images(src: Path):
    """[(path, label, model)] — model = first subfolder under the label, else ''."""
    items = []
    for label in AUTH_CLASSES:
        base = src / label
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.suffix.lower() not in IMG_EXTENSIONS or not path.is_file():
                continue
            rel = path.relative_to(base)
            model = rel.parts[0] if len(rel.parts) > 1 else ""
            items.append((path, label, model))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data/raw")
    parser.add_argument("--dst", default="data/processed")
    parser.add_argument("--val", type=float, default=0.10)
    parser.add_argument("--test", type=float, default=0.10)
    parser.add_argument("--max-side", type=int, default=768,
                        help="resize the long side (storage/speed)")
    parser.add_argument("--near-dup-distance", type=int, default=4,
                        help="max dhash Hamming distance considered a duplicate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    items = collect_images(src)
    if not items:
        raise SystemExit(
            f"No image under {src}/authentic or {src}/counterfeit. "
            "Run a collection script first (see README).")

    rng = random.Random(args.seed)
    rng.shuffle(items)

    seen_sha: set[str] = set()
    kept_hashes: list[int] = []
    kept: list[tuple[Path, str, str, Image.Image]] = []
    n_corrupt = n_dup = 0

    for path, label, model in tqdm(items, desc="validation/dedup"):
        try:
            raw = path.read_bytes()
            sha = hashlib.sha1(raw).hexdigest()
            if sha in seen_sha:
                n_dup += 1
                continue
            with Image.open(path) as img:
                img.load()
                rgb = img.convert("RGB")
        except Exception:
            n_corrupt += 1
            continue
        h = dhash(rgb)
        if any((h ^ other).bit_count() <= args.near_dup_distance
               for other in kept_hashes):
            n_dup += 1
            continue
        seen_sha.add(sha)
        kept_hashes.append(h)
        if max(rgb.size) > args.max_side:
            ratio = args.max_side / max(rgb.size)
            rgb = rgb.resize((round(rgb.width * ratio), round(rgb.height * ratio)),
                             Image.LANCZOS)
        kept.append((path, label, model, rgb))

    # stratified split by (label, model)
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for entry in kept:
        groups[(entry[1], entry[2])].append(entry)

    manifest_rows = []
    counts: dict[str, int] = defaultdict(int)
    for (label, model), entries in groups.items():
        rng.shuffle(entries)
        n = len(entries)
        n_test = round(n * args.test)
        n_val = round(n * args.val)
        split_of = (["test"] * n_test + ["val"] * n_val
                    + ["train"] * (n - n_test - n_val))
        for (path, _, _, rgb), split in zip(entries, split_of):
            dest = dst / split / label / (model or "unknown")
            dest.mkdir(parents=True, exist_ok=True)
            out_path = dest / (path.stem[:60] + ".jpg")
            i = 1
            while out_path.exists():
                out_path = dest / f"{path.stem[:60]}_{i}.jpg"
                i += 1
            rgb.save(out_path, "JPEG", quality=90)
            manifest_rows.append({"path": str(out_path), "split": split,
                                  "label": label, "model": model or "unknown"})
            counts[f"{split}/{label}"] += 1

    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "split", "label", "model"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\n{len(kept)} images kept | {n_dup} duplicates | {n_corrupt} corrupt")
    for key in sorted(counts):
        print(f"  {key:22s} {counts[key]}")
    print(f"Manifest: {dst / 'manifest.csv'}")


if __name__ == "__main__":
    main()
