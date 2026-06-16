"""Neutralize the colorway confound: drop "single-class" colorways.

Demonstrated problem: a recent hyped release (e.g. Travis Scott Tropical/Shy
Pink) floods the rep community as replicas BEFORE authentic photos exist → in
our data, "Pink" = 76 counterfeit / 1 authentic. A classifier then learns
"this colorway = fake" instead of authenticating.

This script reads the collection log (titles), infers a colorway per image,
measures its per-class distribution, and **excludes colorways that appear
almost only in one class**. We rebuild a fairer data/raw_balanced and retrain
to measure the AUC delta: a drop is a GOOD sign (the model cheated less).

Usage:
    python scripts/balance_colorways.py --src data/raw --dst data/raw_balanced
"""

import _bootstrap  # noqa: F401

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

# Known colorways (most specific to most generic). We only judge colorways we
# identify confidently; the rest -> "other" (kept).
COLORWAY_KEYWORDS = [
    "tropical pink", "shy pink", "dark mocha", "travis scott", "cactus jack",
    "off white", "off-white", "fragment", "university blue", "hyper royal",
    "court purple", "pine green", "black cat", "fire red", "white cement",
    "cool grey", "midnight navy", "gorge green", "obsidian", "starfish",
    "chicago", "bred", "royal", "shadow", "panda", "mocha", "unc", "taxi",
    "mocha", "georgetown", "sail", "pink", "purple", "volt", "infrared",
    "triple black", "triple white", "wolf grey", "sail",
]

MIN_IMAGES = 8          # minimum size to judge a colorway as "single-class"
LEAK_RATIO = 0.18       # minority/majority < 18% -> colorway dropped


def colorway_of(title: str) -> str:
    low = " " + (title or "").lower() + " "
    for kw in COLORWAY_KEYWORDS:
        if kw in low:
            return kw.replace("-", " ").replace("off white", "off-white")
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data/raw")
    parser.add_argument("--dst", default="data/raw_balanced")
    parser.add_argument("--log", default="data/raw/reddit_collect_log.jsonl")
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    log_path = Path(args.log)
    if not log_path.exists():
        raise SystemExit(f"Log not found: {log_path}")

    # file (raw) -> (label, title)
    entries: dict[str, dict] = {}
    for line in log_path.open(encoding="utf-8"):
        d = json.loads(line)
        entries[Path(d["file"]).name] = d

    # count per colorway and per class
    by_cw: dict[str, dict[str, int]] = defaultdict(lambda: {"authentic": 0,
                                                            "counterfeit": 0})
    for d in entries.values():
        by_cw[colorway_of(d.get("title"))][d["label"]] += 1

    leaky: set[str] = set()
    print(f"{'colorway':16s} {'auth':>5s} {'fake':>5s}  status")
    for cw, c in sorted(by_cw.items(), key=lambda kv: -(kv[1]['authentic'] + kv[1]['counterfeit'])):
        a, f = c["authentic"], c["counterfeit"]
        hi, lo = max(a, f), min(a, f)
        is_leak = cw != "other" and hi >= MIN_IMAGES and (lo / hi) < LEAK_RATIO
        if is_leak:
            leaky.add(cw)
        print(f"{cw:16s} {a:5d} {f:5d}  {'<- DROP (single-class)' if is_leak else ''}")

    print(f"\nDropped colorways: {sorted(leaky) or 'none'}")

    # rebuild the tree, skipping single-class colorways
    kept = excluded = 0
    for label in ("authentic", "counterfeit"):
        base = src / label
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            d = entries.get(path.name)
            cw = colorway_of(d.get("title")) if d else "other"
            if cw in leaky:
                excluded += 1
                continue
            rel = path.relative_to(base)
            out = dst / label / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, out)
            kept += 1

    print(f"\n{kept} images kept | {excluded} dropped -> {dst}/")
    print("Next step:")
    print(f"  python scripts/prepare_dataset.py --src {dst} --dst data/processed_balanced")
    print("  python scripts/train.py --set data.root=data/processed_balanced "
          "--set paths.checkpoints=models/checkpoints_balanced "
          "--set paths.reports=reports_balanced")


if __name__ == "__main__":
    main()
