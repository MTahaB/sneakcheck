"""Generate the DEMO dataset (procedural sneakers), already split.

Usage:
    python scripts/make_demo_dataset.py                    # 720/120/120 images
    python scripts/make_demo_dataset.py --n-train 2000

⚠️ Synthetic dataset: it validates the full pipeline and powers the app demo.
To detect real counterfeits, collect real photos (see scripts/collect_reddit.py
and the README).
"""

import _bootstrap  # noqa: F401

import argparse
import json
import random
from pathlib import Path

from tqdm import tqdm

from sneakcheck.data.dataset import AUTH_CLASSES
from sneakcheck.data.demo import MODELS, generate_sample


def generate_split(out_dir: Path, split: str, count: int, rng: random.Random,
                   manifest) -> None:
    for i in tqdm(range(count), desc=f"{split:5s}"):
        is_fake = i % 2 == 1                  # 50/50 real/fake
        model = MODELS[(i // 2) % len(MODELS)]  # balanced across models
        image, meta = generate_sample(rng, is_fake=is_fake, model=model)
        label = AUTH_CLASSES[1] if is_fake else AUTH_CLASSES[0]
        dest = out_dir / split / label / meta.model
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"demo_{split}_{i:05d}.jpg"
        image.save(path, "JPEG", quality=rng.randint(78, 94))
        manifest.write(json.dumps({
            "path": str(path.relative_to(out_dir)),
            "split": split, "label": label, "model": meta.model,
            "colorway": meta.colorway, "defects": meta.defects,
        }, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--n-train", type=int, default=720)
    parser.add_argument("--n-val", type=int, default=120)
    parser.add_argument("--n-test", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    with open(out_dir / "demo_manifest.jsonl", "w", encoding="utf-8") as manifest:
        for split, count in (("train", args.n_train), ("val", args.n_val),
                             ("test", args.n_test)):
            generate_split(out_dir, split, count, rng, manifest)

    print(f"\nDemo dataset generated under {out_dir}/")
    print("   Next step: python scripts/train.py")


if __name__ == "__main__":
    main()
