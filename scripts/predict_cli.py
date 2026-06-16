"""Command-line prediction (no web server).

Usage:
    python scripts/predict_cli.py photo1.jpg photo2.jpg [--checkpoint ...] [--heatmaps]
"""

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from PIL import Image

from sneakcheck.inference.predictor import SneakerPredictor

VERDICT_LABELS = {
    "authentic": "✅ Likely authentic",
    "uncertain": "🟡 Uncertain — manual review advised",
    "counterfeit": "🔴 Likely counterfeit",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", help="photos of the same pair")
    parser.add_argument("--checkpoint", default="models/checkpoints/best.pt")
    parser.add_argument("--heatmaps", action="store_true",
                        help="write Grad-CAM heatmaps next to the photos")
    args = parser.parse_args()

    predictor = SneakerPredictor(args.checkpoint)
    images, names = [], []
    for raw in args.photos:
        path = Path(raw)
        with Image.open(path) as img:
            images.append(img.convert("RGB"))
        names.append(path.name)

    result = predictor.predict(images, filenames=names, explain=args.heatmaps)

    print(f"\n{VERDICT_LABELS[result.verdict]}")
    print(f"  counterfeit probability : {result.fake_probability:.1%}")
    print(f"  verdict confidence      : {result.confidence:.1%}")
    if result.model_top:
        best = result.model_top[0]
        print(f"  identified model        : {best[0]} ({best[1]:.0%})")
    print("\n  Per-photo detail:")
    for item in result.per_image:
        print(f"    {item.filename:40s} p(fake) = {item.fake_probability:.1%}")
        if args.heatmaps and item.heatmap_png:
            out = Path(item.filename).with_suffix(".heatmap.png")
            out.write_bytes(item.heatmap_png)
            print(f"      heatmap -> {out}")


if __name__ == "__main__":
    main()
