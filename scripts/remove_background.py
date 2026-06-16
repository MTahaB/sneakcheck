"""Remove image backgrounds (rembg / U²-Net) → constant neutral background.

Experimental goal: test whether the background confound ("QC-on-grass = fake"
vs "studio = real") carries part of the signal. We apply background removal to
an EXISTING split (same images, same train/val/test split), then retrain: the
only variable that changes is the background.

The transparent background is replaced with a **constant neutral gray (128)** —
identical for both classes → the background carries no information anymore.

Usage:
    python scripts/remove_background.py --src data/processed_balanced --dst data/processed_nobg
"""

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
NEUTRAL = (128, 128, 128)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data/processed_balanced")
    parser.add_argument("--dst", default="data/processed_nobg")
    parser.add_argument("--bg", default="gray", choices=["gray", "white", "black"])
    args = parser.parse_args()

    try:
        from rembg import new_session, remove
    except ImportError:
        raise SystemExit("Missing package: pip install rembg onnxruntime")

    fill = {"gray": NEUTRAL, "white": (255, 255, 255), "black": (0, 0, 0)}[args.bg]
    src, dst = Path(args.src), Path(args.dst)
    images = [p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT]
    if not images:
        raise SystemExit(f"No image under {src}")

    session = new_session("u2net")          # model downloaded on first call
    ok = fail = 0
    for path in tqdm(images, desc="background removal"):
        out = dst / path.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(path) as img:
                rgba = remove(img.convert("RGB"), session=session)
            canvas = Image.new("RGB", rgba.size, fill)
            canvas.paste(rgba, mask=rgba.split()[3])   # composite via alpha
            canvas.save(out.with_suffix(".jpg"), "JPEG", quality=90)
            ok += 1
        except Exception as exc:                       # stubborn image
            with Image.open(path) as img:              # fallback: raw copy
                img.convert("RGB").save(out.with_suffix(".jpg"), "JPEG", quality=90)
            fail += 1
            if fail <= 3:
                print(f"  fallback {path.name}: {exc}")

    print(f"\n{ok} images cut out | {fail} fallback -> {dst}/")
    print("Next step:")
    print(f"  python scripts/train.py --set data.root={dst.as_posix()} "
          "--set paths.checkpoints=models/checkpoints_nobg "
          "--set paths.reports=reports_nobg")


if __name__ == "__main__":
    main()
