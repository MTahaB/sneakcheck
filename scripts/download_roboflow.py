"""Download a real/fake dataset from Roboflow Universe.

Example: the public "original-or-fake-shoes" dataset (authentic vs counterfeit
Air Force 1 and Jordan 1). Requires a free API key:
https://app.roboflow.com -> Settings -> API Key, then:

    pip install roboflow
    set ROBOFLOW_API_KEY=xxxxx          (PowerShell: $env:ROBOFLOW_API_KEY="xxxxx")
    python scripts/download_roboflow.py

Classes containing "fake" go to counterfeit/, the rest to authentic/, with the
model inferred from the class name.
"""

import _bootstrap  # noqa: F401

import argparse
import os
import shutil
from pathlib import Path


def guess_bucket(class_name: str) -> tuple[str, str]:
    lowered = class_name.lower().replace("-", " ").replace("_", " ")
    label = "counterfeit" if "fake" in lowered or "replica" in lowered else "authentic"
    if "force" in lowered or "af1" in lowered:
        model = "airforce1"
    elif "jordan" in lowered:
        model = "jordan1"
    elif "dunk" in lowered:
        model = "dunk"
    elif "max" in lowered:
        model = "airmax"
    else:
        model = "unknown"
    return label, model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default="ggdgdsgdg")
    parser.add_argument("--project", default="original-or-fake-shoes")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY"))
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("Missing key: --api-key or ROBOFLOW_API_KEY env var")
    try:
        from roboflow import Roboflow
    except ImportError:
        raise SystemExit("Missing package: pip install roboflow")

    rf = Roboflow(api_key=args.api_key)
    project = rf.workspace(args.workspace).project(args.project)
    dataset = project.version(args.version).download("folder")
    src = Path(dataset.location)
    print(f"Downloaded to {src}")

    out_root = Path(args.out)
    moved = 0
    # "folder" format: <loc>/{train,valid,test}/<class>/*.jpg
    for split_dir in src.iterdir():
        if not split_dir.is_dir():
            continue
        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue
            label, model = guess_bucket(class_dir.name)
            dest = out_root / label / model
            dest.mkdir(parents=True, exist_ok=True)
            for img in class_dir.iterdir():
                if img.is_file():
                    shutil.copy2(img, dest / f"rf_{split_dir.name}_{img.name}")
                    moved += 1
    print(f"{moved} images sorted under {out_root}/ "
          "-> run: python scripts/prepare_dataset.py")


if __name__ == "__main__":
    main()
