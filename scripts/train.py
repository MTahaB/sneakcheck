"""Train the counterfeit detector.

Usage:
    python scripts/train.py
    python scripts/train.py --set train.epochs_finetune=20 --set model.backbone=convnext_tiny
"""

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

import torch

from sneakcheck.config import load_config
from sneakcheck.data.dataset import SneakerDataset
from sneakcheck.models.network import SneakerAuthNet
from sneakcheck.training.trainer import Trainer, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="YAML path (default: configs/default.yaml)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="one-off override, e.g. --set train.epochs_head=1")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = SneakerDataset(cfg.data.root, "train", cfg.data.image_size)
    val_ds = SneakerDataset(cfg.data.root, "val", cfg.data.image_size,
                            model_classes=train_ds.model_classes)
    print(f"Model classes: {train_ds.model_classes or '(none — head disabled)'}")
    print(f"Train split distribution: {train_ds.class_counts()}")

    model = SneakerAuthNet(
        backbone=cfg.model.backbone,
        pretrained=cfg.model.pretrained,
        num_models=len(train_ds.model_classes),
        dropout=cfg.model.dropout,
    )
    trainer = Trainer(model, cfg, train_ds, val_ds, device,
                      checkpoint_dir=Path(cfg.paths.checkpoints),
                      report_dir=Path(cfg.paths.reports))
    trainer.fit()
    print("\nNext steps:")
    print("  python scripts/evaluate.py        # metrics on the test set")
    print("  uvicorn app.main:app --reload     # launch the web app")


if __name__ == "__main__":
    main()
