"""Evaluate the checkpoint on the test set + generate visuals.

Produces in reports/:
  * test_metrics.txt        — accuracy, precision, recall, F1, ROC-AUC
  * confusion_matrix.png
  * roc_curve.png
  * gradcam_samples.png     — grid of examples with Grad-CAM heatmaps

Usage:
    python scripts/evaluate.py [--checkpoint models/checkpoints/best.pt] [--split test]
"""

import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from sneakcheck.config import load_config  # noqa: E402
from sneakcheck.data.dataset import AUTH_CLASSES, SneakerDataset  # noqa: E402
from sneakcheck.models.gradcam import compute_gradcam, overlay_heatmap  # noqa: E402
from sneakcheck.models.network import load_checkpoint  # noqa: E402
from sneakcheck.training.metrics import (  # noqa: E402
    binary_metrics,
    plot_confusion,
    plot_roc,
)


def gradcam_grid(model, dataset: SneakerDataset, device, path: Path,
                 n: int = 12) -> None:
    """Grid of test images with Grad-CAM overlay (counterfeit class)."""
    rng = np.random.default_rng(0)
    picks = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    for ax, idx in zip(axes.flat, picks):
        tensor, auth_y, _ = dataset[int(idx)]
        batch = tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _ = model(batch)
            p_fake = float(F.softmax(logits, 1)[0, 1])
        cam = compute_gradcam(model, batch)[0].cpu().numpy()
        with Image.open(dataset.samples[int(idx)].path) as img:
            vis = overlay_heatmap(img.convert("RGB").resize((320, 320)),
                                  cam, alpha=0.5)
        truth = AUTH_CLASSES[auth_y]
        ax.imshow(vis)
        ax.set_title(f"actual: {truth}\np(fake) = {p_fake:.2f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Grad-CAM — regions pushing toward \"counterfeit\"")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default="models/checkpoints/best.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_checkpoint(args.checkpoint, str(device))
    temperature = payload.get("temperature", 1.0)

    dataset = SneakerDataset(cfg.data.root, args.split, payload["image_size"],
                             train_augment=False,
                             model_classes=payload.get("model_classes", []))
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.data.batch_size,
                                         num_workers=cfg.data.num_workers)

    probs, labels = [], []
    model_correct = model_total = 0
    with torch.no_grad():
        for images, auth_y, model_y in tqdm(loader, desc=f"eval {args.split}"):
            auth_logits, model_logits = model(images.to(device))
            probs.append(F.softmax(auth_logits / temperature, 1)[:, 1].cpu())
            labels.append(auth_y)
            if model_logits is not None:
                mask = model_y >= 0
                if mask.any():
                    pred = model_logits[mask.to(device)].argmax(1).cpu()
                    model_correct += int((pred == model_y[mask]).sum())
                    model_total += int(mask.sum())

    probs = torch.cat(probs).numpy()
    labels = torch.cat(labels).numpy()
    stats = binary_metrics(labels, probs)
    if model_total:
        stats["model_id_accuracy"] = round(model_correct / model_total, 4)

    report_dir = Path(cfg.paths.reports)
    report_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion(labels, probs, report_dir / "confusion_matrix.png")
    plot_roc(labels, probs, report_dir / "roc_curve.png")
    gradcam_grid(model, dataset, device, report_dir / "gradcam_samples.png")

    lines = [f"Evaluation split={args.split} | n={len(dataset)} | "
             f"checkpoint={args.checkpoint} | T={temperature:.3f}", ""]
    lines += [f"  {k:20s} {v:.4f}" for k, v in stats.items()]
    text = "\n".join(lines)
    print("\n" + text)
    (report_dir / "test_metrics.txt").write_text(text, encoding="utf-8")
    (report_dir / "test_metrics.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nPlots and metrics in {report_dir}/")


if __name__ == "__main__":
    main()
