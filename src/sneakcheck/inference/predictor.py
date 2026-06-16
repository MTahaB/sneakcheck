"""Multi-photo predictor with aggregation and a 3-level verdict.

Like legit-check apps (CheckCheck, Legit App), we expect several photos of
the same pair (side profile, swoosh, tongue label, size tag, sole, box).
Each photo gets a score, then:

    p_aggregated = 0.6 * mean + 0.4 * max

The "max" term reflects how authenticators reason: a single clearly
counterfeit detail condemns the pair, even if the other angles look fine.
The mean dampens the noise of one bad photo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..data.dataset import build_transforms
from ..models.gradcam import compute_gradcam, heatmap_png_bytes
from ..models.network import load_checkpoint

VERDICTS = ("authentic", "uncertain", "counterfeit")


@dataclass
class ImageResult:
    filename: str
    fake_probability: float
    heatmap_png: bytes | None = None


@dataclass
class PredictionResult:
    verdict: str                      # authentic | uncertain | counterfeit
    fake_probability: float           # aggregated score [0, 1]
    confidence: float                 # distance from the uncertainty band
    n_images: int
    per_image: list[ImageResult] = field(default_factory=list)
    model_top: list[tuple[str, float]] = field(default_factory=list)


def decide_verdict(p_fake: float, authentic_below: float,
                   fake_above: float) -> tuple[str, float]:
    if p_fake < authentic_below:
        verdict = "authentic"
        confidence = (authentic_below - p_fake) / authentic_below
    elif p_fake > fake_above:
        verdict = "counterfeit"
        confidence = (p_fake - fake_above) / (1 - fake_above)
    else:
        verdict = "uncertain"
        mid = (authentic_below + fake_above) / 2
        half = (fake_above - authentic_below) / 2
        confidence = 1 - abs(p_fake - mid) / half if half > 0 else 0.0
    return verdict, round(min(1.0, max(0.0, confidence)), 3)


class SneakerPredictor:
    def __init__(self, checkpoint_path: str | Path, device: str | None = None,
                 authentic_below: float = 0.35, fake_above: float = 0.65) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, payload = load_checkpoint(checkpoint_path, str(self.device))
        self.temperature: float = float(payload.get("temperature", 1.0))
        self.model_classes: list[str] = payload.get("model_classes", [])
        self.image_size: int = int(payload.get("image_size", 224))
        self.metrics: dict = payload.get("metrics", {})
        self.transform = build_transforms(self.image_size, train=False)
        self.authentic_below = authentic_below
        self.fake_above = fake_above

    # ------------------------------------------------------------------

    def _prepare_batch(self, images: list[Image.Image]) -> torch.Tensor:
        tensors = [self.transform(img.convert("RGB")) for img in images]
        return torch.stack(tensors).to(self.device)

    @torch.no_grad()
    def _forward(self, batch: torch.Tensor):
        auth_logits, model_logits = self.model(batch)
        fake_probs = F.softmax(auth_logits / self.temperature, dim=1)[:, 1]
        model_probs = (F.softmax(model_logits, dim=1)
                       if model_logits is not None else None)
        return fake_probs.cpu().numpy(), (
            model_probs.cpu().numpy() if model_probs is not None else None)

    def predict(self, images: list[Image.Image],
                filenames: list[str] | None = None,
                explain: bool = False) -> PredictionResult:
        if not images:
            raise ValueError("No image provided")
        filenames = filenames or [f"photo_{i + 1}" for i in range(len(images))]
        batch = self._prepare_batch(images)
        fake_probs, model_probs = self._forward(batch)

        aggregated = float(0.6 * fake_probs.mean() + 0.4 * fake_probs.max())
        verdict, confidence = decide_verdict(
            aggregated, self.authentic_below, self.fake_above)

        per_image: list[ImageResult] = []
        heatmaps: list[bytes | None] = [None] * len(images)
        if explain:
            cams = compute_gradcam(self.model, batch).cpu().numpy()
            # scale overlay opacity by each photo's fake probability, so an
            # authentic photo stays cold instead of highlighting the background
            heatmaps = [
                heatmap_png_bytes(img, cam,
                                  intensity=float(min(1.0, 0.18 + 0.9 * prob)))
                for img, cam, prob in zip(images, cams, fake_probs)
            ]
        for name, prob, heat in zip(filenames, fake_probs, heatmaps):
            per_image.append(ImageResult(filename=name,
                                         fake_probability=round(float(prob), 4),
                                         heatmap_png=heat))

        model_top: list[tuple[str, float]] = []
        if model_probs is not None and self.model_classes:
            mean_probs = model_probs.mean(axis=0)
            order = np.argsort(mean_probs)[::-1][:3]
            model_top = [(self.model_classes[i], round(float(mean_probs[i]), 4))
                         for i in order]

        return PredictionResult(
            verdict=verdict,
            fake_probability=round(aggregated, 4),
            confidence=confidence,
            n_images=len(images),
            per_image=per_image,
            model_top=model_top,
        )
