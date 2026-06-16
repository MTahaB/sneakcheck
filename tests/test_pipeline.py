"""Pipeline tests: generation, dataset, model, verdict, API."""

import random

import pytest
import torch
from PIL import Image

from sneakcheck.data.demo import generate_sample
from sneakcheck.data.synthetic import make_synthetic_fake
from sneakcheck.inference.predictor import decide_verdict
from sneakcheck.models.gradcam import compute_gradcam
from sneakcheck.models.network import SneakerAuthNet, save_checkpoint


@pytest.fixture(scope="session")
def tiny_model():
    return SneakerAuthNet(backbone="efficientnet_b0", pretrained=False,
                          num_models=3).eval()


def test_demo_generator_produces_valid_images():
    rng = random.Random(0)
    real, meta_real = generate_sample(rng, is_fake=False)
    fake, meta_fake = generate_sample(rng, is_fake=True)
    assert real.size == (512, 512) and real.mode == "RGB"
    assert fake.size == (512, 512)
    assert meta_real.defects == []
    assert 1 <= len(meta_fake.defects) <= 3


def test_synthetic_fake_keeps_size():
    rng = random.Random(1)
    base, _ = generate_sample(rng, is_fake=False)
    out = make_synthetic_fake(base, rng)
    assert out.size == base.size


def test_dataset_scan_and_loading(tmp_path):
    from sneakcheck.data.dataset import SneakerDataset

    rng = random.Random(2)
    for split in ("train", "val"):
        for label, is_fake in (("authentic", False), ("counterfeit", True)):
            for model in ("jordan1", "dunk"):
                img, _ = generate_sample(rng, is_fake=is_fake, model=model)
                dest = tmp_path / split / label / model
                dest.mkdir(parents=True, exist_ok=True)
                img.save(dest / "img.jpg")
    ds = SneakerDataset(tmp_path, "train", image_size=128)
    assert len(ds) == 4
    assert ds.model_classes == ["dunk", "jordan1"]
    tensor, auth_y, model_y = ds[0]
    assert tensor.shape == (3, 128, 128)
    assert auth_y in (0, 1) and model_y in (0, 1)


def test_model_forward_and_gradcam(tiny_model):
    x = torch.randn(2, 3, 224, 224)
    auth_logits, model_logits = tiny_model(x)
    assert auth_logits.shape == (2, 2)
    assert model_logits.shape == (2, 3)
    cams = compute_gradcam(tiny_model, x)
    assert cams.shape == (2, 224, 224)
    assert float(cams.min()) >= 0.0 and float(cams.max()) <= 1.0


def test_verdict_thresholds():
    assert decide_verdict(0.05, 0.35, 0.65)[0] == "authentic"
    assert decide_verdict(0.50, 0.35, 0.65)[0] == "uncertain"
    assert decide_verdict(0.93, 0.35, 0.65)[0] == "counterfeit"
    verdict, confidence = decide_verdict(0.99, 0.35, 0.65)
    assert verdict == "counterfeit" and confidence > 0.9


def test_api_predict(tmp_path, monkeypatch, tiny_model):
    import io

    from fastapi.testclient import TestClient

    ckpt = tmp_path / "best.pt"
    save_checkpoint(tiny_model, ckpt, image_size=224,
                    model_classes=["airmax90", "dunk", "jordan1"],
                    temperature=1.3)
    monkeypatch.setenv("SNEAKCHECK_CKPT", str(ckpt))

    from app.main import app

    rng = random.Random(3)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["model_loaded"] is True

        files = []
        for i in range(2):
            img, _ = generate_sample(rng, is_fake=bool(i))
            buf = io.BytesIO()
            img.save(buf, "JPEG")
            files.append(("files", (f"photo{i}.jpg", buf.getvalue(), "image/jpeg")))
        resp = client.post("/api/predict", files=files, data={"explain": "true"})
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["verdict"] in ("authentic", "uncertain", "counterfeit")
        assert 0.0 <= data["fake_probability"] <= 1.0
        assert len(data["per_image"]) == 2
        assert data["per_image"][0]["heatmap"].startswith("data:image/png;base64,")
        assert len(data["model_top"]) == 3


def test_api_rejects_non_image(tmp_path, monkeypatch, tiny_model):
    from fastapi.testclient import TestClient

    ckpt = tmp_path / "best.pt"
    save_checkpoint(tiny_model, ckpt, image_size=224, model_classes=[])
    monkeypatch.setenv("SNEAKCHECK_CKPT", str(ckpt))
    from app.main import app

    with TestClient(app) as client:
        resp = client.post("/api/predict",
                           files=[("files", ("x.txt", b"not an image", "text/plain"))])
        assert resp.status_code == 415
