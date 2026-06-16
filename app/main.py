"""SneakCheck API — multi-photo analysis of a sneaker pair.

Run with:
    uvicorn app.main:app --reload
then open http://127.0.0.1:8000

The checkpoint is loaded from models/checkpoints/best.pt (override with the
SNEAKCHECK_CKPT environment variable).
"""

from __future__ import annotations

import base64
import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sneakcheck.config import load_config  # noqa: E402
from sneakcheck.inference.predictor import SneakerPredictor  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_IMAGES = 8
MAX_BYTES = 12 * 1024 * 1024  # 12 Mo par image

VERDICT_LABELS = {
    "authentic": "Likely authentic",
    "uncertain": "Uncertain — manual review advised",
    "counterfeit": "Likely counterfeit",
}


def _checkpoint_path() -> Path:
    return Path(os.environ.get("SNEAKCHECK_CKPT",
                               ROOT / "models" / "checkpoints" / "best.pt"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    ckpt = _checkpoint_path()
    app.state.predictor = None
    if ckpt.exists():
        app.state.predictor = SneakerPredictor(
            ckpt,
            authentic_below=cfg.inference.thresholds.authentic_below,
            fake_above=cfg.inference.thresholds.fake_above,
        )
        print(f"Model loaded: {ckpt} "
              f"(backbone {app.state.predictor.model.backbone_name}, "
              f"T={app.state.predictor.temperature:.2f})")
    else:
        print(f"⚠️ Checkpoint not found ({ckpt}) — train a model "
              "(python scripts/train.py). The API starts anyway.")
    yield


app = FastAPI(title="SneakCheck", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    predictor: SneakerPredictor | None = app.state.predictor
    info = {"status": "ok", "model_loaded": predictor is not None}
    if predictor:
        info.update({
            "backbone": predictor.model.backbone_name,
            "temperature": round(predictor.temperature, 3),
            "image_size": predictor.image_size,
            "model_classes": predictor.model_classes,
            "val_metrics": {k: round(v, 4) for k, v in predictor.metrics.items()
                            if isinstance(v, (int, float))},
        })
    return info


async def _read_uploads(files: list[UploadFile]) -> tuple[list[Image.Image], list[str]]:
    """Validate and decode uploaded images (shared by predict + authenticate)."""
    if not files:
        raise HTTPException(400, "No image received.")
    if len(files) > MAX_IMAGES:
        raise HTTPException(400, f"At most {MAX_IMAGES} photos per analysis.")
    images: list[Image.Image] = []
    names: list[str] = []
    for upload in files:
        raw = await upload.read()
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, f"{upload.filename} exceeds 12 MB.")
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(415, f"{upload.filename} is not a readable image.")
        images.append(img.convert("RGB"))
        names.append(upload.filename or f"photo_{len(names) + 1}")
    return images, names


@app.post("/api/predict")
async def predict(files: list[UploadFile] = File(...),
                  explain: bool = Form(True)):
    predictor: SneakerPredictor | None = app.state.predictor
    if predictor is None:
        raise HTTPException(503, "No model loaded: run "
                                 "`python scripts/train.py` then restart the API.")
    images, names = await _read_uploads(files)
    result = predictor.predict(images, filenames=names, explain=explain)

    return {
        "verdict": result.verdict,
        "verdict_label": VERDICT_LABELS[result.verdict],
        "fake_probability": result.fake_probability,
        "confidence": result.confidence,
        "n_images": result.n_images,
        "model_top": [{"model": name, "probability": prob}
                      for name, prob in result.model_top],
        "per_image": [
            {
                "filename": item.filename,
                "fake_probability": item.fake_probability,
                "heatmap": ("data:image/png;base64,"
                            + base64.b64encode(item.heatmap_png).decode())
                if item.heatmap_png else None,
            }
            for item in result.per_image
        ],
        "disclaimer": ("Decision-support tool trained on a limited dataset: "
                       "it does not replace professional authentication."),
    }


AGENT_VERDICT_LABELS = {
    "likely_authentic": "Likely authentic",
    "uncertain": "Uncertain — human review recommended",
    "likely_counterfeit": "Likely counterfeit",
}


def _run_investigation(predictor, images, names):
    """Blocking: CNN assessment + bounded agent. Runs in a threadpool."""
    from groq import Groq

    from sneakcheck.agent import AuthenticationAgent

    result = predictor.predict(images, filenames=names, explain=False)
    cnn = {
        "fake_probability": result.fake_probability,
        "verdict": result.verdict,
        "per_image": [round(i.fake_probability, 3) for i in result.per_image],
        "model_top": result.model_top,
    }
    return AuthenticationAgent(Groq(), images, cnn).run()


@app.post("/api/authenticate")
async def authenticate(files: list[UploadFile] = File(...)):
    """Escalate to the bounded agent for an evidence-based, cited report."""
    predictor: SneakerPredictor | None = app.state.predictor
    if predictor is None:
        raise HTTPException(503, "No model loaded.")
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(503, "Agent unavailable: GROQ_API_KEY is not set on the server.")
    try:
        import groq  # noqa: F401
    except ImportError:
        raise HTTPException(503, "Agent unavailable: `pip install groq`.")

    images, names = await _read_uploads(files)
    try:
        report = await run_in_threadpool(_run_investigation, predictor, images, names)
    except Exception as exc:  # noqa: BLE001 - surface a clean message to the UI
        msg = str(exc)
        if "per day" in msg.lower() or "tpd" in msg.lower():
            raise HTTPException(429, "Groq daily quota reached — try again later.")
        raise HTTPException(502, f"Agent error: {msg[:160]}")

    payload = report.to_dict()
    payload["verdict_label"] = AGENT_VERDICT_LABELS.get(report.verdict, report.verdict)
    return payload
