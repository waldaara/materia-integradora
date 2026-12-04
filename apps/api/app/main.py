"""API de la demo: recibe una imagen y devuelve la predicción de cada modelo."""

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from .inference import ROOT, Ensemble

WEB_DIR = Path(os.getenv("WEB_DIR", ROOT / "apps" / "web"))
MAX_BYTES = 20 * 2**20


@asynccontextmanager
async def lifespan(app):
    app.state.ensemble = Ensemble()
    yield


app = FastAPI(title="Detección de anomalías en tapas", lifespan=lifespan)


@app.get("/api/models")
def models():
    return app.state.ensemble.info()


@app.post("/api/predict")
async def predict(file: UploadFile):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "La imagen supera 20 MB.")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "El archivo no es una imagen válida.")
    results = await run_in_threadpool(app.state.ensemble.predict, image)
    return dict(width=image.width, height=image.height, results=results)


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
