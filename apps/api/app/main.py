"""API de la demo: recibe una imagen y devuelve la predicción de cada modelo."""

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from . import study
from .inference import RESULTS_DIR, ROOT, Ensemble

WEB_DIR = Path(os.getenv("WEB_DIR", ROOT / "apps" / "web"))
MAX_BYTES = 20 * 2**20


@asynccontextmanager
async def lifespan(app):
    app.state.ensemble = Ensemble()
    hashes = {d.dataset_hash for d in app.state.ensemble.detectors if d.dataset_hash}
    app.state.study = study.load(RESULTS_DIR, hashes.pop()) if len(hashes) == 1 else None
    yield


app = FastAPI(title="Detección de anomalías en tapas", lifespan=lifespan)


@app.middleware("http")
async def revalidate(request, call_next):
    # La página no se compila ni versiona sus archivos: el navegador debe revalidarlos tras cada cambio.
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.get("/api/models")
def models():
    return app.state.ensemble.info()


@app.get("/api/study")
def results():
    if app.state.study is None:
        raise HTTPException(404, "Las corridas elegidas no comparten un mismo conjunto de datos.")
    return app.state.study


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
