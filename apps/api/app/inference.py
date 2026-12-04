"""Carga de los cuatro modelos congelados e inferencia sobre una imagen."""

import base64
import hashlib
import io
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms.functional import pil_to_tensor
from torchvision.transforms.v2 import Normalize

from anomalib.models import Dinomaly, Draem, EfficientAd, Patchcore

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", ROOT / "results"))
WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", ROOT / "artifacts" / "runs"))
SELECTION = Path(os.getenv("MODELS_FILE", ROOT / "apps" / "api" / "models.json"))
DEVICE = torch.device(os.getenv("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))

MODELS = {
    "patchcore": ("PatchCore", Patchcore),
    "efficientad-s": ("EfficientAD-S", EfficientAd),
    "dinomaly": ("Dinomaly", Dinomaly),
    "draem-ref": ("DRAEM-Ref", Draem),
}


def build_model(cfg):
    """Replica build_model de notebooks/shared/experiment.ipynb sin los datos de entrenamiento."""
    cls = MODELS[cfg["model"]][1]
    args = {"image_size": (cfg["resize"], cfg["resize"])}
    if cfg["crop"]:
        args["crop_size"] = cfg["crop"]
    transform = cls.configure_pre_processor(**args).transform
    params = dict(cfg["params"])
    # Los directorios auxiliares solo se usan al entrenar; uno vacío evita descargar DTD e Imagenette.
    empty = tempfile.mkdtemp()
    if cls is Draem:
        params["dtd_dir"] = empty
    if cls is EfficientAd:
        params["imagenet_dir"] = empty
    model = cls(**params, pre_processor=False, post_processor=False, evaluator=False, visualizer=False)
    return model, transform


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Detector:
    def __init__(self, name, run_id):
        self.name, self.run_id = name, run_id
        self.label = MODELS[name][0]
        run = RESULTS_DIR / "runs" / run_id
        record = json.loads((run / "record.json").read_text(encoding="utf-8"))
        self.cfg, self.seed = record["config"], record["seed"]
        self.threshold = json.loads((run / "threshold.json").read_text())["value"]
        self.expected_sha = record.get("weights_sha256")
        self.model = self.transform = None
        self.error = None

    def load(self):
        weights = WEIGHTS_DIR / self.run_id / "weights.pt"
        try:
            if not weights.is_file():
                raise FileNotFoundError(f"No se encontró {weights}")
            if self.expected_sha and sha256(weights) != self.expected_sha:
                raise ValueError("La huella de weights.pt no coincide con el registro de la corrida.")
            model, self.transform = build_model(self.cfg)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            self.model = model.eval().to(DEVICE)
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"

    def info(self):
        return dict(
            name=self.name, label=self.label, run_id=self.run_id, seed=self.seed,
            threshold=self.threshold, ready=self.model is not None, error=self.error,
        )

    @torch.inference_mode()
    def predict(self, image):
        if self.model is None:
            return dict(self.info(), error=self.error or "Modelo no cargado")
        pixels = tv_tensors.Image(pil_to_tensor(image).float() / 255)
        batch = self.transform(pixels).unsqueeze(0).to(DEVICE)
        start = time.perf_counter()
        output = self.model(batch)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        score = float(output.pred_score.item())
        # La imagen que ve el modelo, sin normalizar: mismo redimensionado y recorte.
        steps = getattr(self.transform, "transforms", [self.transform])
        view = pixels
        for step in steps:
            if not isinstance(step, Normalize):
                view = step(view)
        view = view.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        amap = output.anomaly_map.float().reshape(1, 1, *output.anomaly_map.shape[-2:])
        amap = F.interpolate(amap, size=view.shape[:2], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return dict(
            self.info(), score=score, defective=score >= self.threshold,
            ms=round(1000 * elapsed, 1), heatmap=heatmap(view, amap, self.threshold),
            mask=mask(view, amap, self.threshold), mask_ratio=float((amap >= self.threshold).mean()),
        )


def to_data_url(array):
    buffer = io.BytesIO()
    Image.fromarray((array.clip(0, 1) * 255).astype(np.uint8)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def heatmap(view, amap, threshold):
    # Escala relativa al umbral de imagen: 1 equivale a alcanzar el umbral.
    level = np.clip(amap / threshold if threshold > 0 else amap, 0, 1)
    color = colormaps["jet"](level)[..., :3]
    alpha = (0.6 * level)[..., None]
    return to_data_url(view * (1 - alpha) + color * alpha)


def mask(view, amap, threshold):
    region = (amap >= threshold)[..., None]
    red = np.array([1.0, 0.1, 0.1])
    return to_data_url(np.where(region, 0.45 * view + 0.55 * red, 0.6 * view))


class Ensemble:
    def __init__(self):
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        self.detectors = [Detector(name, run_id) for name, run_id in selection.items()]
        for detector in self.detectors:
            detector.load()
        self.pool = ThreadPoolExecutor(max_workers=len(self.detectors))

    def info(self):
        return dict(device=str(DEVICE), models=[d.info() for d in self.detectors])

    def predict(self, image):
        def run(detector):
            try:
                return detector.predict(image)
            except Exception as error:
                return dict(detector.info(), error=f"{type(error).__name__}: {error}")

        return list(self.pool.map(run, self.detectors))
