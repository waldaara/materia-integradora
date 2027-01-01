"""Carga de los modelos congelados e inferencia sobre una imagen."""

import base64
import csv
import hashlib
import io
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms.functional import pil_to_tensor
from torchvision.transforms.v2 import Compose, Normalize, Resize

from anomalib.data import InferenceBatch
from anomalib.models import Dinomaly, Draem, EfficientAd, Patchcore, Supersimplenet

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", ROOT / "results"))
WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", ROOT / "artifacts" / "runs"))
SELECTION = Path(os.getenv("MODELS_FILE", ROOT / "apps" / "api" / "models.json"))
# Valor inicial en la página: fracción de píxeles más altos que forman la máscara sin mapa calibrado.
MASK_FRACTION = float(os.getenv("MASK_FRACTION", "0.02"))
# Valor inicial en la página: probabilidad por píxel a partir de la cual un segmentador marca defecto.
PIXEL_PROBABILITY = float(os.getenv("PIXEL_PROBABILITY", "0.5"))
DEVICE = torch.device(os.getenv("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))

SEGMENTERS = {
    "unet": smp.Unet,
    "deeplabv3plus": smp.DeepLabV3Plus,
    "segformer": smp.Segformer,
    "upernet": smp.UPerNet,
}

# Nombre visible, clase, si aprende de las defectuosas de TRAIN y una descripción breve.
MODELS = {
    "patchcore": ("PatchCore", Patchcore, False, "Banco de memoria de parches de una WRN50 preentrenada."),
    "efficientad-s": ("EfficientAD-S", EfficientAd, False, "Destilación profesor-alumno con autocodificador."),
    "dinomaly": ("Dinomaly", Dinomaly, False, "Reconstrucción de rasgos DINOv2 con un ViT."),
    "draem-ref": ("DRAEM-Ref", Draem, False, "Reconstrucción y segmentación con anomalías sintéticas."),
    "supersimplenet": ("SuperSimpleNet", Supersimplenet, False, "Anomalías sintéticas en el espacio de rasgos."),
    "supersimplenet-sup": ("SuperSimpleNet-sup", Supersimplenet, True, "SuperSimpleNet entrenado también con defectos reales y sus máscaras."),
    "unet": ("U-Net", SEGMENTERS["unet"], True, "Segmentador con codificador ResNet-34."),
    "deeplabv3plus": ("DeepLabV3+", SEGMENTERS["deeplabv3plus"], True, "Segmentador con codificador ResNet-50 y convoluciones dilatadas."),
    "segformer": ("SegFormer", SEGMENTERS["segformer"], True, "Segmentador con codificador transformer MiT-B2."),
    "upernet": ("UPerNet", SEGMENTERS["upernet"], True, "Segmentador con codificador ConvNeXt-T."),
}


# Variantes de E9: misma arquitectura con otra resolución, lote o aumento. Se eligieron en VAL después de
# haber visto TEST en E1 y E8, así que la página las muestra aparte y como no confirmadas.
VARIANTS = {
    "unet-r768-aug": ("unet", "U-Net", "768 px, lote 4 y aumento de datos."),
    "upernet-r512-b4-aug": ("upernet", "UPerNet", "512 px, lote 4 y aumento de datos."),
    "segformer-r512-aug": ("segformer", "SegFormer", "512 px y aumento de datos."),
    "deeplabv3plus-r512-aug": ("deeplabv3plus", "DeepLabV3+", "512 px y aumento de datos."),
    "dinomaly-r672": ("dinomaly", "Dinomaly", "672 px con recorte central de 588."),
    "patchcore-r512": ("patchcore", "PatchCore", "512 px."),
}


class Segmenter(torch.nn.Module):
    """Mismo módulo que Segmenter en notebooks/shared/experiment.ipynb, solo para inferencia."""

    def __init__(self, architecture, **params):
        super().__init__()
        # Los pesos ImageNet se reemplazan por los entrenados: no hace falta descargarlos.
        params["encoder_weights"] = None
        self.model = SEGMENTERS[architecture](classes=1, **params)

    def forward(self, images):
        maps = self.model(images).sigmoid()[:, 0]
        return InferenceBatch(pred_score=maps.flatten(1).amax(1), anomaly_map=maps)


def build_model(cfg):
    """Replica build_model de notebooks/shared/experiment.ipynb sin los datos de entrenamiento."""
    name = cfg["model"]
    if name in SEGMENTERS:
        transform = Compose([
            Resize((cfg["resize"], cfg["resize"]), antialias=True),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return Segmenter(name, **cfg["params"]), transform
    cls = MODELS[name][1]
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


def test_metrics(dataset_hash):
    """Media entre semillas en TEST de cada modelo, leída de los resúmenes de los estudios."""
    found = {}
    study = RESULTS_DIR / "studies" / dataset_hash
    for summary in (study / "summary.csv", study / "supervision" / "summary.csv"):
        if not summary.is_file():
            continue
        with summary.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                found.setdefault(row["model"], {})[row["variable"]] = float(row["mean"])
    # Las variantes de E9 se resumen en formato ancho, una fila por modelo y condición.
    training = study / "training" / "summary.csv"
    if training.is_file():
        with training.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["condition"] in VARIANTS:
                    found[row["condition"]] = {k[:-5]: float(v) for k, v in row.items() if k.endswith("_mean") and v}
    keys = ("image_auroc", "f1", "pixel_ap", "au_pro")
    return {model: {k: values.get(k) for k in keys} for model, values in found.items()}


class Detector:
    def __init__(self, name, run_id):
        self.name, self.run_id = name, run_id
        self.variant = name in VARIANTS
        self.base = VARIANTS[name][0] if self.variant else name
        self.label, _, self.supervised, self.description = MODELS[self.base]
        if self.variant:
            self.label, self.description = VARIANTS[name][1], f"{self.description} Variante E9: {VARIANTS[name][2]}"
        run = RESULTS_DIR / "runs" / run_id
        record = json.loads((run / "record.json").read_text(encoding="utf-8"))
        self.cfg, self.seed = record["config"], record["seed"]
        self.dataset_hash = record.get("dataset_hash")
        self.threshold = json.loads((run / "threshold.json").read_text())["value"]
        self.expected_sha = record.get("weights_sha256")
        # Los segmentadores dan probabilidades por píxel; el resto, puntuaciones sin escala común.
        self.calibrated = self.base in SEGMENTERS
        # Estos modelos puntúan con una probabilidad; PatchCore, EfficientAD y Dinomaly, con una distancia.
        self.probability = self.base in SEGMENTERS or MODELS[self.base][1] in (Draem, Supersimplenet)
        self.metrics = None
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
            name=self.name, base=self.base, variant=self.variant, label=self.label, run_id=self.run_id, seed=self.seed,
            supervised=self.supervised, description=self.description, threshold=self.threshold,
            resize=self.cfg["resize"], crop=self.cfg["crop"], calibrated=self.calibrated,
            metrics=self.metrics, ready=self.model is not None, error=self.error,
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
        defective = score >= self.threshold
        if self.calibrated:
            # La probabilidad ya está en [0, 1]: se envía tal cual.
            level = amap.clip(0, 1)
        else:
            # Normalización por imagen: muestra dónde mira más el modelo aunque su mapa esté saturado.
            level = (amap - amap.min()) / max(float(amap.max() - amap.min()), 1e-12)
        # La página colorea el mapa y recalcula la máscara en el navegador a partir de este nivel en 8 bits.
        return dict(
            self.info(), score=score, defective=defective, ms=round(1000 * elapsed, 1),
            margin=margin(score, self.threshold, self.probability),
            view=view, level=to_data_url(level),
        )


def margin(score, threshold, probability):
    """Distancia al umbral en órdenes de magnitud, comparable entre modelos con escalas distintas.

    Para una probabilidad se comparan sus odds, porque cerca de 1 el cociente directo apenas cambia.
    """
    if probability:
        score, threshold = (float(np.clip(v, 1e-7, 1 - 1e-7)) for v in (score, threshold))
        return float(np.log10(score / (1 - score)) - np.log10(threshold / (1 - threshold)))
    if score > 0 and threshold > 0:
        return float(np.log10(score / threshold))
    return float(np.sign(score - threshold))


def to_data_url(array, jpeg=False):
    """Imagen en base64: JPEG para la vista RGB, que pesa mucho menos, y PNG sin pérdida para el mapa."""
    buffer = io.BytesIO()
    picture = Image.fromarray(np.rint(array.clip(0, 1) * 255).astype(np.uint8))
    if jpeg:
        picture.save(buffer, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    picture.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class Ensemble:
    def __init__(self):
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        self.detectors = [Detector(name, run_id) for name, run_id in selection.items()]
        hashes = {d.dataset_hash for d in self.detectors if d.dataset_hash}
        metrics = test_metrics(hashes.pop()) if len(hashes) == 1 else {}
        for detector in self.detectors:
            detector.metrics = metrics.get(detector.name)
            detector.load()
        self.pool = ThreadPoolExecutor(max_workers=len(self.detectors))
        self.warm_up()

    def warm_up(self):
        """Una pasada con una imagen gris: la primera llamada en CUDA paga la inicialización y el autoajuste."""
        start = time.perf_counter()
        self.predict(Image.new("RGB", (1440, 1080), (128, 128, 128)))
        print(f"Calentamiento de los modelos: {time.perf_counter() - start:.1f} s", flush=True)

    def info(self):
        return dict(
            device=str(DEVICE), mask_fraction=MASK_FRACTION, pixel_probability=PIXEL_PROBABILITY,
            models=[d.info() for d in self.detectors],
        )

    def predict(self, image):
        def run(detector):
            try:
                return detector.predict(image)
            except Exception as error:
                return dict(detector.info(), error=f"{type(error).__name__}: {error}")

        start = time.perf_counter()
        results = list(self.pool.map(run, self.detectors))
        # La vista que ve el modelo se repite entre modelos con el mismo preprocesamiento: se envía una vez.
        views = {}
        for result in results:
            view = result.pop("view", None)
            if view is None:
                continue
            key = f"{result['resize']}-{result['crop']}"
            if key not in views:
                views[key] = to_data_url(view, jpeg=True)
            result["view"] = key
        return dict(results=results, views=views, server_ms=round(1000 * (time.perf_counter() - start), 1))
