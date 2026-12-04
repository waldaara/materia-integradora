"""Descarga los backbones preentrenados al construir la imagen para no depender de la red al arrancar."""

import json

from .inference import ROOT, build_model

for name in ("patchcore", "dinomaly"):
    cfg = json.loads((ROOT / "configs" / "models" / f"{name}.json").read_text())
    build_model(cfg)
    print("Backbone en caché:", name)
