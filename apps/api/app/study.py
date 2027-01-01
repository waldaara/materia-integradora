"""Tablas publicadas en results/studies que la página muestra junto a la inferencia."""

import csv
import json
from pathlib import Path

# Rutas relativas a results/studies/<dataset-hash>/. Una tabla ausente se omite.
TABLES = {
    "summary": ("summary.csv", "supervision/summary.csv"),
    "runs": ("runs.csv", "supervision/runs.csv"),
    "by_date": ("by-date.csv", "supervision/by-date.csv"),
    "paired": ("paired-rates.csv",),
    "overlap": ("supervision/overlap.csv",),
    "windows": ("validation/patchcore-windows.csv",),
    # E2: fracción de normales de TRAIN, curva por modelo, ANOVA de H3 y diferencias frente a E1.
    "curve": ("scarcity/curve.csv",),
    "anova": ("scarcity/anova.csv",),
    "scarcity_deltas": ("scarcity/paired-deltas.csv",),
    # E5: reflexión horizontal frente a E1.
    "flip_deltas": ("augmentation/paired-deltas.csv",),
    # E9: corridas de cada variante y su línea base, y diferencias pareadas por semilla.
    "training": ("training/runs.csv",),
    "training_deltas": ("training/paired-deltas.csv",),
}
TEXT = {"model", "run", "variable", "capture_date", "left", "right", "metric", "view", "condition", "variant", "scale", "source"}
# t de Student al 97,5 % según los grados de libertad, para los intervalos de las diferencias pareadas.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def value(key, text):
    if key in TEXT:
        return text
    if text == "":
        return None
    number = float(text)
    return int(number) if number.is_integer() and "." not in text and "e" not in text.lower() else number


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{k: value(k, v) for k, v in row.items()} for row in csv.DictReader(stream)]


def load(results_dir, dataset_hash):
    root = Path(results_dir) / "studies" / dataset_hash
    tables = {}
    for name, paths in TABLES.items():
        rows = []
        for relative in paths:
            path = root / relative
            if path.is_file():
                rows += read(path)
        tables[name] = rows
    plans = {}
    for study, relative in (("baseline", "plan.json"), ("supervision", "supervision/plan.json")):
        path = root / relative
        if path.is_file():
            plans[study] = sorted(json.loads(path.read_text(encoding="utf-8"))["runs"])
    return dict(dataset_hash=dataset_hash, plans=plans, synthetic=synthetic(root), **tables)


def synthetic(root):
    """E4: diferencias por semilla de cada variante con pares sintéticos, resumidas con un intervalo t."""
    groups = {}
    for path in sorted(root.glob("**/synthetic/*/*/paired-deltas.csv")):
        for row in read(path):
            groups.setdefault((row["variant"], row["metric"]), []).append(row["delta"])
    out = []
    for (variant, metric), deltas in groups.items():
        n = len(deltas)
        mean = sum(deltas) / n
        std = (sum((d - mean) ** 2 for d in deltas) / (n - 1)) ** 0.5 if n > 1 else 0.0
        half = T975.get(n - 1, 1.96) * std / n**0.5
        out.append(dict(variant=variant, metric=metric, mean=mean, std=std, count=n, ci_low=mean - half, ci_high=mean + half, deltas=deltas))
    return out
