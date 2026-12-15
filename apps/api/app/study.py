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
}
TEXT = {"model", "run", "variable", "capture_date", "left", "right", "metric", "view"}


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
    return dict(dataset_hash=dataset_hash, plans=plans, **tables)
