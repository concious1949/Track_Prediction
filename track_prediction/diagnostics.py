"""Per-run diagnostics and environment records for model-backed tracking."""

import csv
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np


DIAGNOSTIC_FIELDS = [
    "time_s", "available_s", "vehicle_id", "total_points", "visible_points",
    "inlier_points", "anchor_u_px", "anchor_v_px", "latency_ms", "note",
]


def save_diagnostics(path: Path, updates):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(DIAGNOSTIC_FIELDS)
        for update in updates:
            anchor = (None, None) if update.anchor is None else update.anchor
            latency_ms = None if update.latency_s is None else round(update.latency_s * 1000, 3)
            writer.writerow([
                update.time_s, update.available_s, update.vehicle_id,
                len(update.points), update.visible_points, update.inliers,
                anchor[0], anchor[1], latency_ms, update.note,
            ])


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def runtime_info():
    packages = {"numpy": np.__version__}
    for name in ("opencv-python", "av", "torch", "torchvision", "einops",
                 "ultralytics", "lap", "cotracker", "tapnet"):
        version = _version(name)
        if version is not None:
            packages[name] = version
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
    }


def save_run_record(path: Path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
