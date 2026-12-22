"""Mesure sur la machine courante. À lancer tel quel sur la cible (Raspberry Pi, Jetson, PC embarqué) :

    python -m bulkseg.benchmark models/yolo_int8.onnx --threads 1
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np


def peak_memory_mb() -> int | None:
    """Pic de mémoire du processus. Lu dans /proc car ru_maxrss hérite de la valeur du processus parent."""
    status = Path("/proc/self/status")
    if not status.exists():
        return None
    line = next(x for x in status.read_text().splitlines() if x.startswith("VmHWM"))
    return round(int(line.split()[1]) / 1024)


def measure(path: Path, threads: int = 1, runs: int = 60) -> dict:
    import onnxruntime as ort

    from . import SIZE
    from .runtime import Segmenter

    model = Segmenter(path, threads=threads)
    image = np.random.default_rng(0).integers(0, 255, (SIZE, SIZE, 3), np.uint8)
    for _ in range(8):
        model(image)
    parts = []
    for _ in range(runs):
        model(image)
        parts.append(list(model.ms.values()))
    total = np.sum(parts, 1)
    return {"model": path.name, "machine": platform.machine(), "threads": threads, "onnxruntime": ort.__version__,
            "size_mb": round(path.stat().st_size / 1e6, 2), "median_ms": round(float(np.median(total)), 1),
            "p95_ms": round(float(np.quantile(total, 0.95)), 1), "network_ms": round(float(np.median(parts, 0)[1]), 1),
            "fps": round(1000 / float(np.median(total)), 1),
            "peak_memory_mb": peak_memory_mb()}


def isolated(path: Path, threads: int = 1) -> dict:
    """Un processus neuf par modèle, sinon la mémoire mesurée est celle du précédent."""
    out = subprocess.run([sys.executable, "-m", "bulkseg.benchmark", str(path), "--threads", str(threads)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    print(json.dumps(measure(a.model, a.threads), ensure_ascii=False))
