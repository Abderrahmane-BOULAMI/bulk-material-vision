"""Démonstration sur une image, un dossier ou une vidéo : masque, type de matière, tas principal et cadence.

    python -m bulkseg.demo models/yolo_int8.onnx chemin/vers/video.mp4 --out demo.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from . import CLASSES, SIZE
from .data import letterbox
from .metrics import localize
from .runtime import Segmenter

COLORS = {1: (255, 170, 60), 2: (60, 200, 255)}  # BGR : gravier bleu, sable ambre


def overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    out = image.copy()
    for c, color in COLORS.items():
        out[mask == c] = (out[mask == c] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
        contours, _ = cv2.findContours((mask == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 1, cv2.LINE_AA)
    return out


def annotate(image: np.ndarray, mask: np.ndarray, zoom: int = 2) -> np.ndarray:
    size = SIZE * zoom
    big = cv2.resize(image, (size, size), interpolation=cv2.INTER_CUBIC)
    out = overlay(big, cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST))
    loc = localize(mask)
    if loc:
        x1, y1, x2, y2 = (int(v * size) for v in loc["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(out, (int(loc["top"][0] * size), int(loc["top"][1] * size)), (255, 255, 255),
                       cv2.MARKER_TRIANGLE_DOWN, 14, 2)
        region = mask[int(loc["box"][1] * SIZE):int(loc["box"][3] * SIZE), int(loc["box"][0] * SIZE):int(loc["box"][2] * SIZE)]
        kind = CLASSES[int(np.bincount(region[region > 0]).argmax()) - 1]
        text, font = f"{kind}, {100 * loc['area']:.0f} % de l'image", cv2.FONT_HERSHEY_SIMPLEX
        (w, h), _ = cv2.getTextSize(text, font, 0.55, 1)
        x, y = x1, max(y1 - 10, h + 8)
        cv2.rectangle(out, (x, y - h - 6), (x + w + 10, y + 6), (30, 26, 22), -1)
        cv2.putText(out, text, (x + 5, y), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=Path("demo_out"))
    p.add_argument("--conf", type=float, default=0.15)
    a = p.parse_args()
    seg = Segmenter(a.model, a.conf, 2)
    if a.source.suffix.lower() in (".mp4", ".avi", ".mov"):
        cap = cv2.VideoCapture(str(a.source))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        writer = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (SIZE * 2, SIZE * 2))
        n = 0
        while (read := cap.read())[0]:
            frame = letterbox(read[1], SIZE)
            writer.write(annotate(frame, seg(frame)))
            n += 1
        writer.release()
        print(f"{n} images traitées, résultat dans {a.out}")
        return
    files = [a.source] if a.source.is_file() else sorted(f for f in a.source.iterdir() if f.suffix.lower() in (".jpg", ".png"))
    a.out.mkdir(parents=True, exist_ok=True)
    for f in files:
        frame = letterbox(cv2.imread(str(f)), SIZE)
        cv2.imwrite(str(a.out / f.name), annotate(frame, seg(frame)))
        print(f.name, f"{sum(seg.ms.values()):.0f} ms")


if __name__ == "__main__":
    main()
