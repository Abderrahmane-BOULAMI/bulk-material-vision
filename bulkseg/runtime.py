"""Inférence embarquée : ONNX Runtime, NumPy et OpenCV seulement. Ni PyTorch ni Ultralytics sur la cible."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import SIZE


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float = 0.6) -> list[int]:
    """Boîtes (x1, y1, x2, y2). Renvoie les indices gardés, du score le plus haut au plus bas."""
    order, keep = np.argsort(-scores), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        tl = np.maximum(boxes[i, :2], boxes[rest, :2])
        br = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.prod(np.clip(br - tl, 0, None), axis=1)
        order = rest[inter / np.maximum(area[i] + area[rest] - inter, 1e-9) <= threshold]
    return keep


def decode_yolo(pred: np.ndarray, protos: np.ndarray, conf: float, classes: int = 2, size: int = SIZE) -> np.ndarray:
    """Sorties brutes de YOLO11-seg vers un masque sémantique (0 fond, 1 gravier, 2 sable)."""
    pred = pred[0].T
    scores = pred[:, 4:4 + classes]
    best = scores.max(1)
    pred, label, best = pred[best > conf], scores.argmax(1)[best > conf], best[best > conf]
    out = np.zeros((size, size), np.uint8)
    if not len(pred):
        return out
    boxes = np.hstack([pred[:, :2] - pred[:, 2:4] / 2, pred[:, :2] + pred[:, 2:4] / 2])
    keep = [k for c in range(classes) for k in np.flatnonzero(label == c)[nms(boxes[label == c], best[label == c])]]
    ph, pw = protos.shape[-2:]
    masks = sigmoid(pred[keep, 4 + classes:] @ protos[0].reshape(protos.shape[1], -1)).reshape(-1, ph, pw)
    strongest = np.zeros((size, size), np.float32)
    for k, m in zip(keep, masks):
        full = cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
        x1, y1, x2, y2 = np.clip(boxes[k].round().astype(int), 0, size)
        inside = np.zeros_like(full)
        inside[y1:y2, x1:x2] = full[y1:y2, x1:x2]
        value = inside * best[k]
        win = (inside > 0.5) & (value > strongest)
        out[win], strongest[win] = label[k] + 1, value[win]
    return out


class Segmenter:
    def __init__(self, path: str | Path, conf: float = 0.25, threads: int = 1):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.conf = conf
        self.ms = {"prétraitement": 0.0, "réseau": 0.0, "post-traitement": 0.0}

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """image : BGR déjà au format SIZE x SIZE (voir data.letterbox)."""
        t0 = time.perf_counter()
        x = image[None, ..., ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 255
        t1 = time.perf_counter()
        out = self.session.run(None, {self.input: np.ascontiguousarray(x)})
        t2 = time.perf_counter()
        mask = out[0][0].argmax(0).astype(np.uint8) if len(out) == 1 else decode_yolo(out[0], out[1], self.conf)
        t3 = time.perf_counter()
        self.ms = {"prétraitement": 1e3 * (t1 - t0), "réseau": 1e3 * (t2 - t1), "post-traitement": 1e3 * (t3 - t2)}
        return mask
