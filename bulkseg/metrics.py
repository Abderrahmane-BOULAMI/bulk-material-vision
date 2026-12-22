"""Indicateurs calculés par vidéo puis moyennés, pour qu'une longue vidéo ne masque pas les autres."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def iou(pred: np.ndarray, truth: np.ndarray) -> float:
    union = np.logical_or(pred, truth).sum()
    return float(np.logical_and(pred, truth).sum() / union) if union else 1.0


def confusion(pred: np.ndarray, truth: np.ndarray, n: int = 3) -> np.ndarray:
    return np.bincount(truth.astype(int).ravel() * n + pred.astype(int).ravel(), minlength=n * n).reshape(n, n)


def class_iou(matrix: np.ndarray) -> np.ndarray:
    inter = np.diag(matrix).astype(float)
    union = matrix.sum(0) + matrix.sum(1) - inter
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan)


def summarize(records: list[dict]) -> dict:
    """records : {video, matrix}. Renvoie l'IoU matière contre fond et l'IoU par classe."""
    total = sum(r["matrix"] for r in records)
    by_video = defaultdict(lambda: np.zeros((3, 3), int))
    for r in records:
        by_video[r["video"]] += r["matrix"]

    def material(m):  # matière = gravier ou sable, contre fond
        tp = m[1:, 1:].sum()
        return float(tp / (tp + m[0, 1:].sum() + m[1:, 0].sum()))

    per_class = class_iou(total)
    typed = total[1:, 1:]
    return {"images": len(records), "videos": len(by_video), "iou_material": material(total),
            "iou_material_by_video": float(np.mean([material(m) for m in by_video.values()])),
            "iou_material_worst_video": float(min(material(m) for m in by_video.values())),
            "iou_gravel": float(per_class[1]), "iou_sand": float(per_class[2]),
            "miou_classes": float(np.nanmean(per_class[1:])),
            "type_accuracy": float(np.trace(typed) / max(typed.sum(), 1))}


def localize(mask: np.ndarray) -> dict | None:
    """Ce qu'une machine peut exploiter : boîte, centre et sommet du plus grand tas, en fraction de l'image."""
    import cv2

    n, labels, stats, centroids = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(labels == k)
    h, w = mask.shape
    top = ys.min()
    return {"box": (xs.min() / w, top / h, (xs.max() + 1) / w, (ys.max() + 1) / h),
            "center": (float(centroids[k][0]) / w, float(centroids[k][1]) / h),
            "top": (float(xs[ys == top].mean()) / w, top / h), "area": float(len(ys) / mask.size)}
