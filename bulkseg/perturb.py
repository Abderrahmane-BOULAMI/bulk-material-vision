"""Conditions de chantier simulées sur les images : poussière, pénombre, flou, boue sur l'objectif."""
from __future__ import annotations

import cv2
import numpy as np


def dark(img, rng):
    return np.clip((img / 255.0) ** 1.6 * 0.45 * 255 + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)


def dust(img, rng):
    h, w = img.shape[:2]
    veil = cv2.resize(rng.random((5, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    veil = (0.35 + 0.4 * np.clip(veil, 0, 1))[..., None]
    return (img * (1 - veil) + np.array([165, 185, 200]) * veil).astype(np.uint8)


def motion_blur(img, rng):
    k = 11
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2] = 1 / k
    rotation = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1)
    kernel = cv2.warpAffine(kernel, rotation, (k, k))
    return cv2.filter2D(img, -1, kernel / max(kernel.sum(), 1e-6))


def mud(img, rng):
    h, w = img.shape[:2]
    spots = np.zeros((h, w), np.float32)
    for _ in range(9):
        cv2.circle(spots, (int(rng.integers(w)), int(rng.integers(h))), int(rng.integers(w // 40, w // 11)), 1.0, -1)
    alpha = (0.92 * cv2.GaussianBlur(spots, (0, 0), 2.5))[..., None]
    return (img * (1 - alpha) + np.array([38, 52, 66]) * alpha).astype(np.uint8)


CONDITIONS = {"pénombre": dark, "poussière": dust, "flou de bougé": motion_blur, "boue sur l'objectif": mud}
# La boue n'est jamais montrée à l'entraînement : elle mesure la tenue face à une condition imprévue.
TRAIN_CONDITIONS = (dark, dust, motion_blur)


def random_augment(img, mask, rng):
    """Augmentation d'entraînement. Géométrie appliquée aussi au masque, conditions à l'image seule."""
    if rng.random() < 0.5:
        img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
    size = img.shape[0]
    scale, angle = rng.uniform(0.75, 1.5), rng.uniform(-8, 8)
    m = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
    m[:, 2] += rng.uniform(-0.12, 0.12, 2) * size
    img = cv2.warpAffine(img, m, (size, size), borderValue=(114, 114, 114))
    mask = cv2.warpAffine(mask, m, (size, size), flags=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv = hsv * [1, rng.uniform(0.5, 1.5), rng.uniform(0.6, 1.35)] + [rng.uniform(-6, 6), 0, 0]
    hsv[..., 0] %= 180
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.35:
        img = TRAIN_CONDITIONS[rng.integers(len(TRAIN_CONDITIONS))](img, rng)
    return img, mask
