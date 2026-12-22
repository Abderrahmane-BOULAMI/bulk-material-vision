"""Préparation des données : téléchargement, audit, découpage par vidéo, masques sémantiques.

Les images viennent de vidéos. Deux images voisines se ressemblent presque au pixel près : les répartir au hasard
entre entraînement et test revient à tester sur des images déjà vues. Le découpage `video` garde chaque vidéo d'un
seul côté. Le découpage `random` n'existe que pour mesurer l'illusion qu'il crée.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import SIZE

SOURCE = "https://github.com/Telotubbies/Aggregate_Project"
SPLITS = ("train", "valid", "test")


def video_of(name: str) -> str:
    """Identifiant de la vidéo d'origine (ou de la photo isolée) à partir du nom de fichier Roboflow."""
    stem = re.sub(r"\.rf\..*$", "", Path(name).name)
    return re.sub(r"_mp4-\d+_jpg$", "", stem)


def download(root: Path) -> Path:
    if not root.exists():
        subprocess.run(["git", "clone", "--depth", "1", SOURCE, str(root)], check=True)
    return root / "experiment" / "data" / "gold"


def list_images(gold: Path) -> list[dict]:
    items = []
    for split in SPLITS:
        for path in sorted((gold / split / "images").iterdir()):
            label = gold / split / "labels" / f"{path.stem}.txt"
            # les trois photos « download » n'ont pas de vidéo : le suffixe .rf. les distingue
            video = video_of(path.name) if "download_jpg" not in path.name else path.stem
            items.append({"image": path, "label": label, "split": split, "video": video})
    return items


def cap_frames(items: list[dict], cap: int) -> list[dict]:
    """Au plus `cap` images par vidéo, réparties dans le temps : une vidéo longue ne doit pas dominer."""
    groups = defaultdict(list)
    for it in items:
        groups[it["video"]].append(it)
    kept = []
    for group in groups.values():
        group.sort(key=lambda it: it["image"].name)
        index = np.unique(np.linspace(0, len(group) - 1, min(cap, len(group))).round().astype(int))
        kept += [group[i] for i in index]
    return kept


def split_items(items: list[dict], mode: str, seed: int = 0) -> list[dict]:
    if mode == "video":
        return items
    if mode != "random":
        raise ValueError(mode)
    sizes = Counter(it["split"] for it in items)
    order = np.random.default_rng(seed).permutation(len(items))
    names = [s for s in SPLITS for _ in range(sizes[s])]
    return [{**items[i], "split": names[k]} for k, i in enumerate(order)]


def shared_videos(items: list[dict]) -> int:
    """Nombre de vidéos présentes à la fois dans l'entraînement et dans le test."""
    side = {s: {it["video"] for it in items if it["split"] == s} for s in SPLITS}
    return len(side["train"] & side["test"])


def read_polygons(label: Path) -> list[tuple[int, np.ndarray]]:
    out = []
    for line in label.read_text().splitlines():
        values = line.split()
        if len(values) >= 7:
            out.append((int(values[0]), np.array(values[1:], float).reshape(-1, 2)))
    return out


def semantic_mask(polygons, height: int, width: int) -> np.ndarray:
    """0 = fond, 1 = gravier, 2 = sable. Les petites zones sont dessinées en dernier."""
    mask = np.zeros((height, width), np.uint8)
    pts = [(c, (p * [width, height]).round().astype(np.int32)) for c, p in polygons]
    for c, p in sorted(pts, key=lambda cp: -cv2.contourArea(cp[1])):
        cv2.fillPoly(mask, [p], c + 1)
    return mask


def letterbox(image: np.ndarray, size: int, value=114, nearest: bool = False) -> np.ndarray:
    h, w = image.shape[:2]
    scale = size / max(h, w)
    nh, nw = round(h * scale), round(w * scale)
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    shape = (size, size) if image.ndim == 2 else (size, size, image.shape[2])
    out = np.full(shape, value, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out


def load_pair(item: dict, size: int) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(item["image"]))
    mask = semantic_mask(read_polygons(item["label"]), *image.shape[:2])
    return letterbox(image, size), letterbox(mask, size, 0, nearest=True)


def write_yolo(items: list[dict], out: Path, conditions=(), seed: int = 0) -> Path:
    """Copie un découpage au format attendu par Ultralytics.

    Avec `conditions`, chaque image d'entraînement reçoit une copie dégradée (pénombre, poussière...). La validation
    et le test ne sont jamais modifiés ici.
    """
    rng = np.random.default_rng(seed)
    if out.exists():
        shutil.rmtree(out)
    for split in SPLITS:
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
    for it in items:
        shutil.copy(it["image"], out / it["split"] / "images" / it["image"].name)
        shutil.copy(it["label"], out / it["split"] / "labels" / it["label"].name)
        if conditions and it["split"] == "train":
            image = cv2.imread(str(it["image"]))
            image = cv2.resize(image, None, fx=SIZE / max(image.shape), fy=SIZE / max(image.shape), interpolation=cv2.INTER_AREA)
            changed = conditions[rng.integers(len(conditions))](image, rng)
            cv2.imwrite(str(out / "train" / "images" / f"cond_{it['image'].stem}.jpg"), changed)
            shutil.copy(it["label"], out / "train" / "labels" / f"cond_{it['label'].name}")
    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out.resolve()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
                    "names:\n  0: gravel\n  1: sand\n")
    return yaml


def prepare(root: Path, mode: str = "video", cap: int = 45) -> list[dict]:
    return split_items(cap_frames(list_images(download(root)), cap), mode)
