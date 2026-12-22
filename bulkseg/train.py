"""Entraînement : YOLO11n-seg (fine-tuning) et U-Net léger (de zéro)."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

from . import SIZE
from .data import load_pair, prepare, write_yolo
from .metrics import confusion, summarize
from .perturb import TRAIN_CONDITIONS, random_augment


def train_yolo(items, out: Path, epochs: int, conditions=(),
               weights: str = "yolo11n-seg.pt") -> Path:
    from ultralytics import YOLO

    yaml = write_yolo(items, out / "yolo_data", conditions)
    model = YOLO(weights)
    model.train(data=str(yaml), imgsz=SIZE, epochs=epochs, batch=16, workers=0, device="cpu", project=str(out.resolve()),
                name="run", exist_ok=True, plots=False, verbose=False, seed=0, close_mosaic=4, degrees=8, hsv_v=0.5,
                cos_lr=True)
    best = out / "best.pt"
    shutil.copy(out / "run" / "weights" / "best.pt", best)
    return best


def to_tensor(images: np.ndarray):
    import torch

    return torch.from_numpy(images[..., ::-1].transpose(0, 3, 1, 2).copy()).float() / 255


def train_unet(items, out: Path, epochs: int, batch: int = 16, seed: int = 0) -> Path:
    import torch

    from .unet import LightUNet, loss_fn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = {s: [(*load_pair(it, SIZE), it["video"]) for it in items if it["split"] == s] for s in ("train", "valid")}
    model = LightUNet()
    steps = epochs * (len(data["train"]) // batch)
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps + 1)
    best, path = -1.0, out / "best_unet.pt"
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(data["train"]))
        for k in range(len(order) // batch):
            pairs = [random_augment(*data["train"][i][:2], rng) for i in order[k * batch:(k + 1) * batch]]
            x, y = to_tensor(np.stack([p[0] for p in pairs])), torch.from_numpy(np.stack([p[1] for p in pairs])).long()
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            rec = [{"video": v, "matrix": confusion(model(to_tensor(im[None])).argmax(1)[0].numpy(), m)}
                   for im, m, v in data["valid"]]
        score = summarize(rec)
        print(f"epoch {epoch + 1}: loss {loss.item():.3f} val matière {score['iou_material']:.3f} "
              f"classes {score['miou_classes']:.3f}", flush=True)
        if score["miou_classes"] > best:
            best = score["miou_classes"]
            torch.save(model.state_dict(), path)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("yolo", "unet"), default="yolo")
    p.add_argument("--split", choices=("video", "random"), default="video")
    p.add_argument("--conditions", action="store_true", help="ajoute des copies en pénombre, poussière et flou")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--data", type=Path, default=Path("data/source"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    items = prepare(a.data, a.split)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.model == "unet":
        print(train_unet(items, a.out, a.epochs))
    else:
        print(train_yolo(items, a.out, a.epochs, TRAIN_CONDITIONS if a.conditions else ()))
