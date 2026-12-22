"""Export, quantification, évaluation sur vidéos jamais vues, robustesse et vitesse. Écrit out/results.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import SIZE
from .benchmark import isolated
from .data import load_pair, prepare, shared_videos
from .export import export_unet, export_yolo, quantize
from .metrics import confusion, summarize
from .perturb import CONDITIONS
from .runtime import Segmenter


def load(items, split):
    return [(*load_pair(it, SIZE), it["video"]) for it in items if it["split"] == split]


def score(model, data, change=None, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return summarize([{"video": v, "matrix": confusion(model(change(im, rng) if change else im), m)} for im, m, v in data])


def best_threshold(path: Path, valid) -> float:
    """Seuil de confiance choisi sur la validation, jamais sur le test."""
    grid = (0.1, 0.15, 0.2, 0.25, 0.35, 0.45)
    return max(grid, key=lambda c: score(Segmenter(path, c, 2), valid)["miou_classes"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/source"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    a = p.parse_args()
    models, out = Path("models"), Path("out")
    models.mkdir(exist_ok=True), out.mkdir(exist_ok=True)
    items, mixed = prepare(a.data, "video"), prepare(a.data, "random")
    train, valid, test = (load(items, s) for s in ("train", "valid", "test"))
    calibration = [t[0] for t in train[::7]]

    paths = {"yolo_fp32": export_yolo(a.runs / "yolo_video" / "best.pt", models / "yolo_fp32.onnx"),
             "yolo_robust_fp32": export_yolo(a.runs / "yolo_robust" / "best.pt", models / "yolo_robust_fp32.onnx"),
             "unet_fp32": export_unet(a.runs / "unet_video" / "best_unet.pt", models / "unet_fp32.onnx")}
    for n in ("yolo", "yolo_robust"):
        paths[f"{n}_int8"] = quantize(paths[f"{n}_fp32"], models / f"{n}_int8.onnx", calibration, "/model.23/")
    paths["unet_int8"] = quantize(paths["unet_fp32"], models / "unet_int8.onnx", calibration)
    conf = {n: best_threshold(paths[n], valid) for n in ("yolo_fp32", "yolo_robust_fp32")}
    conf |= {"yolo_int8": conf["yolo_fp32"], "yolo_robust_int8": conf["yolo_robust_fp32"]}

    res = {"threshold": conf, "counts": {s: len(d) for s, d in zip(("train", "valid", "test"), (train, valid, test))},
           "shared_videos": {"video": shared_videos(items), "random": shared_videos(mixed)}, "models": {}}
    for name, path in paths.items():
        seg = Segmenter(path, conf.get(name, 0.25), 2)
        res["models"][name] = {"valid": score(seg, valid), "test": score(seg, test),
                               "speed_1": isolated(path, 1), "speed_2": isolated(path, 2)}
        print(name, res["models"][name]["test"], res["models"][name]["speed_1"], flush=True)
    res["robustness"] = {n: {c: score(Segmenter(paths[n], conf[n], 2), test, f)["iou_material"] for c, f in CONDITIONS.items()}
                         for n in ("yolo_fp32", "yolo_int8", "yolo_robust_fp32")}

    leak = export_yolo(a.runs / "yolo_random" / "best.pt", models / "yolo_random.onnx")
    seen = {it["video"] for it in mixed if it["split"] == "train"}
    unseen = [d for d in load(mixed, "test") if d[2] not in seen]
    res["leakage"] = {"random_split": score(Segmenter(leak, conf["yolo_fp32"], 2), load(mixed, "test")),
                      "video_split": res["models"]["yolo_fp32"]["test"], "random_test_truly_unseen": len(unseen)}
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("threshold", "robustness", "leakage")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
