"""Planche de résultats pour le README : exemples du test, fuite de données, robustesse, vitesse."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt

from . import SIZE
from .data import load_pair, prepare
from .demo import overlay
from .runtime import Segmenter

BG, CARD, INK, SOFT, GRID = "#14171A", "#1E2327", "#F4F1EA", "#A9B0B5", "#343B41"
AMBER, BLUE, GREY = "#FFC83C", "#3CAAFF", "#79838A"


def axis(fig, rect, title):
    ax = fig.add_axes(rect, facecolor=CARD)
    ax.set_title(title, loc="left", color=INK, fontsize=12.5, fontweight="bold", pad=10)
    ax.tick_params(colors=SOFT, labelsize=10, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_axisbelow(True)
    return ax


def build(data: Path = Path("data/source"), target: Path = Path("docs/resultats.png")) -> None:
    r = json.loads(Path("out/results.json").read_text(encoding="utf-8"))
    m = r["models"]
    seg = Segmenter("models/yolo_fp32.onnx", r["threshold"]["yolo_fp32"], 2)
    test = [it for it in prepare(data) if it["split"] == "test"]
    videos = sorted({it["video"] for it in test}, key=lambda v: -sum(it["video"] == v for it in test))
    long = [[it for it in test if it["video"] == v] for v in videos[:2]]
    picks = [long[0][4], long[0][-6], long[1][3], long[1][-5]] + [next(it for it in test if it["video"] == v) for v in videos[2:4]]

    fig = plt.figure(figsize=(15, 11.6), facecolor=BG)
    fig.text(0.035, 0.957, "Segmentation de matières en vrac, de la caméra à l'embarqué", color=INK, fontsize=21, fontweight="bold")
    fig.text(0.035, 0.931, f"Images réelles de déchargement. Test sur {m['yolo_robust_fp32']['test']['videos']} scènes absentes de "
             "l'entraînement.", color=SOFT, fontsize=12)
    for i, it in enumerate(picks):
        image, truth = load_pair(it, SIZE)
        for row, mask in enumerate((truth, seg(image))):
            ax = fig.add_axes([0.06 + i * 0.153, 0.71 - row * 0.21, 0.15, 0.205])
            ax.imshow(cv2.cvtColor(overlay(image, mask)[40:280, 70:250], cv2.COLOR_BGR2RGB)), ax.axis("off")
    fig.text(0.04, 0.81, "Vérité", color=INK, fontsize=12, rotation=90, va="center", fontweight="bold")
    fig.text(0.04, 0.6, "Prédit", color=INK, fontsize=12, rotation=90, va="center", fontweight="bold")
    fig.text(0.075, 0.468, "■ sable", color=AMBER, fontsize=12), fig.text(0.135, 0.468, "■ gravier", color=BLUE, fontsize=12)

    ax = axis(fig, [0.075, 0.075, 0.23, 0.32], "Le piège du découpage au hasard")
    vals = [100 * r["leakage"][k]["miou_classes"] for k in ("random_split", "video_split")]
    ax.bar([0, 1], vals, color=[GREY, AMBER], width=0.55)
    for x, v in enumerate(vals):
        ax.text(x, v + 1.5, f"{v:.0f} %", color=INK, ha="center", fontsize=15, fontweight="bold")
    ax.set_xticks([0, 1], ["images\nmélangées", "vidéos\njamais vues"]), ax.set_ylim(0, 108), ax.set_yticks([])
    ax.set_xlabel("IoU moyen sable et gravier, YOLO11n", color=SOFT)

    ax = axis(fig, [0.4, 0.075, 0.24, 0.32], "Conditions dégradées")
    sets = [("yolo_fp32", GREY, "simple"), ("yolo_robust_fp32", AMBER, "avec conditions de chantier")]
    names = ["image d'origine", *r["robustness"]["yolo_fp32"]][::-1]
    for shift, (n, color, text) in zip((0.2, -0.2), sets):
        rob = {"image d'origine": m[n]["test"]["iou_material"], **r["robustness"][n]}
        ax.barh([y + shift for y in range(len(names))], [100 * rob[k] for k in names], color=color, height=0.36, label=text)
        for y, k in enumerate(names):
            ax.text(100 * rob[k] + 1.5, y + shift, f"{100 * rob[k]:.0f} %", color=INK, va="center", fontsize=10)
    ax.set_yticks(range(len(names)), names), ax.set_ylim(-0.6, len(names) + 0.15)
    ax.legend(loc="upper center", ncol=2, frameon=False, labelcolor=INK, fontsize=9, handlelength=1, columnspacing=1)
    ax.set_xlim(0, 105), ax.set_xticks([]), ax.set_xlabel("IoU matière contre fond", color=SOFT)

    ax = axis(fig, [0.735, 0.075, 0.23, 0.32], "Précision contre vitesse (1 cœur x86)")
    ax.grid(color=GRID, linewidth=0.8)
    label = {"yolo_fp32": "YOLO11n", "yolo_int8": "YOLO11n INT8", "unet_fp32": "U-Net léger", "unet_int8": "U-Net léger INT8"}
    for n, color in (("yolo_fp32", AMBER), ("yolo_int8", AMBER), ("unet_fp32", BLUE), ("unet_int8", BLUE)):
        x, y = m[n]["speed_1"]["median_ms"], 100 * m[n]["test"]["miou_classes"]
        ax.scatter(x, y, s=130, color=color, edgecolor=INK if "int8" in n else color, linewidth=1.6, zorder=3)
        below = n == "unet_int8"
        ax.annotate(label[n], (x, y), (0, -20 if below else 11), textcoords="offset points", color=INK, ha="center", fontsize=10)
    ys = [100 * v["test"]["miou_classes"] for k, v in m.items() if "robust" not in k]
    xs = [v["speed_1"]["median_ms"] for k, v in m.items() if "robust" not in k]
    ax.set_ylim(max(0, min(ys) - 8), min(100, max(ys) + 9)), ax.set_xlim(min(xs) - 6, max(xs) + 6)
    ax.set_xlabel("ms par image", color=SOFT), ax.set_ylabel("IoU sable et gravier (%)", color=SOFT)
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=110, facecolor=BG)


if __name__ == "__main__":
    build()
