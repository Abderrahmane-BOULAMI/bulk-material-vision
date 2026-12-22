"""PyTorch vers ONNX, puis quantification INT8 statique calibrée sur des images d'entraînement."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from . import SIZE


def export_yolo(weights: Path, target: Path) -> Path:
    from ultralytics import YOLO

    made = YOLO(str(weights)).export(format="onnx", imgsz=SIZE, simplify=False, opset=17, dynamic=False)
    shutil.move(made, target)
    return target


def export_unet(weights: Path, target: Path) -> Path:
    import torch

    from .unet import LightUNet

    model = LightUNet()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 3, SIZE, SIZE), str(target), input_names=["images"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    return target


def quantize(source: Path, target: Path, images: list[np.ndarray], exclude_prefix: str | None = None) -> Path:
    """INT8 par canal. `exclude_prefix` garde en flottant les derniers calculs de la tête YOLO : ils mêlent des
    coordonnées (0 à 320) et des scores (0 à 1), qu'une seule échelle INT8 écraserait à zéro."""
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = target.with_suffix(".pre.onnx")
    quant_pre_process(str(source), str(pre), skip_symbolic_shape=True)
    graph = onnx.load(str(pre)).graph
    name = graph.input[0].name
    excluded = [n.name for n in graph.node if exclude_prefix and n.name.startswith(exclude_prefix) and n.op_type != "Conv"]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.data = iter({name: (i[None, ..., ::-1].transpose(0, 3, 1, 2) / 255).astype(np.float32)} for i in images)

        def get_next(self):
            return next(self.data, None)

    quantize_static(str(pre), str(target), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_exclude=excluded)
    pre.unlink()
    return target
