"""U-Net léger à convolutions séparables, écrit et entraîné de zéro. Sert de référence simple à YOLO."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(True),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))


class LightUNet(nn.Module):
    def __init__(self, classes: int = 3, widths=(24, 48, 96, 160, 224)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 2, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(True))
        self.down = nn.ModuleList(nn.Sequential(block(a, b, 2), block(b, b), block(b, b))
                                  for a, b in zip(widths, widths[1:]))
        self.up = nn.ModuleList(nn.Sequential(block(b + a, a), block(a, a))
                                for a, b in reversed(list(zip(widths, widths[1:]))))
        self.head = nn.Conv2d(widths[0], classes, 1)

    def forward(self, x):
        size = x.shape[-2:]
        feats = [self.stem(x)]
        for stage in self.down:
            feats.append(stage(feats[-1]))
        y = feats[-1]
        for stage, skip in zip(self.up, reversed(feats[:-1])):
            y = stage(torch.cat([F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1))
        return F.interpolate(self.head(y), size=size, mode="bilinear", align_corners=False)


def loss_fn(logits, target):
    prob = logits.softmax(1)
    hot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    inter, total = (prob * hot).sum((0, 2, 3)), (prob + hot).sum((0, 2, 3))
    return F.cross_entropy(logits, target) + 1 - ((2 * inter + 1) / (total + 1)).mean()
