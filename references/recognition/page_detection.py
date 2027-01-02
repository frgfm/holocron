# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Dense line detection for printed documents."""

import numpy as np
import torch
import torch.nn.functional as F

from holocron.models.segmentation import UNet
from references.recognition.runtime import UNIT
from synthetic.imaging import inverse, project, resize, rotation, warp


class ReceiptRouter(torch.nn.Module):
    """Score thermal slips using spatial variation within and between text rows."""

    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(1, 4, 3),
            torch.nn.BatchNorm2d(4, affine=False),
            torch.nn.ReLU(),
            torch.nn.AvgPool2d(2),
            torch.nn.Conv2d(4, 4, 2),
            torch.nn.BatchNorm2d(4, affine=False),
            torch.nn.ReLU(),
        )
        self.head = torch.nn.Linear(37, 1)

    def forward(self, images, aspect):
        def rms(x):
            return x.square().mean(-1).clamp_min(1e-6).sqrt()

        x = self.features(images)
        cols, rows = x.mean(2), x.mean(3)
        signals = [
            x.mean((2, 3)),
            rms(cols),
            rms(rows),
            cols[:, :, 15:46].mean(2),
            *(rms(s[:, :, d:] - s[:, :, :-d]) for s, d in ((cols, 2), (rows, 1), (rows, 4), (cols, 8), (rows, 8))),
            aspect[:, None],
        ]
        score = self.head(torch.cat(signals, 1))[:, 0]
        if self.training:
            return score
        # Demand stronger evidence for dark scenes and wide white forms.
        center = images[:, 0, 16:-16, 16:-16].mean((1, 2))
        margin = torch.maximum(0.55 - center, (center - 0.82) * (aspect < 0.4))
        return score - 16 * margin.relu()


def line_detector():
    # Keep subpixel information but do the convolutions at half resolution.
    return torch.nn.Sequential(
        torch.nn.PixelUnshuffle(2),
        UNet([12, 24], in_channels=4, num_classes=12),
        torch.nn.PixelShuffle(2),
    )


def upright(size, quads):
    points = np.asarray(quads, np.float32)
    delta = points[:, 1] - points[:, 0]
    angle = float(np.median(np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))))
    matrix = rotation(size, angle)
    points = project(points, matrix)
    return matrix, np.hstack([points.min(1), points.max(1)])


def detector_sample(page, side):
    # Train against the same upright boxes the detector sees after deskew.
    scale = side / max(page.image.size)
    size = tuple(max(1, round(dim * scale)) for dim in page.image.size)
    pixels = resize(np.asarray(page.image), size)
    if not page.quads:
        return pixels, np.empty((0, 4))
    matrix, boxes = upright(size, np.asarray(page.quads) * scale)
    return warp(pixels, inverse(matrix), size, border=None), boxes


def patch(sample, rng, side=160):
    pixels, boxes = sample
    h, w = side, 2 * side
    i = rng.randrange(max(1, pixels.shape[0] - h + 1))
    j = rng.randrange(max(1, pixels.shape[1] - w + 1))
    # Leave white padding and empty targets beyond the edges of narrow receipts.
    crop = pixels[i : i + h, j : j + w]
    target = np.zeros((4, h, w), np.float32)
    target[0, : crop.shape[0], : crop.shape[1]] = 1 - crop / 255
    h, w = crop.shape
    # Most lines lie outside a small training window.
    left, top, right, bottom = boxes.T
    visible = (right > j) & (bottom > i) & (left < j + w) & (top < i + h)
    for left, top, right, bottom in boxes[visible] - [j, i, j, i]:
        height = bottom - top
        dx = min(0.1 * (right - left), 0.12 * height)
        start, end = max(0, round(left + dx)), min(w, round(right - dx))
        y0, y1 = max(0, round(top + height * 0.3)), min(h, round(bottom - height * 0.3))
        if end <= start or y1 <= y0:
            continue
        ys = np.arange(y0, y1)[:, None] + 0.5
        target[1, y0:y1, start:end] = 1
        target[2, y0:y1, start:end] = (ys - top) / UNIT
        target[3, y0:y1, start:end] = (bottom - ys) / UNIT
    return target


def detector_loss(output, target):
    output = output.float()
    prob, label = output[:, 0].sigmoid(), target[:, 0]
    bce = F.binary_cross_entropy_with_logits(output[:, 0], label)
    dice = 1 - (2 * (prob * label).sum() + 1) / (prob.sum() + label.sum() + 1)
    distance = F.smooth_l1_loss(F.softplus(output[:, 1:]), target[:, 1:], reduction="none", beta=0.2)
    return bce + dice + (distance.mean(1) * label).sum() / label.sum().clamp(min=1)


def code_head(scenes=False):
    # Narrow the head to make room for the plate reader.
    width, classes = (12, 4) if scenes else (16, 2)
    layers = []
    channels = 24
    for i, dilation in enumerate((1, 1, 2, 4, 8, 2, 1)):
        layers.extend([
            torch.nn.Conv2d(channels, width, 3, 1 if i else 2, padding=dilation, dilation=dilation, bias=False),
            torch.nn.BatchNorm2d(width),
            torch.nn.ReLU(inplace=True),
        ])
        channels = width
    return torch.nn.Sequential(*layers, torch.nn.Conv2d(channels, classes, 1))


class MixedDetector(torch.nn.Module):
    """Share the upright detector's encoder with the orientation and optional code heads."""

    def __init__(self, *, codes=False, scenes=False, signs=False):
        super().__init__()
        self.base = line_detector().requires_grad_(False)
        self.signs = signs
        self.oriented = UNet([8, 14], in_channels=16 if signs else 12, num_classes=4, norm_layer=torch.nn.BatchNorm2d)
        self.codes = code_head(scenes) if codes or scenes else None

    def encode(self, images):
        pixels = self.base[0](images)
        first = self.base[1].encoder[0](pixels)
        # The frozen print filters suppress light strokes on dark signs.
        return first, torch.cat((first, pixels), 1) if self.signs else first

    def orientation(self, images):
        first, features = self.encode(images)
        return first, self.oriented(features)

    def shared(self, images):
        first, features = self.encode(images)
        second = self.base[1].encoder[1](first)
        return first, second, features, self.codes(second) if self.codes is not None else None

    def detect(self, images):
        first, second, features, codes = self.shared(images)
        return first, second, self.oriented(features), codes

    def upright(self, first, second):
        net = self.base[1]
        up = net.decoder[0](second, net.bridge(second))
        return self.base[2](net.classifier(net.decoder[1](first, up)))

    def forward(self, images):
        first, second, angles, codes = self.detect(images)
        maps = self.upright(first, second), angles
        return maps if codes is None else (*maps, codes)


def direction_classifier(*, fused=False):
    layers = []
    channels = 1
    for width, stride in ((8, 2), (12, 1), (16, 2), (16, 1), (20, 2), (24, 1)):
        layers.extend([
            torch.nn.Conv2d(channels, width, 3, stride, 1, bias=fused),
            torch.nn.Identity() if fused else torch.nn.BatchNorm2d(width),
            torch.nn.ReLU(inplace=True),
        ])
        channels = width
    # In the strip's own coordinates, each axis may be reversed. Class 4 is non-text.
    return torch.nn.Sequential(
        *layers, torch.nn.Conv2d(channels, 5, 1), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(1)
    )


class CropDirection(torch.nn.Module):
    """Share the direction features with an optional sign boundary regressor."""

    def __init__(self, net=None, *, weights=None):
        super().__init__()
        if net is None:
            net = direction_classifier(fused=weights is not None and "bank.0.bias" in weights)
        self.bank, self.head = net[:-3], net[-3:]
        self.fit = torch.nn.Conv2d(20, 5, 1)
        torch.nn.init.zeros_(self.fit.weight)
        torch.nn.init.zeros_(self.fit.bias)
        if weights is not None:
            (self if "fit.weight" in weights else net).load_state_dict(weights)

    def forward(self, images):
        features = self.bank(images)
        # Pool offsets by the two ends of the word. Height and shear use the interior.
        a = self.fit(features[:, :20]).mean(2)
        # The two vertical offsets share a channel.
        left, right, slope, height, shear = a.unbind(1)
        offsets = (left[:, :4], right[:, -4:], slope[:, 1:5], slope[:, -5:-1], height[:, 1:-1], shear[:, 1:-1])
        return torch.cat((self.head(features), *(v.mean(1, keepdim=True) for v in offsets)), 1)
