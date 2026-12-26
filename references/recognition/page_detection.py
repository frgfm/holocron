# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Dense line detection for printed documents."""

import numpy as np
import torch
import torch.nn.functional as F

from holocron.models.segmentation import UNet
from references.recognition.runtime import UNIT
from synthetic.imaging import inverse, project, resize, rotation, warp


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


def patch(sample, rng):
    pixels, boxes = sample
    h, w = 160, 320
    i = rng.randrange(max(1, pixels.shape[0] - h + 1))
    j = rng.randrange(max(1, pixels.shape[1] - w + 1))
    # Leave white padding and empty targets beyond the edges of narrow receipts.
    crop = pixels[i : i + h, j : j + w]
    target = np.zeros((4, h, w), np.float32)
    target[0, : crop.shape[0], : crop.shape[1]] = 1 - crop / 255
    h, w = crop.shape
    for left, top, right, bottom in boxes - [j, i, j, i]:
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

    def orientation(self, images):
        pixels = self.base[0](images)
        first = self.base[1].encoder[0](pixels)
        # The frozen print filters suppress light strokes on dark signs.
        return first, self.oriented(torch.cat((first, pixels), 1) if self.signs else first)

    def detect(self, images):
        first, angles = self.orientation(images)
        second = self.base[1].encoder[1](first)
        return first, second, angles, self.codes(second) if self.codes is not None else None

    def upright(self, first, second):
        net = self.base[1]
        up = net.decoder[0](second, net.bridge(second))
        return self.base[2](net.classifier(net.decoder[1](first, up)))

    def forward(self, images):
        first, second, angles, codes = self.detect(images)
        maps = self.upright(first, second), angles
        return maps if codes is None else (*maps, codes)


def direction_classifier():
    layers = []
    channels = 1
    for width, stride in ((8, 2), (12, 1), (16, 2), (16, 1), (20, 2), (24, 1)):
        layers.extend([
            torch.nn.Conv2d(channels, width, 3, stride, 1, bias=False),
            torch.nn.BatchNorm2d(width),
            torch.nn.ReLU(inplace=True),
        ])
        channels = width
    # In the strip's own coordinates, each axis may be reversed. Class 4 is non-text.
    return torch.nn.Sequential(
        *layers, torch.nn.Conv2d(channels, 5, 1), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(1)
    )


class CropDirection(torch.nn.Module):
    """Share the direction features with an optional sign boundary regressor."""

    def __init__(self, net=None):
        super().__init__()
        if net is None:
            net = direction_classifier()
        self.bank, self.head = net[:-3], net[-3:]
        self.fit = torch.nn.Conv2d(20, 5, 1)
        torch.nn.init.zeros_(self.fit.weight)
        torch.nn.init.zeros_(self.fit.bias)

    def forward(self, images):
        features = self.bank(images)
        # Pool offsets by the two ends of the word. Height and shear use the interior.
        a = self.fit(features[:, :20]).mean(2)
        offsets = torch.stack(
            (
                a[:, 0, :4].mean(1),
                a[:, 1, -4:].mean(1),
                a[:, 2, 1:5].mean(1),
                a[:, 2, 7:11].mean(1),
                a[:, 3, 1:-1].mean(1),
                a[:, 4, 1:-1].mean(1),
            ),
            1,
        )
        return torch.cat((self.head(features), offsets), 1)
