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
