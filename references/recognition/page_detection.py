# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Dense line detection for printed documents."""

from functools import reduce

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from holocron.models.segmentation import UNet
from references.recognition.runtime import (
    UNIT,
    decode_boxes,
    deskew,
    original_box,  # noqa: F401
)
from synthetic.imaging import inverse, project, resize, rotation, warp

SIDE = 1280


def normalize_scan(image):
    pixels = np.asarray(image.convert("L"))
    if np.median(pixels) < 127:
        pixels = 255 - pixels

    # Estimate the paper behind the ink, including slow changes in illumination.
    def extrema(a, op):
        for axis in (0, 1):
            # Two five-point passes at strides 1 and 5 span a 25-pixel window.
            pad = [(0, 0), (0, 0)]
            pad[axis] = (12, 12)
            a = np.pad(a, pad, mode="edge")
            for step in (1, 5):
                window = np.lib.stride_tricks.sliding_window_view(a, 4 * step + 1, axis)
                a = reduce(op, np.moveaxis(window[..., ::step], -1, 0))
        return a

    background = extrema(extrema(pixels, np.maximum), np.minimum)
    return Image.fromarray(np.rint(pixels * (np.float32(255) / np.maximum(background, 1))).astype(np.uint8))


def align_scan(image, *, compact=False):
    if compact:
        return deskew(image.convert("L"))
    # Estimate the small correction that best concentrates ink in horizontal rows.
    image = normalize_scan(image)
    sample = resize_page(image, 1024)
    height, width = sample.shape
    ink = (sample < 170).astype(np.uint8) * 255
    ink = ink[height // 20 : height - height // 20, width // 20 : width - width // 20].copy()

    def score(angle):
        matrix = rotation(ink.shape[::-1], -angle)
        rows = warp(ink, matrix, ink.shape[::-1]).sum(1, dtype=np.float32)
        return float(rows @ rows)

    original = score(0)
    best, angle = max((score(step / 8), step / 8) for step in range(-24, 25))
    if best <= 1.02 * original or angle == 0:
        return image, None
    matrix = inverse(rotation(image.size, angle))
    return Image.fromarray(warp(np.asarray(image), matrix, image.size, border=255)), matrix


def line_detector(*, compact=False):
    if compact:
        # Keep subpixel information but do the convolutions at half resolution.
        return torch.nn.Sequential(
            torch.nn.PixelUnshuffle(2),
            UNet([12, 24], in_channels=4, num_classes=12),
            torch.nn.PixelShuffle(2),
        )
    return UNet([8, 16, 32], in_channels=1, num_classes=3)


def resize_page(image, side=SIDE):
    pixels = np.asarray(image.convert("L"))
    if np.median(pixels) < 127:
        pixels = 255 - pixels
    scale = side / max(image.size)
    size = tuple(max(1, round(dim * scale)) for dim in image.size)
    return resize(pixels, size)


def relative_boxes(boxes, size):
    return torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4) / torch.tensor([*size, *size])


def upright(size, quads):
    points = np.asarray(quads, np.float32)
    delta = points[:, 1] - points[:, 0]
    angle = float(np.median(np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))))
    matrix = rotation(size, angle)
    points = project(points, matrix)
    return matrix, np.hstack([points.min(1), points.max(1)])


def detector_sample(page, side=SIDE, *, compact=False):
    # Store only source pixels and rectangles. Rasterize targets per sampled patch.
    if compact:
        # Teach the detector the same upright boxes it must find after deskew.
        scale = side / max(page.image.size)
        size = tuple(round(dim * scale) for dim in page.image.size)
        pixels = resize(np.asarray(page.image), size)
        matrix, boxes = upright(size, np.asarray(page.quads) * scale)
        return warp(pixels, inverse(matrix), size, border=None), boxes
    pixels = resize_page(page.image, side)
    h, w = pixels.shape
    if page.quads is not None:
        return pixels, np.asarray(page.quads) * [w / page.image.width, h / page.image.height]
    boxes = relative_boxes([line.box for line in page.lines], page.image.size).numpy()
    return pixels, boxes * [w, h, w, h]


def _paint_strips(target, quads):
    # Intersect each pixel column with both slanted edges. An enclosing
    # rectangle would fill the gaps between consecutive skewed lines.
    _, height, width = target.shape
    candidates = (quads.max(1) > 0).all(1) & (quads.min(1) < [width, height]).all(1)
    for a, b, c, d in quads[candidates]:
        h = (c[1] + d[1] - a[1] - b[1]) / 2
        left, right = (a[0] + d[0]) / 2, (b[0] + c[0]) / 2
        inset = min(0.1 * (right - left), 0.12 * h)
        x0, x1 = max(0, round(left + inset)), min(width, round(right - inset))
        y0, y1 = max(0, int(min(a[1], b[1]))), min(height, int(max(c[1], d[1])) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        xs = np.arange(x0, x1) + 0.5
        top = np.interp(xs, [a[0], b[0]], [a[1], b[1]])
        bottom = np.interp(xs, [d[0], c[0]], [d[1], c[1]])
        centers = np.arange(y0, y1)[:, None] + 0.5
        upper, lower = centers - top, bottom - centers
        positive = np.minimum(upper, lower) >= 0.3 * (bottom - top)
        area = target[:, y0:y1, x0:x1]
        area[1, positive] = 1
        area[2, positive] = upper[positive] / UNIT
        area[3, positive] = lower[positive] / UNIT


def patch(sample, rng):
    pixels, boxes = sample
    h, w = 160, 320
    i, j = rng.randrange(pixels.shape[0] - h + 1), rng.randrange(pixels.shape[1] - w + 1)
    target = np.zeros((4, h, w), np.float32)
    target[0] = 1 - pixels[i : i + h, j : j + w] / 255
    if boxes.ndim == 3:
        _paint_strips(target, boxes - [j, i])
        return target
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


@torch.inference_mode()
def detect_page(model, image, device="cpu", *, side=SIDE, threshold=0.5):
    pixels = resize_page(image, side)
    h, w = pixels.shape
    inputs = 1 - torch.from_numpy(pixels.astype(np.float32)) / 255
    padded = F.pad(inputs, (0, -w % 8, 0, -h % 8))
    output = model(padded[None, None].to(device))[0, :, :h, :w].cpu()
    return decode_boxes(output[0].sigmoid().numpy(), F.softplus(output[1:]).numpy() * UNIT, image.size, threshold)
