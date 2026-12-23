# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Stream code localization patches, including symbols damaged after printing."""

import math
import string

import numpy as np
import torch
from PIL import Image, ImageDraw

from synthetic.imaging import inverse, jpeg, project, resize, warp

from .lines import _blur, plates
from .raster import native_strips
from .scenes import _code, identifier

_SIDE = 288
_GRID = np.stack(np.meshgrid(*[np.arange(4, _SIDE, 8, dtype=np.float32)] * 2), axis=-1)


def _paint(target, channel, quad):
    # A pixel represents an 8x8 detector cell. Keep the two classes separate.
    u, v = quad[[1, 3]] - quad[0]
    x, y = np.moveaxis(_GRID - quad.mean(0), 2, 0)
    target[channel] |= (abs(x * u[0] + y * u[1]) < u @ u / 2) & (abs(x * v[0] + y * v[1]) < v @ v / 2)


def _place(center, scale, rng):
    angle = math.radians(90 * rng.randrange(4) + rng.uniform(-1, 1) * rng.choice((0, 3, 10, 45)))
    c, s = math.cos(angle), math.sin(angle)
    axes = np.float32([[c, -s], [s, c]]) * scale
    if rng.random() < 0.25:
        axes[:, 0] *= -1
    dest = _SIDE * np.array([rng.uniform(0.18, 0.82) for _ in range(2)])
    return np.column_stack((axes, dest - axes @ center))


def _sample(page, scenes=False):
    edge = max(page.image.size)
    scale = min(960 / edge, 1) if scenes else 1536 / edge
    size = tuple(max(1, round(n * scale)) for n in page.image.size)
    pixels = resize(np.asarray(page.image), size, threads=1)
    codes = []
    anchors = list(np.mean(page.quads, 1) * scale) if page.quads else []
    for region in page.regions or ():
        q = np.float32(region["quad"]) * scale
        if region["kind"] in {"qr", "barcode"}:
            # The dispatch labels include the blank margin (quiet zone).
            qr = int(region["kind"] == "qr")
            u = (q[1] - q[0]) * (4 / 29 if qr else 0.08)
            v = (q[3] - q[0]) * (4 / 29 if qr else 0)
            codes.append((qr, q + np.array([u + v, v - u, -v - u, u - v])))
        elif scenes and region["kind"] in {"logo", "icon", "chart", "plate"}:
            codes.append((3 if region["kind"] == "plate" else 2, q))
        else:
            anchors.append(q.mean(0))
    return pixels, anchors, codes


def _crop(sample, rng, focus=False, channels=2):
    image, anchors, codes = sample
    if focus and codes:
        kind, quad = rng.choice(codes)
        center = quad.mean(0)
    elif anchors and rng.random() < 0.8:
        center = rng.choice(anchors)
    else:
        center = np.array([rng.random() * n for n in image.shape[::-1]])
    scale = rng.uniform(0.5, 1.5) if focus else math.exp(rng.uniform(-0.65, 1.45))
    if focus and codes and kind == 3:
        scale = rng.uniform(76, 306) / np.linalg.norm(quad[1] - quad[0])
    matrix = _place(center, scale, rng)
    direct = not focus and rng.random() < 0.45
    if direct:
        matrix = np.column_stack((np.eye(2), np.rint(_SIDE / 2 - center)))
        scale = 1
    x, y = np.maximum(0, (center - 1.3 * _SIDE / scale).astype(int))
    span = math.ceil(2.6 * _SIDE / scale)
    patch = image[y : y + span, x : x + span]
    window = inverse(matrix)
    window[:, 2] -= [x, y]
    if not codes and rng.random() < 0.2:
        # Thin, regularly spaced table rules are hard negatives for linear codes.
        patch = patch.copy()
        spacing = rng.randint(8, 40)
        patch[np.arange(len(patch)) % spacing < rng.randint(1, 3)] = rng.randint(20, 200)
        if rng.random() < 0.5:
            patch[:, :: rng.randint(32, 180)] = rng.randint(20, 200)
    if direct:
        u, v = map(int, window[:, 2])
        pixels = np.full((_SIDE, _SIDE), 255, np.uint8)
        src = patch[max(v, 0) : v + _SIDE, max(u, 0) : u + _SIDE]
        pixels[max(-v, 0) : max(-v, 0) + len(src), max(-u, 0) : max(-u, 0) + src.shape[1]] = src
    else:
        pixels = warp(np.ascontiguousarray(patch), window, (_SIDE, _SIDE), border=255)
    target = np.zeros((channels, *_GRID.shape[:2]), bool)
    for kind, q in codes:
        _paint(target, kind, project(q, matrix))
    return pixels, target


def _symbol(qr, rng):
    kind = "QRCode" if qr else rng.choice(("Code128", "Code128", "EAN13", "EAN8", "Code39"))
    if kind.startswith("EAN"):
        chars, n = string.digits, 12 if kind == "EAN13" else 7
    else:
        chars = string.ascii_uppercase + string.digits
        n = rng.choice((9, 13, 16, 24, 40, 65, 112)) if qr else rng.randint(4, 14)
    raw = np.asarray(_code("".join(rng.choices(chars, k=n)), 0, kind)[0])
    y, x = np.nonzero(raw < 128)
    left, top, right, bottom = x.min(), y.min(), x.max() + 1, y.max() + 1
    return raw, np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])


def _stamp(sample, symbol, qr, rng, channels=2):
    pixels, target = _crop(sample, rng, channels=channels)
    raw, corners = symbol
    h, w = raw.shape
    # Small symbols on a page often have less than one pixel per narrow bar.
    width = math.exp(rng.uniform(math.log(40 if qr else 80), math.log(1200)))
    height = width if qr else width * rng.uniform(0.14, 0.58)
    matrix = _place([w / 2, h / 2], [width / w, height / h], rng)

    # Erase bars or finder patterns without changing the region label.
    card = np.pad(raw, 1, constant_values=255)
    if rng.random() < 0.38:
        if qr:
            n = rng.randint(6, min(12, w // 3))
            card[:n, :n] = card[:n, -n:] = 255
        else:
            x = rng.randrange(w // 4, 2 * w // 3)
            card[:, x : x + round(w * rng.uniform(0.04, 0.2))] = 255
    card = card.repeat(3, 0).repeat(3, 1)
    if width < 2 * w:
        card = _blur(card, w / width)
    window = inverse(matrix)
    window[:, 2] += 1
    window *= 3
    label = warp(card, window, pixels.shape, border=255, cubic=True)
    mask = warp(np.full_like(card, 255), window, pixels.shape) > 127
    if sample[2]:
        target[:, mask[4::8, 4::8]] = False
    _paint(target, qr, project(corners, matrix))
    low, high = rng.randint(0, 95), rng.randint(155, 255)
    if rng.random() < 0.12:
        low, high = high, low
    image = np.where(mask, np.linspace(low, high, 256, dtype=np.uint8)[label], pixels)
    if rng.random() < 0.8:
        image = _blur(image, rng.uniform(0.15, min(1.1, 0.004 * width + 0.24)))
    if rng.random() < 0.2:
        image = np.asarray(jpeg(image, rng.randint(35, 90)))
    return image, target


def _panels(fonts, rng):
    labels = [
        rng.choice(("LINE ", "ID ", "LOT ", "SN ", "")) + identifier(rng, "serial")[: rng.randint(4, 16)]
        for _ in range(32)
    ]
    negatives = native_strips(rng.choice(fonts), rng.randint(16, 36), rng.randint(350, 740), 0, labels)
    return [np.frombuffer(raw, np.uint8).reshape(size[::-1]) for size, raw, _ in negatives], [
        a for a, _ in plates(rng, fonts, 48)
    ]


def _street(rng, samples, positive):
    # Reflections, trim and grille patterns. Framed UI labels look deceptively
    # similar to a registration and must never acquire a positive mask.
    side = _SIDE
    frame = Image.new("L", (side, side), rng.randrange(256) if positive else 255)
    draw = ImageDraw.Draw(frame)
    if positive or rng.random() < 0.45:
        for _ in range(rng.randrange(5, 16)):
            x, y = rng.randint(-130, 278), rng.randint(-80, 280)
            w, h = rng.randint(30, 320), rng.randint(4, 100)
            draw.rounded_rectangle((x, y, x + w, y + h), rng.randrange(16), rng.randrange(256))
            if rng.random() < 0.25:
                for t in range(y, y + h, rng.randint(4, 16)):
                    draw.line((x, t, x + w, t), rng.randrange(256), rng.randint(1, 5))
    target = np.zeros((4, *_GRID.shape[:2]), bool)
    src = rng.choice(samples[int(positive)])
    w = rng.randint(72, 282)
    h = round(w / rng.uniform(3.3, 5.4)) if positive else rng.randint(12, 48)
    x, y = rng.randint(72, 216) - w // 2, rng.randint(58, 230) - h // 2
    tight = rng.random() < 0.26
    if tight:
        # A selected field may have almost no surrounding pixels.
        w = rng.randint(188, 288)
        h = round(w / rng.uniform(3.6, 5.2)) if positive else rng.randint(15, 48)
        x, y = rng.randint(0, (side - w) // 2), rng.randint(0, 16)
    panel = Image.fromarray(resize(src, (w, h), threads=1))
    if positive:
        if rng.random() < 0.7:
            draw.rectangle((x - 6, y - 4, x + w + 6, y + h + 5), rng.randrange(76))
        frame.paste(panel, (x, y))
    else:
        draw.rectangle((x - 22, y - 12, x + w + 22, y + h + 12), 255, rng.choice((0, 127, 255)), rng.randint(1, 3))
        frame.paste(0, (x, y), panel)
    angle = rng.uniform(-0.2, 0.2) if rng.random() < 0.78 else rng.uniform(-1.6, 1.6)
    c, s = math.cos(angle), math.sin(angle)
    matrix = np.eye(2) if tight else np.array([[c, -s], [s, c]])
    center = np.array([x + w / 2, y + h / 2])
    matrix = np.column_stack((matrix, center - matrix @ center))
    if positive:
        _paint(target, 3, project(np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]), matrix))
    gray = np.asarray(frame) if tight else warp(np.asarray(frame), inverse(matrix), frame.size, border=None, threads=1)
    low, high = rng.randint(0, 87), rng.randint(130, 255)
    if rng.random() < 0.2:
        low, high = high, low
    gray = _blur(np.linspace(low, high, 256, dtype=np.uint8)[gray], rng.uniform(0.2, 1.65))
    if tight:
        gray = gray.copy()
        gray[y * 2 + h :, :] = gray[:, x * 2 + w :] = 255
    return gray, target


def code_batches(pages, scenes, rng, steps, *, fonts=None):
    channels = 4 if fonts else 2
    normal, mixed = pages.windows(rng, 8), scenes.windows(rng, 12)
    for step in range(steps):
        if step % 64 == 0:
            backgrounds = [_sample(page) for page in next(normal)]
            others = [_sample(page, bool(fonts)) for page in next(mixed)]
            positives = [sample for sample in others if sample[2]] or others
            bank = [[_symbol(k, rng) for _ in range(32)] for k in (0, 1)]
        if fonts and step % 24 == 0:
            panels = _panels(fonts, rng)
        batch = [
            _crop(rng.choice(backgrounds), rng, channels=channels),
            _crop(rng.choice(others), rng, channels=channels),
            _crop(rng.choice(positives), rng, True, channels),
            *(_street(rng, panels, positive) for positive in ((False, True, True) if fonts else ())),
            *(_stamp(rng.choice(backgrounds), rng.choice(bank[k]), k, rng, channels) for k in (0, 0, 1, 1)),
        ]
        images, labels = zip(*batch, strict=True)
        yield (
            torch.from_numpy(np.stack(images)[:, None]).float().div_(-255).add_(1),
            torch.from_numpy(np.stack(labels)).float(),
        )
