# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Stream code localization patches, including symbols damaged after printing."""

import math
import string

import holocron_print as native
import numpy as np
import torch

from synthetic.imaging import inverse, jpeg, project, resize, warp

from .scenes import _code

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
    dest = _SIDE * np.array([rng.uniform(0.18, 0.82), rng.uniform(0.18, 0.82)])
    return np.column_stack((axes, dest - axes @ center))


def _sample(page):
    scale = 1536 / max(page.image.size)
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
        else:
            anchors.append(q.mean(0))
    return pixels, anchors, codes


def _crop(sample, rng, focus=False):
    image, anchors, codes = sample
    if focus and codes:
        center = rng.choice(codes)[1].mean(0)
    elif anchors and rng.random() < 0.8:
        center = rng.choice(anchors)
    else:
        center = np.array([rng.random() * n for n in image.shape[::-1]])
    scale = rng.uniform(0.5, 1.5) if focus else math.exp(rng.uniform(-0.65, 1.45))
    matrix = _place(center, scale, rng)
    if not focus and rng.random() < 0.45:
        matrix = np.column_stack((np.eye(2), np.rint(_SIDE / 2 - center)))
        scale = 1
    window = inverse(matrix)
    x, y = np.maximum(0, (center - 1.3 * _SIDE / scale).astype(int))
    window[:, 2] -= [x, y]
    span = math.ceil(2.6 * _SIDE / scale)
    patch = image[y : y + span, x : x + span]
    if not codes and rng.random() < 0.2:
        # Thin, regularly spaced table rules are hard negatives for linear codes.
        patch = patch.copy()
        spacing = rng.randint(8, 40)
        patch[np.arange(len(patch)) % spacing < rng.randint(1, 3)] = rng.randint(20, 200)
        if rng.random() < 0.5:
            patch[:, :: rng.randint(32, 180)] = rng.randint(20, 200)
    pixels = warp(patch, window, (_SIDE, _SIDE), border=255)
    target = np.zeros((2, *_GRID.shape[:2]), bool)
    for kind, q in codes:
        _paint(target, kind, project(q, matrix))
    return pixels, target


def _symbol(qr, rng):
    kind = "QRCode" if qr else rng.choice(("Code128", "Code128", "EAN13", "EAN8", "Code39"))
    if kind.startswith("EAN"):
        text = "".join(rng.choices(string.digits, k=12 if kind == "EAN13" else 7))
    else:
        n = rng.choice((9, 13, 16, 24, 40, 65, 112)) if qr else rng.randint(4, 14)
        text = "".join(rng.choices(string.ascii_uppercase + string.digits, k=n))
    raw = np.asarray(_code(text, 0, kind)[0])
    y, x = np.where(raw < 128)
    left, top, right, bottom = x.min(), y.min(), x.max() + 1, y.max() + 1
    return raw, np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])


def _stamp(sample, symbol, qr, rng):
    pixels, target = _crop(sample, rng)
    raw, corners = symbol
    h, w = raw.shape
    # Small symbols on a page often have less than one pixel per narrow bar.
    width = math.exp(rng.uniform(math.log(40 if qr else 80), math.log(1200)))
    height = width if qr else width * rng.uniform(0.14, 0.58)
    matrix = _place([w / 2, h / 2], [width / w, height / h], rng)
    _paint(target, qr, project(corners, matrix))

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
        card = np.frombuffer(native.blur(card.tobytes(), card.shape[::-1], w / width, 2, 1), np.uint8).reshape(
            card.shape
        )
    window = inverse(matrix)
    window[:, 2] += 1
    window *= 3
    label = warp(card, window, pixels.shape, border=255, cubic=True)
    mask = warp(np.full_like(card, 255), window, pixels.shape)
    low, high = rng.randint(0, 95), rng.randint(155, 255)
    if rng.random() < 0.12:
        low, high = high, low
    image = np.where(mask > 127, np.linspace(low, high, 256, dtype=np.uint8)[label], pixels)
    if rng.random() < 0.8:
        image = np.frombuffer(
            native.blur(image.tobytes(), image.shape, rng.uniform(0.15, min(1.1, 0.004 * width + 0.24)), 2, 1), np.uint8
        ).reshape(image.shape)
    if rng.random() < 0.2:
        image = np.asarray(jpeg(image, rng.randint(35, 90)))
    return image, target


def code_batches(pages, scenes, rng, steps):
    normal, mixed = pages.windows(rng, 8), scenes.windows(rng, 12)
    for step in range(steps):
        if step % 64 == 0:
            backgrounds = [_sample(page) for page in next(normal)]
            others = [_sample(page) for page in next(mixed)]
            positives = [sample for sample in others if sample[2]] or others
            bank = [[_symbol(k, rng) for _ in range(32)] for k in (0, 1)]
        batch = [
            _crop(rng.choice(backgrounds), rng),
            _crop(rng.choice(others), rng),
            _crop(rng.choice(positives), rng, True),
        ]
        batch.extend(_stamp(rng.choice(backgrounds), rng.choice(bank[k]), k, rng) for k in (0, 1) for _ in range(2))
        images, labels = zip(*batch, strict=True)
        yield (
            torch.from_numpy(np.stack(images)[:, None]).float().div_(-255).add_(1),
            torch.from_numpy(np.stack(labels)).float(),
        )
