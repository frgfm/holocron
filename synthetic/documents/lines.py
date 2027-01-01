# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Stream variable-width printed lines and synthetic page crops for the compact reader."""

import hashlib
import string
from collections import defaultdict
from contextlib import suppress
from itertools import islice

import holocron_print as native
import numpy as np
import torch
from PIL import Image, ImageDraw

from references.recognition.data import collate_lines, required_frames
from references.recognition.documents import DOCUMENT_ALPHABET
from references.recognition.orientation import axes, rectified_strips
from references.recognition.runtime import fit, ink, sign_ink
from synthetic.imaging import jpeg, resize, warp

from .capture import pin_grid
from .layout import TYPE_FONTS, _amount, _paragraph
from .raster import native_strips
from .receipts import receipt_text, register_field, thermal
from .scenes import identifier, sign_pair

# The extra historical and scientific characters also occur in SYNTH-OCR.
PRINT = DOCUMENT_ALPHABET + r"\^{}~`•±×©áíóúÁÍÓÚñÑß‘§†¥"  # noqa: RUF001
LONG_S = "\N{LATIN SMALL LETTER LONG S}"
ALPHABET = PRINT + LONG_S + "¹²³≤≥µμ✓✗"


def font_data(directory, records):
    def load(record):
        path = directory / record["file"]
        if path.parent != directory:
            raise ValueError("expected a font filename")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"font checksum mismatch: {path}")
        native_strips(data, 24, 400, 0, [PRINT])
        return data

    return [load(record) for record in records]


def _blur(a, sigma):
    return np.frombuffer(native.blur(a.tobytes(), a.shape[::-1], sigma, 2, 1), np.uint8).reshape(a.shape)


def strip_tensor(a, rng=None, strength=1.0, text="", edges=None, *, worn=False, scale=1.0, occupancy=0.86):
    """Fit the ink in 32 rows. Only training has labels and advance boundaries.

    Returns:
        image with white padding and optional character centers in CTC frames
    """
    shift, slope, margin = 0.0, 0.0, 4
    if rng:
        scale, occupancy = scale * rng.uniform(0.82, 1.15), rng.uniform(0.69, 0.93)
        shift, margin = rng.uniform(-1.6, 1.6), rng.randint(2, 8)
        if worn and rng.random() < 0.2:
            scale, occupancy = rng.uniform(0.58, 1.15), rng.uniform(0.48, 0.79)
        if rng.random() < 0.5:
            tilt = min(10, (1 - occupancy) * 32) if worn else 4
            slope = rng.uniform(-1, 1) * tilt * strength
        if rng.random() < 0.38 * strength:
            a = _blur(a, rng.uniform(0.35, 1.02))
        if rng.random() < 0.26 * strength:
            amount = rng.uniform(-0.65, 0.84)
            a = np.frombuffer(native.spread(a.tobytes(), a.shape[::-1], -amount, 1), np.uint8).reshape(a.shape)
        if rng.random() < 0.15 * strength:
            a = np.asarray(jpeg(a, rng.randint(25, 85)))
        if rng.random() < (0.24 if worn else 0.08) * strength:
            limit = rng.randint(40, 130) if worn else 45
            maximum = limit if worn else limit + 1
            noise = np.random.default_rng(rng.getrandbits(32)).integers(-limit, maximum, a.shape, dtype=np.int16)
            a = (a + noise).clip(0, 255).astype(np.uint8)
        if worn and rng.random() < 0.18:
            # Binarization and a faded scanline simulate thermal print.
            a = (a > rng.randint(65, 138)).astype(np.uint8) * 255
            if rng.random() < 0.4:
                a[rng.randrange(len(a))] //= 5
    a, sx = fit(a, scale, occupancy, shift, slope, margin, 4 * required_frames(text))
    if rng and rng.random() < 0.2 * strength:
        a = ((a.astype(np.float32) - rng.uniform(0, 90)) * rng.uniform(1.15, 2.4)).clip(0, 255).astype(np.uint8)
    if rng and rng.random() < 0.36:
        gain, bias = rng.uniform(0.65, 1.12), rng.uniform(-6, 21) * strength
        a = np.rint(abs(a.astype(np.float32) * gain + bias)).clip(0, 255).astype(np.uint8)
    centers = None
    if edges is not None:
        stops = np.asarray(edges)
        centers = (
            np.rint(((stops[1:] + stops[:-1]) * sx / 2 + margin - 0.5) / 4).astype(int).clip(0, a.shape[1] // 4 - 1)
        )
    return torch.from_numpy(1 - a[None].astype(np.float32) * (1 / 127.5)), centers


def _text(rng, n, prose, fine=False):
    p = rng.random()
    if fine and p < 0.1:
        return receipt_text(rng, rng.choice((4, 6, 6, 8, 11, 12)))
    if p < (0.62 if fine else 0.52):
        s = (
            rng.choice(prose)
            if prose and rng.random() < (0.94 if fine else 0.88)
            else _paragraph(rng, rng.choice((True, False)))
        )
        start = rng.randint(0, max(0, len(s) - n))
        return s[start : start + n].strip() or "X"
    if p < 0.66:
        return " ".join(
            _amount(rng.randint(-10000000, 10000000), rng.choice((True, False))) + rng.choice(("", " %", " €", " USD"))
            for _ in range(1 + n // 10)
        )[:n].strip()
    if p < 0.73:
        chars = "1lI0OcoeaS5Z28B6GVUQPrnmuvwfijftçéèê.:- +/ "
    elif p < 0.8:
        chars = string.ascii_uppercase + string.digits * 2 + " .:,/-+#@_()*= "
    elif p < 0.88:
        chars = PRINT
    else:
        chars = string.ascii_lowercase * 3 + string.ascii_uppercase + string.digits + "             .,"
    return "".join(rng.choices(chars, k=n)).strip() or "E"


def key_crops(corpus, rng):
    """Keep perspective and blur on individual labels.

    Yields:
        Ink mask and text, or an empty CTC target for an icon.
    """
    for page in map(corpus._read, corpus.offsets):
        if page.layout not in {"keyboard", "controls"}:
            continue
        gray = np.asarray(page.image)
        keys = ((line.text, q) for line, q in zip(page.lines, page.quads, strict=True) if len(line.text) <= 2)
        marks = (("", r["quad"]) for r in page.regions or () if r["kind"] in {"icon", "logo"})
        for text, quad in (*keys, *marks):
            points = np.asarray(quad)
            pad = np.ptp(points, axis=0).max() * rng.uniform(0.1, 0.28)
            left, top = np.maximum(0, np.rint(points.min(0) - pad).astype(int))
            r, b = np.rint(points.max(0) + pad).astype(int)
            tile = gray[top:b, left:r]
            if min(tile.shape) >= 5 and np.ptp(tile) >= 24:
                mask = ink(tile)
                if min(mask.shape) >= 3 and mask.shape[1] <= 3 * len(mask):
                    yield mask, text


def _crops(pages, propose=None):
    groups = defaultdict(list)
    prose = []
    alphabet, printable = set(ALPHABET), set(PRINT)
    for page in pages:
        gray = np.asarray(page.image if page.image.mode == "L" else page.image.convert("L"))
        quads, texts = [], []
        for line, points in zip(page.lines, page.quads, strict=True):
            text = line.text.strip()
            if not text or len(text) > 112 or not (chars := set(text)).issubset(alphabet):
                continue
            if len(text) >= 20 and chars <= printable:
                prose.append(text)
            quad = np.asarray(points, np.float32)
            if text.endswith("-") and page.renderer is None:
                # The supplied rectangle can end just before a hyphenation mark.
                quad = quad.copy()
                dx, dy = quad[3] - quad[0]
                quad[1:3] += np.array([dy, -dx]) * 0.32
            quads.append(quad)
            texts.append(text)
        if propose and quads:
            quads = _boundaries(quads, propose(gray, page.layout in {"receipt", "register"}))
        for text, raw in zip(texts, rectified_strips(gray, quads), strict=True):
            a = ink(raw)
            h, w = a.shape
            if h and 2 <= w < 82 * h:
                groups[round(w / h / 7)].append((a, text))
    return list(groups.values()), prose


def _boundaries(quads, boxes):
    # Keep the original label only when the detector sees one unambiguous line.
    # Work in blocks to bound memory on dense ledgers.
    if not boxes:
        return quads
    result = np.array(quads, dtype=np.float32, copy=True)
    lo, hi = result.min(1), result.max(1)
    pad = (hi[:, 1] - lo[:, 1]) * 0.12
    for start in range(0, len(boxes), 64):
        pred = np.asarray(boxes[start : start + 64])
        a, b = pred[:, None, :2], pred[:, None, 2:]
        overlap = (np.minimum(hi, b) - np.maximum(lo, a)).clip(min=0).prod(2)
        coverage = overlap / np.maximum(1, (hi - lo).prod(1))
        pure = overlap / np.maximum(1, (b - a).prod(2))
        # A long line can lose several letters even when most of its area remains.
        ends = (a[..., 0] <= lo[:, 0] + pad) & (b[..., 0] >= hi[:, 0] - pad)
        i = np.flatnonzero((ends & (coverage > 0.8) & (pure > 0.5)).any(1) & ((coverage > 0.1).sum(1) == 1))
        j = coverage[i].argmax(1)
        result[j] = pred[i][:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    return result


def _till(fonts, mono, rng, *, register=False):
    # Keep one field type per batch so short prices often reach the right edge.
    kind = rng.choice((*range(17), 0, 1, 4, 6, 6, 6, 6, 12, 14, 14, 15, 16))
    for _ in range(4):
        texts = [
            receipt_text(rng, kind) if kind < 12 else register_field(rng, kind, amounts=register) for _ in range(8)
        ]
        size = rng.randint(12, 36)
        face = rng.choice(mono if mono and rng.random() < 0.52 else fonts)
        weight = rng.choice((350, 400, 400, 400, 450, 500, 600, 700))
        tracking = rng.choice((0.0, 0.0, rng.uniform(0.015, 0.155) * size))
        space = rng.uniform(0.02, 0.26) * size if rng.random() < 0.25 else 0.0
        batch = native_strips(face, size, weight, tracking, texts, False, space)
        for (shape, data, stops), text in zip(batch, texts, strict=True):
            ink = np.frombuffer(data, np.uint8).reshape(shape[::-1])
            edges = stops
            if kind == 6 and rng.random() < 0.62:
                # A faint separator and uneven spacing should still represent one amount.
                left, right = map(round, stops[-4:-2])
                gap = rng.randint(1, max(1, size // 3))
                ink = np.concatenate((ink[:, :right], np.zeros((len(ink), gap), np.uint8), ink[:, right:]), axis=1)
                if rng.random() < 0.55:
                    ink[:, max(0, left) : right] //= 2
                edges = np.array(stops, np.float32)
                edges[-3:] += gap
            if rng.random() < 0.82:
                # Sample the printer grid before blurring the printed dots.
                h, w = ink.shape
                height = rng.randint(9, 23)
                width = max(len(text) * 4, round(w * height / h * rng.uniform(0.69, 1.15)))
                edges = np.asarray(edges) * (width / w)
                ink = thermal(resize(ink, (width, height), threads=1), rng)
            pixels, centers = strip_tensor(
                ink, rng if rng.random() < 0.82 else None, text=text, edges=edges, worn=rng.random() < 0.25
            )
            yield (pixels, text), centers


def _fine_strip(a, edges, text, rng, typed):
    h, w = a.shape
    if typed:
        # A weak or misaligned typebar affects a whole glyph at once.
        noise = np.random.default_rng(rng.getrandbits(64))
        glyph = np.searchsorted(edges[1:], np.arange(w))
        shift = noise.integers(-1, 2, len(text) + 1)[glyph]
        y = np.arange(h + 2)[:, None] - 1 + shift
        a = np.where((y >= 0) & (y < h), a[y.clip(0, h - 1), np.arange(w)], 0)
        a = np.minimum(255, a * noise.uniform(0.6, 1.3, len(text) + 1)[glyph]).astype(np.uint8)
    elif rng.random() < 0.52:
        # Reduce the optical resolution before normalizing the line to 32 rows.
        height = rng.randint(7, 17)
        width = max(len(text) * 3, round(w * height / h * rng.uniform(0.85, 1.1)))
        a = resize(a, (width, height), threads=1)
        edges = np.asarray(edges) * width / w
    return strip_tensor(a, rng if rng.random() < 0.85 else None, 1.0, text, edges, worn=typed or rng.random() < 0.24)


def resolution(step, steps):
    # Keep at least 60% of updates at full resolution, including the last step of short runs.
    return 0.75 if step < steps // 5 else 0.875 if step < 2 * steps // 5 else 1.0


def _printed(a, text, rng, till):
    # Quantize the print grid first. A scanner samples the already damaged ink.
    h, w = a.shape
    if till:
        rows = rng.randint(10, 25)
        cols = max(3 * len(text), round(w * rows / h * rng.triangular(0.5, 1, 0.72)))
        a = resize(a, (cols, rows), threads=1)
        pitch = rng.triangular(0.86, 2.85, 1.5)
        size = round(cols * pitch), round(rows * pitch)
        image = Image.fromarray(255 - thermal(a, rng))
        pins = pitch > 1.5 and rng.random() < 0.6
        image = pin_grid(image, size, pitch, rng) if pins else image.resize(size, Image.Resampling.BILINEAR)
        a = _blur(255 - np.asarray(image), pitch * rng.uniform(0.15, 0.48))
    else:
        a = _blur(a, rng.uniform(0.16, 0.65))
        noise = np.random.default_rng(rng.getrandbits(64))
        cutoff = rng.randint(68, 155)
        cut = noise.integers(cutoff - 26, cutoff + 27, a.shape, dtype=np.int16)
        cut += noise.integers(-24, 25, w, dtype=np.int16)
        inked = np.zeros((h + 8, w + 8), np.uint8)
        inked[4:-4, 4:-4] = np.uint8(a > cut) * 255
        a = inked
        # A rule or cell edge may touch the type before the copier reduces it.
        if rng.random() < 0.36:
            y = rng.choice((1, h + rng.randint(2, 6)))
            a[y : y + rng.randint(1, 3), : rng.randint(w // 2, w + 8)] = 255
        if rng.random() < 0.12:
            a[:, rng.choice((1, -2))] = 255
        scale = rng.triangular(5.5, 14, 8.5) / h
        size = max(1, round((w + 8) * scale * rng.uniform(0.96, 1.2))), round((h + 8) * scale)
        a = np.asarray(Image.fromarray(a).resize(size))
    return strip_tensor(ink(255 - a, scan=True), rng if rng.random() < 0.35 else None, 0.34, text)[0]


def _press(fonts, typed, prose, rng):
    till = rng.random() < 0.5
    length = rng.randint(6, 32)
    for _ in range(4):
        size = rng.randint(21, 38)
        weight = rng.randint(250 if till else 350, 540)
        face = rng.choice(typed if typed and not till and rng.random() < 0.7 else fonts)
        texts = [
            receipt_text(rng, rng.randrange(12))
            if till and rng.random() < 0.35
            else _text(rng, rng.randint(length // 2, length), prose, True)
            for _ in range(8)
        ]
        if rng.random() < (0.7 if till else 0.4):
            texts = [t.upper() for t in texts]
        tracking = rng.uniform(-0.02, 0.05 if till else 0.04) * size
        for ((w, h), data, _), t in zip(native_strips(face, size, weight, tracking, texts), texts, strict=True):
            yield _printed(np.frombuffer(data, np.uint8).reshape(h, w), t, rng, till), t


def batches(corpus, fonts, rng, codec, steps, *, stage="reader", progressive=True, propose=None):
    """Mix realigned page crops with live, width-bucketed Rust renders.

    Yields:
        images, frame lengths, labels and optional frame targets
    """
    worn, receipts, fine = stage != "reader", stage in {"receipts", "register"}, stage in {"print_tuning", "fine_print"}
    historic = []
    for face in fonts if worn else ():
        # Only some fonts can render a long s.
        with suppress(ValueError):
            native_strips(face, 20, 400, 0, [LONG_S])
            historic.append(face)
    windows = corpus.windows(rng)
    if receipts or fine:
        _, mono = field_fonts(corpus, fonts)
    if stage == "fine_print":
        faces = zip(fonts, corpus.recipe["fonts"], strict=True)
        typefaces = [f for f, r in faces if r["family"] in TYPE_FONTS]
    for step in range(steps):
        if step % 128 == 0:
            groups, prose = _crops(next(windows), propose if step % 256 == 0 else None)
        # Bound the introductory curriculum even when scaling to millions of lines.
        fraction = 1.0 if worn else min(1.0, step / min(steps, 10000))
        strength = min(1.0, 0.12 + fraction * 5)
        # Preserve the reader's 32 rows and scale ink and frame targets together.
        scale = resolution(step, steps) if progressive and not worn else 1.0
        samples = []
        hints = []
        # Mix live fields with crops that have already passed through a camera simulation.
        crop_rate = 0.78 if receipts else 0.2 if fraction < 0.45 else 0.36
        if stage == "fine_print" and (step % 5 != 4 or not groups):
            samples = list(_press(fonts, typefaces, prose, rng))
        elif receipts and step % 5:
            samples, hints = zip(*_till(fonts, mono, rng, register=stage == "register"), strict=True)
        elif groups and fraction > 0.12 and rng.random() < crop_rate:
            group = rng.choices(groups, weights=list(map(len, groups)))[0]
            for a, text in rng.choices(group, k=32):
                augment = rng if not (fine or receipts) or rng.random() < (0.45 if receipts else 0.72) else None
                weathered = rng.random() < 0.30 if fine else worn
                samples.append((strip_tensor(a, augment, strength, text, worn=weathered, scale=scale)[0], text))
        else:
            n = (
                rng.randint(3, rng.choice((20, 42, 58, 68)))
                if fine
                else rng.randint(2, 12 if fraction < 0.1 else 24 if fraction < 0.32 else 44)
            )
            for _ in range(4):
                texts = [_text(rng, rng.randint(round(n * 0.65), n + 1), prose, fine) for _ in range(8)]
                caps = rng.random() < 0.12
                if caps:
                    texts = [t.title() for t in texts]
                elif rng.random() < 0.13:
                    texts = [t.upper() for t in texts]
                size = rng.randint(20 if fraction < 0.1 else 12, 40)
                weight = rng.choice((320, 380, 400, 400, 400, 450, 500, 600, 700, 780))
                tracking = rng.choice((0.0, 0.0, 0.0, 0.0, rng.random() * size * (0.045 if fine else 0.065)))
                # Justification widens the gap without adding a space to the target.
                extra = rng.uniform(0, 0.42) * size if rng.random() < (0.21 if fine else 0.14) else 0.0
                typed = fine and bool(mono) and rng.random() < 0.23
                face = rng.choice(mono if typed else fonts)
                if historic and rng.random() < 0.07:
                    texts = [t.replace("s", LONG_S) for t in texts]
                    face = rng.choice(historic)
                rendered = native_strips(face, size, weight, tracking, texts, caps, extra)
                for ((w, h), data, edges), text in zip(rendered, texts, strict=True):
                    a = np.frombuffer(data, np.uint8).reshape(h, w)
                    if fine:
                        pixels, centers = _fine_strip(a, edges, text, rng, typed)
                    else:
                        pixels, centers = strip_tensor(a, rng, strength, text, edges, worn=worn, scale=scale)
                    samples.append((pixels, text))
                    hints.append(centers)
        images, lengths, labels = collate_lines(samples, multiple=128)
        targets = None
        if hints:
            targets = np.full((len(samples), images.shape[-1] // 4), -100, np.int64)
            for i, (text, indices) in enumerate(zip(labels, hints, strict=True)):
                targets[i, indices] = [codec.indices[c] for c in text]
            targets = torch.from_numpy(targets)
        yield images, lengths, labels, targets


def field_fonts(corpus, fonts):
    pairs = list(zip(fonts, corpus.recipe["fonts"], strict=True))
    sans = [f for f, r in pairs if "Italic" not in r["file"] and "Serif" not in r["family"]] or fonts
    mono = [f for f, r in pairs if "Mono" in r["family"] or r["family"] == "Inconsolata"]
    return sans, mono


def _sign_strip(data, text, rng, scale):
    # Vary stroke weight, viewing distance and crop alignment.
    h, w = data.shape
    if rng.random() < 0.3:
        data = np.frombuffer(native.spread(data.tobytes(), (w, h), rng.uniform(-0.88, 0.84), 1), np.uint8).reshape(h, w)
    height = rng.randint(10, 40)
    width = max(8, 4 * len(text), round(height * w / h * rng.uniform(0.44, 1.12)))
    a = resize(data, (width, height), threads=1)
    if rng.random() < 0.78:
        a = _blur(a, rng.uniform(0.29, min(1.45, height / 8)))
    dx, dy = rng.uniform(-0.30, 0.30), rng.uniform(-0.18, 0.18)
    matrix = np.float32([[1, dx, -dx * height / 2], [dy * height / width, 1, -dy * height / 2]])
    left, right, top, bottom = (round(height * rng.uniform(-0.06, 0.2)) for _ in range(4))
    matrix[:, 2] -= matrix[:, :2] @ (left, top)
    a = warp(a, matrix, (width + left + right, height + top + bottom), threads=1)
    if rng.random() < 0.43:
        # A displaced second exposure.
        delta = rng.randint(1, max(2, round(height * 0.16)))
        axis = rng.choice((0, 1, 1))
        shifted = a.take(np.arange(a.shape[axis]) - delta, axis=axis, mode="clip")
        a = ((a.astype(np.uint16) + shifted) // 2).astype(np.uint8)
    if rng.random() < 0.55:
        noise = np.random.default_rng(rng.getrandbits(64))
        shadow = noise.integers(0, rng.randint(36, 166), size=(3, 5), dtype=np.uint8)
        a = np.minimum(a.astype(np.uint16) + resize(shadow, a.shape[::-1], threads=1), 255).astype(np.uint8)
    if rng.random() < 0.33:
        b = a.astype(np.float32)
        a = (b + (b - _blur(a, 1.3)) * rng.uniform(-0.52, 1.1)).clip(0, 255).astype(np.uint8)
    if rng.random() < 0.24:
        i = rng.randrange(a.shape[1])
        span = slice(i, i + rng.randint(1, max(2, height // 5)))
        a = a.copy()
        a[:, span] = a[:, span] // 4 + rng.randrange(184)
    if rng.random() < 0.3:
        a = np.asarray(jpeg(a, rng.randint(24, 86)))
    if rng.random() < 0.92:
        p = rng.randint(1, 8)
        k = a.size * p // 100
        values = np.partition(a.ravel(), [k, a.size - 1 - k])
        lo, hi = int(values[k]), int(values[-1 - k])
        a = ((a.astype(np.float32) - lo) * (255 / max(1, hi - lo))).clip(0, 255).astype(np.uint8)
    if top > 0 and rng.random() < 0.3:
        a = a.copy()
        a[: rng.randint(1, top)] = rng.randrange(256)
    return strip_tensor(a, rng if rng.random() < 0.36 else None, text=text, scale=scale)[0], text


def _sign_boxes(quads, columns, regions):
    # Enclose all eight corners in the sign's frame.
    pairs = np.flatnonzero(np.diff(np.maximum(columns, 0)) == 1)
    boxes = np.asarray(quads, float)
    a, b = boxes[pairs], boxes[pairs + 1]
    frame = np.stack((b.mean(1) - a.mean(1), a[:, 3] - a[:, 0] + b[:, 2] - b[:, 1]), 1)
    points = np.concatenate((a, b), 1) @ np.linalg.inv(frame)
    both = np.where([[0, 0], [1, 0], [1, 1], [0, 1]], points.max(1)[:, None], points.min(1)[:, None])
    boxes = np.concatenate((boxes, both @ frame))
    if len(regions):
        # One label per proposal.
        regions = np.asarray(regions)
        dist = np.linalg.norm(boxes[:, None] - regions, axis=3).max(2)
        i, j = dist.argmin(1), np.arange(len(boxes))
        use = (dist[j, i] < 0.46 * axes(boxes)[3]) & (dist.argmin(0)[i] == j)
        boxes[use] = regions[i[use]]
    return boxes, pairs


def _sign_crops(pages, rng, propose):
    for page in pages:
        if page.layout != "signs" or not page.lines:
            continue
        image = np.asarray(page.image)
        boxes, pairs = _sign_boxes(page.quads, [line.column for line in page.lines], propose(image))
        texts = [line.text for line in page.lines]
        texts += [texts[i] + " " + texts[i + 1] for i in pairs]
        quads, sizes, labels = [], [], []
        for text, box, u, v, w, h in zip(texts, boxes, *axes(boxes), strict=True):
            if h < 6 or not 0.72 * h < w < 32 * h:
                continue
            # A proposal can miss more ink on one end. Limit the cut on narrow letters.
            trim = min(0.13, w / (4 * h * len(text)))
            left, right = (rng.uniform(-trim, 0.22) * h / w for _ in range(2))
            # Slight tilt and vertical drift survive camera rectification.
            y = rng.uniform(-0.04, 0.13)
            a, b = rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06)
            q = box + np.outer([-left, right, right, -left], u) + np.outer([a - y, b - y, b + y, a + y], v)
            span = 40 * w / h * (1 + left + right) / (1 + 2 * y)
            quads.append(q)
            sizes.append((max(76, round(span * rng.uniform(0.95, 1.27))), 40))
            labels.append(text)
        for text, raw in zip(labels, rectified_strips(image, quads, sizes), strict=True):
            pixels = sign_ink(raw, minimum=10)
            if pixels is not None:
                yield pixels, text


def sign_batches(documents, corpus, fonts, rng, codec, steps, print_fonts, propose, *, prepare=iter, progressive=True):
    # Refresh proposals on the training thread. Workers only render from a fixed crop bank.
    pages = corpus.windows(rng, 5)
    crops = []
    stream = _word_batches(documents, fonts, rng, codec, steps, print_fonts, crops, progressive)
    for _ in range(0, steps, 48):
        crops[:] = (crops + list(_sign_crops(next(pages), rng, propose)))[-512:]
        yield from prepare(islice(stream, 48))


def _word_batches(documents, fonts, rng, codec, steps, print_fonts, crops, progressive):
    # Frozen print and receipt paths need no rehearsal batches.
    if print_fonts:
        fields = field_batches(field_fonts(documents, print_fonts), rng, steps, signs=True)
        print_stream = batches(documents, print_fonts, rng, codec, steps, stage="print_tuning")
        till = batches(documents, print_fonts, rng, codec, steps, stage="register")
    for step in range(steps):
        if print_fonts and step % 8 == 1:
            inputs, labels = next(fields)
            yield inputs, labels if inputs[2][1] else None
            continue
        if print_fonts and step % 8 == 4:
            thermal = (step // 8) % 2
            images, lengths, _, _ = next(till if thermal else print_stream)
            yield (images[:12], lengths[:12], float(thermal)), None
            continue
        scale = resolution(step, steps) if progressive else 1.0
        if step % 4 == 2 and crops:
            samples = [
                (strip_tensor(a, text=t, scale=scale, occupancy=rng.uniform(0.79, 0.93))[0], t)
                for a, t in rng.choices(crops, k=32)
            ]
        else:
            samples = []
            count = 2 if rng.random() < 0.19 else 1
            for _ in range(4):
                pairs = [sign_pair(rng, rng.randrange(2)) for _ in range(8 if count == 2 else 4)]
                texts = [" ".join(pair) for pair in pairs] if count == 2 else [t for pair in pairs for t in pair]
                size = rng.randint(18, 60)
                batch = native_strips(
                    rng.choice(fonts), size, rng.randint(240, 985), size * (0.32 * rng.random() ** 3 - 0.045), texts
                )
                samples.extend(
                    _sign_strip(np.frombuffer(raw, np.uint8).reshape(h, w), t, rng, scale)
                    for ((w, h), raw, _), t in zip(batch, texts, strict=True)
                )
        images, lengths, labels = collate_lines(samples, multiple=64)
        # Reader-only updates use the deployed camera strength and rehearse the frozen reader.
        yield (images, lengths, (0.0, 4.0 if print_fonts else 3.55, 0.0)), labels


def plates(rng, fonts, count):
    # The country band and registration seals are not part of the number.
    chars = string.ascii_uppercase + string.digits
    weight = rng.choice((400, 480, 500, 550, 600, 660, 700))
    masks = native_strips(rng.choice(fonts), 40, weight, 0, list(chars))
    glyph = {key: Image.frombytes("L", s, d) for key, (s, d, _) in zip(chars, masks, strict=True)}
    if rng.random() < 0.5:
        # Some embossing dies use the same outline for a zero and a capital O.
        glyph["O"] = glyph["0"] = glyph[rng.choice("O0")]
    for _ in range(count):
        ref = identifier(rng, "plate")
        if rng.random() < 0.32:
            i = rng.randrange(len(ref))
            ref = ref[:i] + ("O" if ref[i].isalpha() else "0") + ref[i + 1 :]
        image = Image.new("L", (216, 48), rng.randint(165, 255))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((0, 0, 215, 47), rng.randint(1, 6), outline=rng.randint(0, 115), width=rng.randint(1, 4))
        left, right = rng.randint(4, 10), rng.randint(206, 212)
        for side, chance in enumerate((0.89, 0.3)):
            if rng.random() > chance:
                continue
            width = rng.randint(13, 25)
            x = 216 - width if side else 0
            if side:
                right -= width - 3
            else:
                left += width - 3
            shade = rng.choice((rng.randint(2, 106), rng.randint(115, 223)))
            ink = 238 if shade < 115 else 22
            if rng.random() < 0.85:
                draw.rectangle((x, 1, x + width - 1, 46), shade)
            size = rng.randint(9, 18)
            for y in (4, 43 - size):
                if rng.random() < 0.78:
                    w = min(width - 2, round(size * rng.uniform(0.48, 0.98)))
                    image.paste(ink, (x + (width - w) // 2, y), glyph[rng.choice(chars)].resize((w, size)))
                else:
                    draw.ellipse((x + 3, y, x + width - 3, y + size), outline=ink, width=2)
        gaps = rng.choice(((2, 5), (2,), (3,), (2,), (2, 5), (3, 5), ()))
        extra = rng.randint(8, 21)
        pitch = (right - left - extra * len(gaps)) / len(ref)
        height = rng.randint(25, 36)
        y = (48 - height) // 2 + rng.randint(-2, 1)
        color = rng.randrange(61)
        scale = rng.uniform(0.67, 0.91)
        mark = rng.choice((0, 0, 1, 1, 2, 2, 2))
        x = left
        for i, key in enumerate(ref):
            if i in gaps:
                x1 = round(x)
                tone = rng.randint(34, 171)
                if mark == 1:
                    draw.rectangle((x1, 22, x1 + extra - 1, 25), tone)
                if mark == 2:
                    draw.ellipse((x1, 13, x1 + extra - 1, 34), tone)
                    if rng.random() < 0.55:
                        draw.rectangle((x1 + 2, 20, x1 + extra - 3, 24), 218)
                    else:
                        image.paste(221, (x1 + 2, 16), glyph[rng.choice(chars)].resize((extra - 4, 15)))
                x += extra
            g = glyph[key]
            width = max(1, round(pitch * scale * min(1.0, g.width / g.height * 1.76)))
            image.paste(color, (round(x + (pitch - width) / 2), y), g.resize((width, height)))
            x += pitch
        yield np.asarray(image), ref


def _registration(a, rng):
    # Vary the crop as well as the print. The detector never gives a perfectly
    # level and centered registration, especially on an approaching vehicle.
    h, w = a.shape
    sx = rng.uniform(0.96, 1.18)
    sy = sx * rng.uniform(0.9, 1.22)
    slope = rng.uniform(-0.12, 0.12) * rng.random()
    shear = rng.uniform(-0.34, 0.34) * rng.random()
    matrix = np.array([[sx, shear], [slope, sy]])
    center = np.array([w / 2, h / 2])
    shift = center - matrix @ center + [w * rng.uniform(-0.027, 0.027), h * rng.uniform(-0.09, 0.09)]
    a = warp(a, np.column_stack((matrix, shift)), (w, h), border=rng.randrange(150), threads=1)
    if rng.random() < 0.64:
        a = _blur(a, rng.uniform(0.24, 1.48))
    if rng.random() < 0.76:
        height = rng.randint(15, 35)
        a = resize(a, (round(height * rng.uniform(3.2, 5.1)), height), threads=1)
        if rng.random() < 0.28:
            a = np.asarray(jpeg(a, rng.randint(30, 86)))
    if rng.random() < 0.65:
        a = np.rint(a * rng.uniform(0.3, 1.2) + rng.randint(0, 85)).clip(0, 255).astype(np.uint8)
    return resize(a, (160, 32), threads=1)


def field_batches(fonts, rng, steps, *, signs=False):
    sans, mono = fonts
    mono = mono or sans
    bank = []
    kinds = ("serial", "terminal", "url", "price", "address") * 2 + ("code",) * 4 + ("body",)
    if signs:
        kinds += ("rating",) * 4

    def render(strip, text):
        size, raw, edges = strip
        a = np.frombuffer(raw, np.uint8).reshape(size[::-1])
        if rng.random() < 0.24:
            return _fine_strip(a, edges, text, rng, False)[0]
        return strip_tensor(a, text=text, scale=rng.uniform(0.97, 1.13), occupancy=rng.uniform(0.77, 0.88))[0]

    for step in range(steps):
        if step % 8 == 0:
            bank = bank[-600:] + list(plates(rng, sans, 40))
        if step % (2 if signs else 3) != 1:
            # The fixed plate width needs no per-row padding or tensor copies.
            panels, labels = zip(*rng.choices(bank, k=32), strict=True)
            a = np.stack([_registration(image, rng) for image in panels])
            lo = a.min((1, 2), keepdims=True)
            span = np.maximum(1, a.max((1, 2), keepdims=True) - lo)
            images = torch.from_numpy((a - lo) * (2 / span).astype(np.float32) - 1)
            yield (images[:, None], torch.full((32,), 40), (0.0, 0.0, 1.0)), list(labels)
            continue
        kind = rng.choice(kinds)
        mono_rate = 0.92 if kind in {"code", "terminal"} else 0.2
        samples = []
        for _ in range(4):
            texts = [
                identifier(rng, kind) if kind != "body" else _text(rng, rng.randint(4, 38), [], True) for _ in range(8)
            ]
            if signs and kind == "url" and rng.randrange(2):
                texts = [
                    "".join(rng.choices(string.ascii_lowercase, k=rng.randint(4, 12)))
                    + f"+{rng.randrange(99)}@{host}.test"
                    for host in ("sales", "team", "help", "contact", "office", "dev", "admin", "jobs")
                ]
            if signs and kind in {"price", "address", "serial"}:
                # Numeric runs and times next to letters expose 0/o and 1/l confusions.
                texts = [
                    f"{t} {rng.randrange(24):02}:{rng.randrange(60):02}" if rng.randrange(3) == 0 else t for t in texts
                ]
            if kind == "serial" and rng.random() < 0.65:
                texts = [rng.choice(("SN-", "ID/", "Ref. ", "P/N: ", "S/N: ", "LOT ", "SN: ")) + t for t in texts]
            face = rng.choice(mono if rng.random() < mono_rate else sans)
            batch = native_strips(face, rng.randint(13, 40), rng.choice((380, 400, 400, 400, 500, 630)), 0, texts)
            samples.extend((render(item, text), text) for item, text in zip(batch, texts, strict=True))
        images, lengths, labels = collate_lines(samples, multiple=64)
        yield (images, lengths, (0.0, 1.0, 0.0)), labels
