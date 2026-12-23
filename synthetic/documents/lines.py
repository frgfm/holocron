# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Stream variable-width printed lines and synthetic page crops for the compact reader."""

import hashlib
import string
from collections import defaultdict
from contextlib import suppress

import holocron_print as native
import numpy as np
import torch

from references.recognition.data import collate_lines, required_frames
from references.recognition.documents import DOCUMENT_ALPHABET
from references.recognition.runtime import fit, ink, rectified_strip
from synthetic.imaging import jpeg, resize

from .layout import _amount, _paragraph
from .raster import native_strips
from .receipts import receipt_text, register_field, thermal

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


def strip_tensor(a, rng=None, strength=1.0, text="", edges=None, *, worn=False):
    """Fit the ink in 32 rows. Only training has labels and advance boundaries.

    Returns:
        image with white padding and optional character centers in CTC frames
    """
    scale, occupancy, shift, slope, margin = 1.0, 0.86, 0.0, 0.0, 4
    if rng:
        scale, occupancy = rng.uniform(0.82, 1.15), rng.uniform(0.69, 0.93)
        shift, margin = rng.uniform(-1.6, 1.6), rng.randint(2, 8)
        if worn and rng.random() < 0.2:
            scale, occupancy = rng.uniform(0.58, 1.15), rng.uniform(0.48, 0.79)
        if rng.random() < 0.5:
            tilt = min(10, (1 - occupancy) * 32) if worn else 4
            slope = rng.uniform(-1, 1) * tilt * strength
        if rng.random() < 0.38 * strength:
            data = native.blur(a.tobytes(), a.shape[::-1], rng.uniform(0.35, 1.02), 2, 1)
            a = np.frombuffer(data, np.uint8).reshape(a.shape)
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
    return torch.from_numpy(a.astype(np.float32)).unsqueeze(0).mul_(-1 / 127.5).add_(1), centers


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


def _crops(pages):
    groups = defaultdict(list)
    prose = []
    alphabet, printable = set(ALPHABET), set(PRINT)
    for page in pages:
        gray = np.asarray(page.image if page.image.mode == "L" else page.image.convert("L"))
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
            a = ink(rectified_strip(gray, quad))
            h, w = a.shape
            if h and 2 <= w < 82 * h:
                groups[round(w / h / 7)].append((a, text))
    return list(groups.values()), prose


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


def batches(corpus, fonts, rng, codec, steps, *, stage="reader"):
    """Mix realigned page crops with live, width-bucketed Rust renders.

    Yields:
        images, frame lengths, labels and optional frame targets
    """
    worn, receipts, fine = stage != "reader", stage in {"receipts", "register"}, stage == "print_tuning"
    historic = []
    for face in fonts if worn else ():
        # Only some fonts can render a long s.
        with suppress(ValueError):
            native_strips(face, 20, 400, 0, [LONG_S])
            historic.append(face)
    windows = corpus.windows(rng)
    if receipts or fine:
        mono = [
            f
            for f, r in zip(fonts, corpus.recipe["fonts"], strict=True)
            if "Mono" in r["family"] or r["family"] == "Inconsolata"
        ]
    for step in range(steps):
        if step % 128 == 0:
            groups, prose = _crops(next(windows))
        # Bound the introductory curriculum even when scaling to millions of lines.
        fraction = 1.0 if worn else min(1.0, step / min(steps, 10000))
        strength = min(1.0, 0.12 + fraction * 5)
        samples = []
        hints = []
        # Mix live fields with crops that have already passed through a camera simulation.
        crop_rate = 0.78 if receipts else 0.2 if fraction < 0.45 else 0.36
        if receipts and step % 5:
            samples, hints = zip(*_till(fonts, mono, rng, register=stage == "register"), strict=True)
        elif groups and fraction > 0.12 and rng.random() < crop_rate:
            group = rng.choices(groups, weights=list(map(len, groups)))[0]
            for a, text in rng.choices(group, k=32):
                augment = rng if not (fine or receipts) or rng.random() < (0.45 if receipts else 0.72) else None
                weathered = rng.random() < 0.30 if fine else worn
                samples.append((strip_tensor(a, augment, strength, text, worn=weathered)[0], text))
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
                        pixels, centers = strip_tensor(a, rng, strength, text, edges, worn=worn)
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
