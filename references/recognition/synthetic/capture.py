# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Apply a single acquisition transform to page pixels and all levels of supervision."""

import re
from itertools import pairwise

import cv2
import numpy as np
from PIL import Image

CAPTURES = ("clean", "scan", "copy", "photo")


class CaptureBuffers:
    """Scratch planes owned by one iterator, never returned as page pixels."""

    def __init__(self):
        self.light = np.empty(0, np.float32)
        self.gray = np.empty(0, np.uint8)

    def planes(self, source, size):
        count = size[0] * size[1]
        if self.light.size < count:
            self.light = np.empty(1 << (count - 1).bit_length(), np.float32)
        if self.gray.size < max(count, source.size):
            self.gray = np.empty(1 << (max(count, source.size) - 1).bit_length(), np.uint8)
        return (
            self.gray[: source.size].reshape(source.shape),
            self.gray[:count].reshape(size[::-1]),
            self.light[:count].reshape(size[::-1]),
        )


def capture(image, mode, seed, *, workspace=None):
    if mode not in CAPTURES:
        raise ValueError(f"unknown capture {mode}")
    if mode == "clean":
        return image, np.eye(3), {}
    rng = np.random.default_rng(seed)
    width, height = image.size
    source = np.asarray(image)
    # Spread or thin the ink before optical sampling. Blend rather than
    # completely eroding the thinnest strokes in small print.
    ink = rng.uniform(-0.24, 0.55)

    photo = mode == "photo"
    angle = rng.uniform(-3.5, 3.5) if photo else rng.uniform(-1.7, 1.7)
    scale = rng.uniform(0.66, 1.03) if mode == "copy" else rng.uniform(0.78, 1.16)
    size = round(width * scale), round(height * scale)
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    # Inscribe the rotated sheet and all four perturbed corners in the frame.
    dest = cv2.transform(src[None, :, :], cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1))[0]
    if photo:
        dest += rng.uniform(-0.043, 0.043, (4, 2)) * [width, height]
    dest -= dest.mean(0)
    dest *= np.min((np.asarray(size) * 0.49) / np.abs(dest).max(0))
    dest += np.asarray(size) / 2
    matrix = cv2.getPerspectiveTransform(src, dest)
    paper = int(rng.integers(108, 210)) if photo else 255
    # After the warp, reuse the source plane for the blurred output. Until
    # illumination is computed, its space also serves as a temporary mask.
    altered, pixels, field = (workspace or CaptureBuffers()).planes(source, size)
    temp = field.view(np.uint8).reshape(-1)[: field.size].reshape(field.shape)
    morph = cv2.erode if ink > 0 else cv2.dilate
    morph(source, np.ones((2, 2), np.uint8), dst=altered)
    cv2.addWeighted(source, 1 - abs(ink), altered, abs(ink), 0, dst=altered)
    cv2.warpPerspective(altered, matrix, size, dst=temp, flags=cv2.INTER_CUBIC, borderValue=paper)
    blur = rng.uniform(0.25, 0.85) if mode == "copy" else rng.uniform(0.12, 0.62)
    cv2.GaussianBlur(temp, (5, 5), blur, dst=pixels)
    if mode == "copy":
        threshold = rng.uniform(136, 194)
        # A hard cutoff can erase a thin dash or punctuation entirely.
        # Retain grayscale strokes even when no pixel crosses the threshold.
        cv2.threshold(pixels, threshold, 255, cv2.THRESH_BINARY, dst=temp)
        cv2.addWeighted(pixels, 0.65, temp, 0.35, 0, dst=temp)
        cv2.GaussianBlur(temp, (3, 3), 0.45, dst=pixels)
    # Illumination includes slow paper gradients and a broad shadow near an edge.
    light = rng.uniform(0.76, 1, (3, 3)).astype(np.float32)
    if photo:
        light[:, rng.choice([0, 2])] *= rng.uniform(0.43, 0.75)
    cv2.resize(light, size, dst=field, interpolation=cv2.INTER_CUBIC)
    contrast = rng.uniform(0.6, 0.98)
    noise = rng.uniform(1, 7)
    # Preserve the row-major random stream without full-page float temporaries.
    for y in range(0, size[1], 64):
        tile = pixels[y : y + 64]
        signal = (255 - (255 - tile.astype(np.float32)) * contrast) * field[y : y + 64]
        signal += rng.standard_normal(tile.shape, dtype=np.float32) * noise
        tile[:] = np.clip(signal, 0, 255, out=signal)
    quality = int(rng.integers(42, 94))
    ok, encoded = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode synthetic capture")
    result = Image.fromarray(cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE))
    settings = {
        "angle": angle,
        "scale": scale,
        "ink": ink,
        "blur": blur,
        "contrast": contrast,
        "light": light.tolist(),
        "noise": noise,
        "jpeg_quality": quality,
        "border": paper,
    }
    if mode == "copy":
        settings["threshold"] = threshold
    return result, matrix, settings


def _corners(box):
    left, top, right, bottom = box
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def _project(matrix, quads):
    return cv2.perspectiveTransform(np.asarray(quads, np.float64), matrix)


def annotations(plan, positions, matrix, detail):
    if detail not in {"line", "word", "character"}:
        raise ValueError("choose line, word or character detail")
    lines = []
    for index, (slot, (box, stops)) in enumerate(zip(plan.slots, positions, strict=True)):
        quad = _project(matrix, [_corners(box)])[0]
        bounds = np.concatenate((quad.min(0), quad.max(0)))
        kind = slot.kind
        role = "cell" if slot.row >= 0 else kind if kind in {"title", "footer"} else "body"
        face = slot.face
        line = {
            "text": slot.text,
            "bbox": bounds.tolist(),
            "quad": quad.tolist(),
            "role": role,
            "kind": kind,
            "block": slot.block,
            "order": index,
            "font": face.record.family,
            "font_file": face.record.path.name,
            "size": face.size,
            "weight": face.weight,
            "tracking": face.tracking,
            "source_box": list(box),
        }
        if slot.cell_box is not None:
            line.update(
                row=slot.row,
                column=slot.column,
                colspan=slot.colspan,
                cell_quad=_project(matrix, [_corners(slot.cell_box)])[0].tolist(),
            )
        if detail != "line":
            left, top, right, bottom = box
            xs = left + stops * (right - left)
            spans = [m.span() for m in re.finditer(r"\S+", slot.text)]
            words = _project(matrix, [_corners((xs[a], top, xs[b], bottom)) for a, b in spans])
            line["words"] = [
                {"text": slot.text[a:b], "start": a, "end": b, "quad": q.tolist()}
                for (a, b), q in zip(spans, words, strict=True)
            ]
            if detail == "character":
                # Code point i owns the strip between edges i and i+1. Store the
                # shared edges once, including spaces, rather than duplicate quads.
                if any(a >= b for a, b in pairwise(stops)):
                    raise ValueError("nonpositive character advance")
                edges = np.stack([np.column_stack([xs, np.full_like(xs, y)]) for y in (top, bottom)], axis=1)
                line["char_edges"] = _project(matrix, edges).tolist()
        lines.append(line)
    return lines
