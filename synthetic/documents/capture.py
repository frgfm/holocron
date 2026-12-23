# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Apply a single acquisition transform to page pixels and all levels of supervision."""

import re
from itertools import pairwise

import holocron_print as native
import numpy as np

from synthetic.imaging import inverse, jpeg, perspective, project, rotation

CAPTURES = ("clean", "scan", "copy", "photo")
_ROLES = {"running_head": "header", "title": "title", "footer": "footer"}


def capture(image, mode, seed, *, threads=4):
    if mode not in CAPTURES:
        raise ValueError(f"unknown capture {mode}")
    if mode == "clean":
        return image, np.eye(3), {}
    rng = np.random.default_rng(seed)
    width, height = image.size
    # Spread or thin the ink before optical sampling. Blend rather than
    # completely eroding the thinnest strokes in small print.
    ink = rng.uniform(-0.24, 0.55)

    photo = mode == "photo"
    angle = rng.uniform(-3.5, 3.5) if photo else rng.uniform(-1.7, 1.7)
    scale = rng.uniform(0.66, 1.03) if mode == "copy" else rng.uniform(0.78, 1.16)
    size = round(width * scale), round(height * scale)
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    # Inscribe the rotated sheet and all four perturbed corners in the frame.
    dest = project(src, rotation(image.size, angle))
    if photo:
        dest += rng.uniform(-0.043, 0.043, (4, 2)) * [width, height]
    dest -= dest.mean(0)
    dest *= np.min((np.asarray(size) * 0.49) / np.abs(dest).max(0))
    dest += np.asarray(size) / 2
    matrix = perspective(src, dest)
    paper = int(rng.integers(108, 210)) if photo else 255
    altered = native.spread(image.tobytes(), image.size, ink, threads)
    warped = native.warp(altered, image.size, size, inverse(matrix).ravel().tolist(), paper, True, threads)
    blur = rng.uniform(0.25, 0.85) if mode == "copy" else rng.uniform(0.12, 0.62)
    pixels = native.blur(warped, size, blur, 2, threads)
    del altered, warped
    if mode == "copy":
        threshold = rng.uniform(136, 194)
        # A hard cutoff would erase thin dashes. Mix in the binarized image.
        gray = np.arange(256, dtype=np.float32)
        lut = np.rint(0.65 * gray + 0.35 * 255 * (gray > threshold)).astype(np.uint8)
        pixels = native.blur(pixels.translate(lut.tobytes()), size, 0.45, 1, threads)
    # Illumination includes slow paper gradients and a broad shadow near an edge.
    light = rng.uniform(0.76, 1, (3, 3)).astype(np.float32)
    if photo:
        light[:, rng.choice([0, 2])] *= rng.uniform(0.43, 0.75)
    contrast = rng.uniform(0.6, 0.98)
    noise = rng.uniform(1, 7)
    # Keep the seeded random stream in row order with bounded scratch space.
    shaded = np.empty(size[::-1], np.uint8)
    field = light.ravel().tolist()
    for y in range(0, size[1], 128):
        tile = shaded[y : y + 128].ravel()
        grain = rng.standard_normal(tile.size, dtype=np.float32)
        start = y * size[0]
        block = native.shade(pixels[start : start + tile.size], size, field, (contrast, noise), grain.tobytes(), y)
        tile[:] = np.frombuffer(block, np.uint8)
    quality = int(rng.integers(42, 94))
    result = jpeg(shaded, quality)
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
    return project(np.asarray(quads, np.float64), matrix)


def annotations(plan, positions, matrix, detail):
    if detail not in {"line", "word", "character"}:
        raise ValueError("choose line, word or character detail")
    source = np.asarray([quad for quad, _ in positions])
    quads = _project(matrix, source)
    boxes = np.concatenate((source.min(1), source.max(1)), axis=1)
    bounds = np.concatenate((quads.min(1), quads.max(1)), axis=1)
    cells = [_corners(slot.cell_box) for slot in plan.slots if slot.cell_box is not None]
    cell_quads = iter(_project(matrix, cells)) if cells else iter(())
    lines = []
    for index, (slot, (_, stops)) in enumerate(zip(plan.slots, positions, strict=True)):
        kind = slot.kind
        role = "cell" if slot.row >= 0 else _ROLES.get(kind, "body")
        face = slot.face
        line = {
            "text": slot.text,
            "bbox": bounds[index].tolist(),
            "quad": quads[index].tolist(),
            "role": role,
            "kind": kind,
            "block": slot.block,
            "order": index,
            "font": face.record.family,
            "font_file": face.record.path.name,
            "size": face.size,
            "weight": face.weight,
            "tracking": face.tracking,
            "source_box": boxes[index].tolist(),
        }
        if slot.angle or slot.mirrored:
            line.update(angle=slot.angle, mirrored=slot.mirrored, source_quad=source[index].tolist())
        if slot.region is not None:
            line["region"] = slot.region
        if slot.cell_box is not None:
            line.update(
                row=slot.row,
                column=slot.column,
                colspan=slot.colspan,
                cell_quad=next(cell_quads).tolist(),
            )
        elif slot.column >= 0:
            line["column"] = slot.column
        if detail != "line":
            a, b, c, d = source[index]
            top = a + stops[:, None] * (b - a)
            bottom = d + stops[:, None] * (c - d)
            spans = [m.span() for m in re.finditer(r"\S+", slot.text)]
            words = _project(matrix, [[top[i], top[j], bottom[j], bottom[i]] for i, j in spans])
            line["words"] = [
                {"text": slot.text[a:b], "start": a, "end": b, "quad": q.tolist()}
                for (a, b), q in zip(spans, words, strict=True)
            ]
            if detail == "character":
                # Code point i owns the strip between edges i and i+1. Store the
                # shared edges once, including spaces, rather than duplicate quads.
                if any(a >= b for a, b in pairwise(stops)):
                    raise ValueError("nonpositive character advance")
                edges = np.stack([top, bottom], axis=1)
                line["char_edges"] = _project(matrix, edges).tolist()
        lines.append(line)
    return lines
