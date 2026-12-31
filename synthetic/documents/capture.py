# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Apply a single acquisition transform to page pixels and all levels of supervision."""

import re
from statistics import NormalDist

import holocron_print as native
import numpy as np
from PIL import Image, ImageOps

from synthetic.imaging import inverse, jpeg, perspective, project, resize, rotation

CAPTURES = ("clean", "scan", "copy", "photo")
MODES = (*CAPTURES, "camera", "fax", "thermal")
_GRAIN = np.asarray(NormalDist().quantiles(512)[::2], np.float32)
_ROLES = {"running_head": "header", "title": "title", "footer": "footer"}


def capture(image, mode, seed, *, threads=4, layout="", extend=False, framing=()):
    if mode not in MODES:
        raise ValueError(f"unknown capture {mode}")
    if mode == "clean":
        return image, np.eye(3), {}
    rng = np.random.default_rng(seed)
    width, height = image.size
    if mode == "fax":
        # A fax samples a binary print grid before the page is reduced to screen size.
        if layout == "register":
            # Faded ink and paper can both fall on the same side of the threshold.
            image = ImageOps.autocontrast(image)
        threshold = int(rng.integers(152 if layout == "register" else 112, 193))
        blur = rng.uniform(0.35, 0.9)
        gray = native.blur(image.tobytes(), image.size, blur, 2, threads)
        levels = np.frombuffer(gray, np.uint8).reshape(height, width)
        cutoff = rng.integers(threshold - 38, threshold + 39, levels.shape, dtype=np.uint8)
        binary = Image.fromarray((levels >= cutoff).astype(np.uint8) * 255)
        scale = rng.uniform(0.37, 0.65)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        result = binary.resize((w, h), Image.Resampling.BICUBIC)
        return result, np.diag((w / width, h / height, 1)), {"threshold": threshold, "blur": blur}
    if mode == "thermal":
        # A dense scanner resolves gaps between heater dots and uneven paper feed.
        pitch = rng.uniform(1.05, 2.45)
        w, h = round(width * pitch), round(height * pitch)
        dots = image.resize((w, h), Image.Resampling.NEAREST)
        y = np.arange(h) / pitch
        x = np.arange(w) / pitch
        rows = (1 - rng.uniform(0, 0.6) * (y % 1 < 0.28)) * rng.uniform(0.7, 1, h)
        cols = 1 - rng.uniform(0, 0.6) * (x % 1 < 0.25)
        mask = 255 - np.asarray(dots)
        for i in range(0, h, 128):
            tile = mask[i : i + 128]
            tile[:] = 255 - tile * rows[i : i + 128, None] * cols
        blur = rng.uniform(0.3, 0.68) * pitch
        pixels = native.blur(mask.tobytes(), (w, h), blur, 2, threads)
        return Image.frombytes("L", (w, h), pixels), np.diag((w / width, h / height, 1)), {"pitch": pitch, "blur": blur}
    # Spread or thin the ink before optical sampling. Blend rather than
    # completely eroding the thinnest strokes in small print.
    ink = rng.uniform(-0.24, 0.55)

    camera = mode == "camera"
    photo = mode == "photo" or camera
    strength = rng.uniform(0.18, 1) if camera else 0
    signs = photo and layout == "signs"
    keys = camera and layout in {"keyboard", "controls"}
    angle = rng.uniform(-3.5, 3.5) * (1 + strength) if photo else rng.uniform(-1.7, 1.7)
    if keys:
        angle *= rng.choice((1, 1, 2, 4, 6))
    scale = rng.uniform(0.66, 1.03) if mode == "copy" else rng.uniform(0.78, 1.16)
    if signs:
        scale = min(1, scale) * 4 / 3
    size = round(width * scale), round(height * scale)
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    # Inscribe the rotated sheet and all four perturbed corners in the frame.
    dest = project(src, rotation(image.size, angle))
    if photo:
        dest += rng.uniform(-0.043, 0.043, (4, 2)) * [width, height] * (1 + 1.7 * strength)
        if keys:
            dest[:, 1] *= rng.uniform(0.54, 1.0)
            dest[:, 0] += dest[:, 1] * rng.uniform(-0.27, 0.27)
        if signs:
            # Foreshortening and converging baselines on a shop front.
            dest[:, 0] += (src[:, 1] - height / 2) * rng.uniform(-0.12, 0.12)
            dest[[0, 3] if rng.random() < 0.5 else [1, 2], 1] += rng.uniform(0, 0.28) * np.array([height, -height])
            # Seen from below, storefronts have steep baselines but nearly vertical sides.
            if rng.random() < 0.40:
                dest[:, 0] *= rng.uniform(0.46, 1.15)
                dest[:, 1] += (dest[:, 0] - dest[:, 0].mean()) * rng.uniform(-0.64, 0.64)
    dest -= dest.mean(0)
    dest *= np.min((np.asarray(size) * 0.49) / np.abs(dest).max(0))
    dest += np.asarray(size) / 2
    if signs and len(framing):
        # Crop the storefront, keeping every labelled corner in the camera frame.
        points = _project(perspective(src, dest), framing).reshape(-1, 2)
        room = np.asarray(size) - 4
        span = np.ptp(points, axis=0)
        zoom = min(rng.uniform(1.05, 2.4), np.min(room / np.maximum(span, 1)))
        dest = (dest - points.min(0)) * zoom + 2 + rng.random(2) * (room - zoom * span)
    matrix = perspective(src, dest)
    paper = int(rng.integers(108, 210)) if photo else 255
    if extend:
        paper = None  # Continue the background beyond the projected image.
    altered = native.spread(image.tobytes(), image.size, ink, threads)
    sensor = None
    if camera:
        # Source coordinates in the sampler have five fractional bits.
        pitch = rng.uniform(0.39, 1.6) / 32 if layout in {"monitor", "screen", "panel"} else 0
        sensor = (pitch, strength, rng.uniform(-0.1, 1.1), rng.uniform(-0.65, 0.65))
    warped = native.warp(altered, image.size, size, inverse(matrix).ravel().tolist(), paper, True, threads, sensor)
    blur = rng.uniform(0.25, 0.85) if mode == "copy" else rng.uniform(0.12, 0.62)
    if signs:
        blur = rng.uniform(0.10, 0.62)
    blur += (0.26 if signs else 0.6) * strength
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
    if signs or camera:
        # Light spills beyond backlit letters. Moving reflections can also
        # cross a sign without sharing its perspective or illumination.
        contrast = rng.uniform(0.78, 1.61) if signs else rng.uniform(0.72, 1.09)
        light *= rng.uniform(1, 1.35)
        noise = rng.uniform(0.8, 6)
        radius = rng.uniform(2, 6)
        a = np.frombuffer(pixels, np.uint8)
        if rng.random() < 0.55:
            # Double edges from raised letters or a short camera movement.
            axis = int(rng.integers(2))
            indices = np.arange(size[1 - axis]) - rng.integers(1, 4)
            b = a.reshape(size[::-1]).take(indices, axis=axis, mode="clip").ravel()
        else:
            b = np.frombuffer(native.blur(pixels, size, radius, 2, threads), np.uint8)
        exposed = np.subtract(a, b, dtype=np.float32)
        exposed *= rng.uniform(-0.46, 0.62)
        exposed += a
        if rng.random() < 0.4:
            # Flares and shadows on glass signs need smooth transitions.
            grid = rng.integers(256, size=(rng.integers(2, 14), rng.integers(3, 25)), dtype=np.uint8)
            response = ((np.arange(256, dtype=np.float32) - 128) * rng.uniform(0.1, 2.1)).clip(-70, 75)
            if camera:
                response *= 0.4 * strength
            exposed += response[resize(grid, size, area=False, threads=threads).ravel()]
        pixels = exposed.clip(0, 255, out=exposed).astype(np.uint8).tobytes()
        del a, b, exposed
    # Keep the seeded random stream in row order with bounded scratch space.
    shaded = np.empty(size[::-1], np.uint8)
    field = light.ravel().tolist()
    for y in range(0, size[1], 128):
        tile = shaded[y : y + 128].ravel()
        grain = (
            _GRAIN[rng.integers(256, size=tile.size, dtype=np.uint8)]
            if signs
            else rng.standard_normal(tile.size, dtype=np.float32)
        )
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
    if camera:
        settings["sensor"] = sensor
        if rng.random() < 0.42:
            colors = rng.choice([("black", "skyblue"), ("navy", "wheat"), ("steelblue", "white"), ("indigo", "gold")])
            # Keep one byte per pixel even on tinted displays.
            ramp = Image.frombytes("L", (256, 1), bytes(range(256)))
            result.putpalette(ImageOps.colorize(ramp, *colors).tobytes())
            settings["colors"] = colors.tolist()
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
    if not plan.slots:
        return []
    source = np.asarray([quad for quad, _ in positions])
    quads = _project(matrix, source)
    boxes = np.concatenate((source.min(1), source.max(1)), axis=1)
    bounds = np.concatenate((quads.min(1), quads.max(1)), axis=1)
    cells = [_corners(slot.cell_box) for slot in plan.slots if slot.cell_box is not None]
    cell_quads = iter(_project(matrix, cells)) if cells else iter(())
    if detail != "line":
        # Project shared character boundaries once per page, including spaces.
        lengths = [len(s) for _, s in positions]
        starts = np.cumsum([0, *lengths])
        stops = np.concatenate([s for _, s in positions])[:, None]
        a, b, c, d = np.repeat(source, lengths, axis=0).transpose(1, 0, 2)
        edges = _project(matrix, np.stack((a + stops * (b - a), d + stops * (c - d)), axis=1))
        del a, b, c, d, stops

    def annotation(index, slot, advances):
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
            points = edges[starts[index] : starts[index + 1]]

            def word(i, j):
                a, d = points[i].tolist()
                b, c = points[j].tolist()
                return {"text": slot.text[i:j], "start": i, "end": j, "quad": [a, b, c, d]}

            line["words"] = [word(*m.span()) for m in re.finditer(r"\S+", slot.text)]
            if detail == "character":
                if np.any(advances[1:] <= advances[:-1]):
                    raise ValueError("nonpositive character advance")
                line["char_edges"] = points.tolist()
        return line

    return [annotation(i, slot, stops) for i, (slot, (_, stops)) in enumerate(zip(plan.slots, positions, strict=True))]
