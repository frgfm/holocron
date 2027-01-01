# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Apply a single acquisition transform to page pixels and all levels of supervision."""

import re

import holocron_print as native
import numpy as np
from PIL import Image, ImageOps

from synthetic.imaging import inverse, jpeg, perspective, project, rotation

CAPTURES = ("clean", "scan", "copy", "photo")
MODES = (*CAPTURES, "camera", "fax", "thermal", "archive")
_ROLES = {"running_head": "header", "title": "title", "footer": "footer"}


def _table(rng):
    # Laminate, stone or grain along the long axis of a wooden counter.
    wood = rng.random() < 0.6
    base = rng.choice([(122, 70, 39), (73, 42, 30), (185, 143, 98)] if wood else [(178, 170, 157), (51, 53, 56)])
    texture = rng.normal(0, 4 if wood else 17, (384, 384)).astype(np.float32)
    for n in (8, 52, 194):
        noise = Image.fromarray(rng.normal(0, 8, (n, 4 if wood else n)).astype(np.float32))
        texture += np.asarray(noise.resize((384, 384)))
    if wood:
        y, x = np.mgrid[:384, :384].astype(np.float32)
        vein = x + rng.uniform(-0.4, 0.4) * y + 6 * np.sin(x * 0.04 + y * 0.013)
        grain = np.sin(vein * 0.71 + 0.09 * texture)
        texture = texture[np.arange(384)[:, None], np.int32(vein) % 384] + 7 * grain - 19 * (grain > 0.94)
    a = (texture[..., None] + np.asarray(base, np.float32)).clip(0, 255)
    return Image.fromarray(a.astype(np.uint8))


def _frame(src, size, plane, framing, rng):
    # Find the least zoom that fills the frame and the most that keeps every label.
    center = size / 2
    for _ in range(12):
        delta = np.roll(plane, -1, axis=0) - plane
        normal = np.column_stack((delta[:, 1], -delta[:, 0]))
        near = max((np.abs(normal) @ center) / (normal * plane).sum(1))
        points = project_capture(perspective(src, plane), framing).reshape(-1, 2)
        far = min((center - np.minimum(center * 0.045, 16)) / np.maximum(np.abs(points).max(0), 1))
        if far > near:
            return plane * rng.uniform(near, min(far, 1.65 * near)) + center
        plane = (plane + src - src.mean(0)) / 2
    return src * size / src[2]


def _pose(src, size, strength, layout, framing, rng):
    keys = layout in {"keyboard", "controls"}
    angle = rng.uniform(-1, 1) * (4 + strength * (22 if keys and not len(framing) else 9))
    # Tilt the object plane around its center. Near edges enlarge together.
    tilt = rng.uniform(-0.2, 0.2, 2) * strength
    plane = src - src.mean(0)
    if keys and not len(framing):
        tilt[1] = -rng.uniform(0.03, 0.23)
        plane[:, 1] *= rng.uniform(0.62, 0.95)
        plane[:, 0] += plane[:, 1] * rng.uniform(-0.25, 0.25)
    if layout == "signs":
        plane[:, 1] += plane[:, 0] * rng.uniform(-0.36, 0.36)
    plane @= rotation((0, 0), angle)[:, :2].T
    plane /= (1 + (src / src[2] * 2 - 1) @ tilt)[:, None]
    plane -= (plane.max(0) + plane.min(0)) / 2
    if len(framing):
        return _frame(src, size, plane, framing, rng)
    fill = rng.uniform(0.76, 0.94) if layout in {"receipt", "register"} else rng.uniform(0.87, 0.98)
    plane *= min(size / np.ptp(plane, axis=0)) * fill
    return plane + size / 2 + rng.uniform(-0.28, 0.28, 2) * (size - np.ptp(plane, axis=0))


def _photo(image, layout, mode, rng, framing, desk, display, threads):
    w, h = image.size
    receipt = layout in {"receipt", "register"}
    screen = layout in {"screen", "monitor", "panel"}
    strength = rng.uniform(0.35, 1) if mode == "camera" else rng.uniform(0.12, 0.54)
    scale = rng.triangular(768, 1140, 1540) / w if layout == "signs" else rng.uniform(0.84, 1.22)
    thermal = mode == "thermal"
    if thermal:
        scale = rng.uniform(1.12, 2.1)
    if (thermal or receipt) and image.mode != "L":
        image = image.convert("L")
    scale = min(scale, 2560 / max(w, h))
    size = np.maximum(1, np.rint(np.array([w, h]) * scale)).astype(int)
    if mode == "camera" and (receipt or layout == "form") and rng.random() < 0.65:
        # A phone keeps the same frame around a short ticket and a long roll.
        height = rng.choice([960, 1280, 1536, 1920, 2048, 2560])
        size = np.array([round(height * rng.choice([0.75, 0.75, 2 / 3, 9 / 16])), height])
        scale = float(height / h)
    src = np.array(_corners((0, 0, w, h)), float)
    glass = None
    if display is not None:
        if desk is None:
            raise ValueError("a display needs a backdrop")
        # Move the screen contents and reflections through the same change of viewpoint.
        frame = np.array(_corners((0, 0, *desk.size)), float)
        size = np.rint(np.array(desk.size) * min(scale * w / desk.width, 2560 / max(desk.size))).astype(int)
        view = perspective(frame, _pose(frame, size, strength, layout, [display], rng))
        dest = project(display, view)
        glass = inverse(view).ravel().tolist()
    else:
        dest = _pose(src, size, strength, layout, framing, rng)
    matrix = perspective(src, dest)
    curl = np.zeros(4)
    age = 0.0
    if receipt:
        # Already faded print has less headroom for aging, shadow and defocus.
        lo, hi = image.getextrema()
        reserve = min(1.0, (hi - lo) / 140)
        strength *= reserve
        age = rng.uniform(0.05, 0.95) * reserve
        curl = rng.uniform(-1, 1, 4) * [0.023 * w, 0.012 * w, 0.005 * w, 0] * age
        curl[3] = rng.uniform(0.2, 0.8)
    if len(framing):
        surface = b"", (0, 0)
    else:
        table = _table(rng) if desk is None else desk
        if display is None and rng.random() < 0.5:
            table = table.transpose(Image.Transpose.ROTATE_90)
        surface = table.tobytes(), table.size
    exposure = rng.uniform(0.89, 1.06)
    light = [
        exposure,
        rng.uniform(-0.22, 0.95),
        rng.uniform(-0.74, 0.74),
        strength * rng.uniform(0.14, 0.52),
        rng.uniform(0.9, 3.9),
        age,
    ]
    warmth = rng.uniform(-0.06, 0.09)
    balance = [1 + warmth, 1, 1 - warmth]
    pitch = rng.uniform(0.4, 1.5) if screen and not thermal else 0
    state = int(rng.integers(1, 2**32))
    motion = 0
    if layout == "signs":
        # Match lens softness to the sensor resolution and protect distant lettering.
        limit = 3.0
        if len(framing):
            projected = project_capture(matrix, framing)
            heights = np.linalg.norm(projected[:, 3] - projected[:, 0], axis=1)
            limit = np.clip(np.percentile(heights, 10) * 0.115, 0.7, 3)
        blur = min(limit, rng.triangular(0.35, 1.86, 2.96) * size[0] / 1280)
        if rng.random() < 0.54:
            motion = rng.choice([-1, 1, 1]) * max(1, round(min(limit, blur * 1.7)))
        light[4] *= rng.uniform(1, 3.2)
    else:
        radius = strength * rng.uniform(0.08, 0.65)
        blur = (2 * radius / (1 + 2 * radius)) ** 0.5 if radius > 0.12 else 0
    device = not len(framing) and display is None and (screen or layout in {"keyboard", "controls"})
    pixels = native.photograph(
        image.tobytes(),
        image.size,
        tuple(size),
        inverse(matrix).ravel().tolist(),
        surface,
        curl.tolist(),
        light,
        balance,
        (pitch, blur, glass, device, image.getextrema()[1] if thermal else 0),
        state,
        threads,
        int(motion),
    )
    photo = Image.frombuffer("RGBX", tuple(size.tolist()), pixels, "raw", "RGBX", 0, 1)
    quality = int(rng.integers(44, 95) if layout == "signs" else rng.integers(66, 96))
    settings = {
        "scale": scale,
        "blur": blur,
        "light": light,
        "balance": balance,
        "pitch": pitch,
        "jpeg_quality": quality,
    }
    if receipt:
        settings["curl"] = curl.tolist()
    if motion:
        settings["motion"] = int(motion)
    return jpeg(photo, quality), matrix, settings


def pin_grid(image, size, pitch, rng):
    # Sample the head's dot spacing before optical blur.
    dots = np.array(image.resize(size, Image.Resampling.NEAREST))
    for axis in (dots, dots.T):
        gap = (np.arange(len(axis)) + rng.random()) % pitch < rng.uniform(0.09, 0.27) * pitch
        axis[gap] = 170 + axis[gap] // 3
    return Image.fromarray(dots)


def _archive(image, rng, till, threads):
    # Damage happens on the print grid. Only then does the scanner sample the page.
    w, h = image.size
    scale = min(2560 / max(w, h), rng.uniform(0.84, 2.12)) if till else min(1152 / w, rng.uniform(944, 1088) / h)
    target = max(1, round(w * scale)), max(1, round(h * scale))
    angle = rng.uniform(-1.1, 1.1)
    src = np.array(_corners((0, 0, w, h)), float)
    dest = project(src, rotation(image.size, angle))
    dest -= dest.mean(0)
    dest *= np.min(np.array([w, h]) / np.ptp(dest, axis=0))
    dest += (w / 2, h / 2)
    matrix = perspective(src, dest)
    pixels = native.warp(
        ImageOps.autocontrast(image).tobytes(),
        image.size,
        image.size,
        inverse(matrix).ravel().tolist(),
        255,
        False,
        threads,
    )
    # Local pressure changes together over several words in a worn photocopy.
    if not till and rng.random() < 0.48:
        field = rng.integers(0, 115, (int(rng.integers(10, 50)), 7), dtype=np.uint8)
        shade = np.asarray(Image.fromarray(field).resize((w, h)))
        paper = np.frombuffer(pixels, np.uint8).reshape(h, w)
        pixels = np.maximum(shade, paper).tobytes()
    pressure = rng.uniform(-0.22, 0.13) if till else rng.uniform(0.10, 0.68)
    pixels = native.spread(pixels, image.size, pressure, threads)
    gray = np.frombuffer(pixels, np.uint8).reshape(h, w)
    threshold = int(rng.integers(118, 190))
    fired = (gray >= rng.integers(threshold - 41, threshold + 42, gray.shape, dtype=np.uint8)).astype(np.uint8) * 255
    # Retain thin punctuation when a faint strike misses the threshold.
    blend = 3 if till else 5
    fired -= fired // blend
    fired += gray // blend
    if till:
        # Worn ribbon, blocked pins and a weak feed line.
        defect = rng.random(w) < rng.uniform(0, 0.022)
        fired[:, defect] = 170 + fired[:, defect] // 3
        weak = rng.random(h) < rng.uniform(0, 0.026)
        fired[weak] = 128 + fired[weak] // 2
    else:
        # A photocopier can expose the edge of the platen and pick up grit.
        edge = int(rng.integers(1, max(2, w // 85)))
        if rng.random() < 0.54:
            fired[:, :edge] = rng.integers(0, 60)
            if rng.random() < 0.4:
                fired[-edge:] = fired[:, -edge:] = 0
        y, x = rng.integers((h, w), size=(int(rng.exponential(0.0004) * w * h), 2)).T
        fired[y, x] = 0
    out = Image.fromarray(fired)
    if till:
        pitch = scale * rng.uniform(1.07, 1.78)
        if pitch > 1.50 and rng.random() < 0.62:
            grid = max(1, round(target[0] / pitch)), max(1, round(target[1] / pitch))
            out = pin_grid(out.resize(grid), target, pitch, rng)
        else:
            out = out.resize(target)
        radius = rng.uniform(0.10, 0.35) * scale
        out = Image.frombytes("L", target, native.blur(out.tobytes(), target, radius, 2, threads))
        ink = rng.choice([(0, 0, 0), (12, 10, 8), (24, 21, 21), (33, 32, 67), (80, 68, 137)])
        # Paper rolls discolor unevenly and thin strokes fade first.
        stain = rng.integers(0, rng.choice([3, 5, 9, 15, 26, 54]), (27, 4), dtype=np.uint8)
        shade = np.asarray(Image.fromarray(stain).resize(target))
        out = Image.fromarray(np.minimum(255 - shade, np.asarray(out)))
        out = ImageOps.colorize(out, tuple(int(i) for i in ink), (255, 255, 255))
        out = jpeg(out, int(rng.integers(65, 96)))
    else:
        out = out.resize(target).point(lambda p: (p - 12) * 1.13)
    return (
        out,
        np.diag((target[0] / w, target[1] / h, 1)) @ matrix,
        {"threshold": threshold, "pressure": pressure, "angle": angle},
    )


def capture(image, mode, seed, *, threads=4, layout="", desk=None, display=None, framing=()):
    if mode not in MODES:
        raise ValueError(f"unknown capture {mode}")
    if mode == "clean":
        return image, np.eye(3), {}
    rng = np.random.default_rng(seed)
    if mode in {"photo", "camera", "thermal"}:
        return _photo(image, layout, mode, rng, framing, desk, display, threads)
    if image.mode != "L":
        image = image.convert("L")
    if mode == "archive":
        return _archive(image, rng, layout in {"receipt", "register"}, threads)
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
        mask = (levels >= cutoff).astype(np.uint8) * 255
        # A dirty scan head streaks the page in the feed direction.
        if width > 100 and rng.random() < 0.54:
            x = rng.integers(1, width - 3)
            stripe = mask[:, x : x + rng.integers(1, 4)]
            stripe[:] = stripe // 2 + rng.integers(14, 104, dtype=np.uint8)
        scale = rng.uniform(0.37, 0.65)
        w, h = max(1, round(width * scale)), max(1, round(height * scale * rng.uniform(0.86, 1.05)))
        result = Image.fromarray(mask).resize((w, h), Image.Resampling.BICUBIC)
        matrix = np.diag((w / width, h / height, 1))
        if min(w, h) > 128 and rng.random() < 0.65:
            skew = np.eye(3)
            skew[0, :] = (0.96, rng.uniform(-0.034, 0.034) * w / h, 0.02 * w)
            skew[0, 2] -= skew[0, 1] * h / 2
            result = Image.frombytes(
                "L",
                (w, h),
                native.warp(result.tobytes(), (w, h), (w, h), inverse(skew).ravel().tolist(), 255, False, threads),
            )
            matrix = skew @ matrix
        return result, matrix, {"threshold": threshold, "blur": blur}
    # Spread or thin the ink before optical sampling. Blend rather than
    # completely eroding the thinnest strokes in small print.
    ink = rng.uniform(-0.24, 0.55)

    angle = rng.uniform(-1.7, 1.7)
    scale = rng.uniform(0.66, 1.03) if mode == "copy" else rng.uniform(0.78, 1.16)
    size = round(width * scale), round(height * scale)
    src = np.array(_corners((0, 0, width, height)), float)
    dest = project(src, rotation(image.size, angle))
    dest -= dest.mean(0)
    dest *= np.min((np.asarray(size) * 0.49) / np.abs(dest).max(0))
    dest += np.asarray(size) / 2
    matrix = perspective(src, dest)
    altered = native.spread(image.tobytes(), image.size, ink, threads)
    warped = native.warp(altered, image.size, size, inverse(matrix).ravel().tolist(), 255, True, threads)
    blur = rng.uniform(0.25, 0.85) if mode == "copy" else rng.uniform(0.12, 0.62)
    pixels = native.blur(warped, size, blur, 2, threads)
    del altered, warped
    if mode == "copy":
        threshold = rng.uniform(136, 194)
        # A hard cutoff would erase thin dashes. Mix in the binarized image.
        gray = np.arange(256, dtype=np.float32)
        lut = np.rint(0.65 * gray + 0.35 * 255 * (gray > threshold)).astype(np.uint8)
        pixels = native.blur(pixels.translate(lut.tobytes()), size, 0.45, 1, threads)
    light = rng.uniform(0.76, 1, (3, 3)).astype(np.float32)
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
        "border": 255,
    }
    if mode == "copy":
        settings["threshold"] = threshold
    return result, matrix, settings


def _corners(box):
    left, top, right, bottom = box
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def project_capture(matrix, quads, curl=None, size=None):
    """Map source pixels through the optional receipt curl and camera transform.

    Returns:
        Coordinates in the final image, including fractional pixel positions.
    """
    points = np.asarray(quads, np.float64)
    if curl is not None:
        bow, fold, roll, t = curl
        w, h = size
        y = points[..., 1] / h
        points = points.copy()
        points[..., 0] += 4 * (bow * y * (1 - y) + fold * (np.minimum(y, t) - t * y))
        x = points[..., 0] / w
        points[..., 1] += 4 * roll * x * (1 - x)
    return project(points, matrix)


def annotations(plan, positions, matrix, detail, curl=None):
    if detail not in {"line", "word", "character"}:
        raise ValueError("choose line, word or character detail")
    if not plan.slots:
        return []
    source = np.asarray([quad for quad, _ in positions])
    size = plan.width, plan.height
    quads = project_capture(matrix, source, curl, size)
    boxes = np.concatenate((source.min(1), source.max(1)), axis=1)
    bounds = np.concatenate((quads.min(1), quads.max(1)), axis=1)
    cells = [_corners(slot.cell_box) for slot in plan.slots if slot.cell_box is not None]
    cell_quads = iter(project_capture(matrix, cells, curl, size)) if cells else iter(())
    if detail != "line":
        # Project shared character boundaries once per page, including spaces.
        lengths = [len(s) for _, s in positions]
        starts = np.cumsum([0, *lengths])
        stops = np.concatenate([s for _, s in positions])[:, None]
        a, b, c, d = np.repeat(source, lengths, axis=0).transpose(1, 0, 2)
        edges = project_capture(matrix, np.stack((a + stops * (b - a), d + stops * (c - d)), axis=1), curl, size)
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
        if slot.surface is not None:
            line.update(source_quad=source[index].tolist(), perspective=True)
        elif slot.angle or slot.mirrored:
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
            if slot.surface is not None:
                m = perspective(np.array(_corners((0, 0, 1, 1)), float), quads[index])
                points = project(
                    np.stack((np.repeat(advances[:, None], 2, axis=1), np.tile([0, 1], (len(advances), 1))), axis=2), m
                )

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
