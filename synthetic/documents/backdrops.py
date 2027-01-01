# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Local, unlettered backgrounds. Quads follow the reading direction of each surface."""

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .capture import _corners


class Backdrop(NamedTuple):
    file: Path
    digest: str
    panels: np.ndarray
    roles: list[str]


def read_scenes(path, split="train"):
    groups = defaultdict(list)
    seen = {}
    root = path.parent.resolve()
    for line in path.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        file = (path.parent / obj["image"]).resolve()
        kind, part = obj["kind"], obj["split"]
        if not file.is_relative_to(root) or part not in {"train", "held"}:
            raise ValueError("expected a local backdrop and train or held split")
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if seen.setdefault(digest, part) != part:
            raise ValueError("backdrop appears in both splits")
        if part != split:
            continue
        with Image.open(file) as im:
            w, h = im.size
            if max(w, h) > 4096 or max(w, h) > 5 * min(w, h) or im.getexif().get(274, 1) != 1:
                raise ValueError("supply upright backgrounds up to 4096 pixels per side")
        panels = np.array(obj.get("panels", []), float).reshape(-1, 4, 2)
        n = len(panels)
        if not {"keyboard": n > 0, "signs": n > 0, "display": n == 1, "table": n == 0}.get(kind):
            raise ValueError("expected keycaps, signs, a single display or an empty table")
        edges = np.roll(panels, -1, axis=1) - panels
        if not (
            np.all((panels >= 0) & (panels <= [w, h]))
            and np.all(np.linalg.det(np.stack((edges, np.roll(edges, -1, axis=1)), axis=2)) > 16)
        ):
            raise ValueError("use clockwise convex panels inside the image")
        roles = obj.get("roles", ["shop"] * len(panels))
        if len(roles) != len(panels) or set(roles) - {"shop", "notice", "exit", "route", "level", "sale"}:
            raise ValueError("specify one valid role per surface")
        groups[kind].append(Backdrop(file, digest, panels, roles))
    if not groups:
        raise ValueError("no backdrops for the selected split")
    return groups


def material(item, seed):
    data = item.file.read_bytes()
    if hashlib.sha256(data).hexdigest() != item.digest:
        raise ValueError("backdrop changed since loading the manifest")
    with Image.open(io.BytesIO(data)) as im:
        rgb = im.convert("RGB")
    if len(item.panels) == 0:
        # Vary focal distance and crop, preserving the texture scale on both axes.
        rng = np.random.default_rng(seed)
        size = round(min(rgb.size) * rng.uniform(0.7, 1))
        x, y = (int(rng.integers(0, n - size + 1)) for n in rgb.size)
        rgb = rgb.resize((448, 448), box=(x, y, x + size, y + size))
    else:
        # Vary saturation while keeping neutral grays neutral.
        saturation = np.random.default_rng(seed).uniform(0.55, 1.04)
        matrix = saturation * np.eye(3) + (1 - saturation) * np.array([0.299, 0.587, 0.114])
        rgb = rgb.convert("RGB", np.column_stack((matrix, np.zeros(3))).ravel().tolist())
    return rgb


def _wall(rng, image):
    # Masonry joints and cast shadows share the wall plane.
    draw = ImageDraw.Draw(image)
    w, h = image.size
    brick = rng.choice((38, 64, 112))
    for j, y in enumerate(range(0, h, brick)):
        for x in range(-brick * 2 * (j % 2), w, 4 * brick):
            tone = rng.choice(
                ("#b9a588", "#ae997c", "#c5b291", "#d4bda1")
                if brick > 48
                else ("#9f4e35", "#824435", "#894e3e", "#ab6348")
            )
            draw.rectangle((x, y, x + brick * 4 - 2, y + brick - 3), tone, "#754f3c", 2)
            draw.line((x, y + 2, x + brick * 4 - 3, y + 2), "#e5c4a4", 2)
    panels = []
    trim = rng.choice(("#2e4a39", "#203866", "#6f2722", "#f2ecdd"))
    n = rng.randint(1, 2)
    for j in range(n):
        x, y = rng.randint(105, 225), rng.randint(80, 167) + 320 * j + (150 if n == 1 else 0)
        r, b = x + rng.randint(580, 819), y + rng.randint(120, 210)
        draw.rounded_rectangle((x + 10, y + 18, r + 11, b + 18), 12, "#47352f")
        draw.rounded_rectangle((x, y, r, b), 12, trim, "#15181d", 5)
        draw.rounded_rectangle((x + 10, y + 10, r - 10, b - 10), 9, None, "#e3bf77", 3)
        for u in (x + 23, r - 23):
            mid = (y + b) // 2
            draw.ellipse((u - 6, mid - 6, u + 6, mid + 6), "#a08f7e", "#392f27", 2)
            draw.line((u - 3, mid + 1, u + 3, mid - 1), "#4c4540", 2)
        panels.append(_corners((x + 38, y + 19, r - 38, b - 19)))
    return panels


def _daylight(image, rng):
    # Low-frequency shade and finer surface variation, kept at thumbnail resolution.
    noise = np.random.default_rng(rng.getrandbits(64))
    field = np.zeros((192, 288), np.float32)
    for n in (6, 20, 90):
        tile = Image.fromarray(noise.standard_normal((n, n * 2), dtype=np.float32))
        field += np.asarray(tile.resize((288, 192)))
    slope = rng.uniform(-1, 1)
    y, x = np.ogrid[-1:1:192j, -1:1:288j]
    shadow = (field + 2 * x + y * slope > rng.uniform(-1.6, 2.4)).astype(np.float32)
    mask = Image.fromarray((13 + 7 * field + rng.uniform(30, 78) * shadow).clip(0, 255).astype(np.uint8))
    image.paste(
        (12, 20, 31),
        (0, 0, *image.size),
        mask.filter(ImageFilter.GaussianBlur(rng.uniform(0.85, 2.1))).resize(image.size),
    )


def store(rng, graphic, mark):
    # A row of stores shares one horizon, cornice and sidewalk. Frames divide reflected glass.
    size = 1152, 768
    sky = rng.choice(("#859eac", "#c5cfcd", "#a9bacc", "#495c70"))
    wall = rng.choice(("#bc8468", "#dacdb6", "#aaa395", "#697076"))
    image = Image.new("RGB", size, wall)
    if rng.random() < 0.31:
        panels = _wall(rng, image)
        _daylight(image, rng)
        return image, np.array(panels, float)
    draw = ImageDraw.Draw(image)
    for y in range(0, 180, 28):
        draw.line((0, y, size[0], y), "#000000", 1)
    for x in range(-40, size[0], rng.randint(183, 270)):
        draw.rectangle((x, -2, x + 105, 154), "#252930", "#ede0c6", 6)
        draw.rectangle((x + 12, 0, x + 95, 119), sky)
        draw.line((x + 53, 0, x + 53, 130), "#d8d1c3", 5)
        draw.rectangle((x - 10, 147, x + 115, 163), "#dbcdb1")
    draw.rectangle((0, 178, 1152, 201), "#38322f")
    draw.rectangle((0, 715, 1152, 768), "#a7a097")
    for x in range(0, 1300, 180):
        draw.line((x, 715, x - 43, 768), "#595958", 2)
    panels = []
    shops = rng.choice((1, 1, 2, 2, 3))
    for j in range(shops):
        x, r = j * 1152 // shops, (j + 1) * 1152 // shops
        trim = rng.choice(("#173f39", "#6a2421", "#1b344c", "#a06937", "#343535", "#204e74"))
        draw.rectangle((x, 202, r, 715), trim, "#201e1c", 4)
        top = rng.randint(300, 373)
        paint = trim if rng.random() < 0.54 else rng.choice(("#ebdeb9", "#fff6e6", "#f5b740", "#aa2528"))
        draw.rectangle((x + 9, 210, r - 9, top), paint, "#171818", 4)
        draw.line((x + 11, 214, r - 11, 214), "#bcad94", 2)
        left = x + rng.randint(23, 67)
        if rng.random() < 0.3:
            side = min(60, top - 238)
            graphic("logo", left, (top + 210 - side) // 2, mark(rng, side))
            left += side + 8
        panels.append(_corners((left, 222, r - 26, top - 10)))
        # Seen through the glass, backlit products give way to a reflection of the opposite buildings.
        glass = Image.new("RGB", (r - x - 52, 680 - top), "#251f1b")
        g = ImageDraw.Draw(glass)
        for y in range(rng.randrange(107, 182), glass.height, rng.randint(39, 77)):
            g.rectangle((0, y, glass.width, y + 6), "#6b4c37")
            for u in range(2, glass.width, 18):
                g.rectangle(
                    (u, y - rng.randint(10, 38), u + 14, y),
                    rng.choice(("#ab6c44", "#dbb45e", "#604e45", "#815437", "#9f8c64")),
                )
        for u in range(50, glass.width, 115):
            g.ellipse((u, 39, u + 21, 60), "#fff0c1")
        reflection = Image.new("RGB", glass.size, sky)
        a = ImageDraw.Draw(reflection)
        for u in range(-60, glass.width, 126):
            y = rng.randint(8, 104)
            a.rectangle((u, y, u + 126, glass.height), rng.choice(("#ad9685", "#a3a29b", "#756d63")))
            for k in range(y + 16, glass.height, 67):
                for v in range(u + 8, u + 126, 42):
                    a.rectangle((v, k, v + 20, k + 38), "#272e37")
        image.paste(
            Image.blend(glass.filter(ImageFilter.GaussianBlur(2)), reflection.filter(ImageFilter.GaussianBlur(1)), 0.4),
            (x + 26, top + 14),
        )
        for u in range(x + 26, r - 20, 150):
            draw.rectangle((u, top + 12, u + 9, 696), trim, "#1d211e", 2)
            draw.line((u + 2, top + 14, u + 2, 695), "#b9b6ae", 2)
        draw.rectangle((x + 1, top + 4, r - 2, top + 14), "#161716")
        draw.rectangle((x + 36, top + 85, x + 144, 704), None, trim, 10)
        draw.rectangle((x + 120, top + 193, x + 124, top + 245), "#c1aa73")
        for u in range(x + 195, r - 122, 150):
            if rng.random() < 0.48:
                continue
            y = top + rng.randint(74, 144)
            if rng.random() < 0.43:
                # A vinyl decal leaves the products and reflections visible between strokes.
                panels.append(_corners((u - 3, y, u + 108, y + rng.randint(27, 46))))
                continue
            draw.rectangle((u, y, u + 92, y + 121), rng.choice(("#f3c14b", "#f9f1d8", "#8e3524", "#31505f")))
            panels.append(_corners((u + 6, y + 9, u + 86, y + 110)))
    _daylight(image, rng)
    return image, np.asarray(panels, float)
