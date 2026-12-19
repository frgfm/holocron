# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Rotated labels and illustrated dispatch sheets. All coordinates precede camera capture."""

import math
import random
import string

import numpy as np
from PIL import Image, ImageDraw

from .layout import Face, Plan, Slot, _token, compose


def _code(payload, size, kind):
    import zxingcpp as zx  # noqa: PLC0415

    code = zx.create_barcode(payload, getattr(zx, kind))
    pixels = np.asarray(zx.write_barcode_to_image(code, add_quiet_zones=True, add_hrt=False))
    h, w = pixels.shape
    scale = max(1, size // w)
    return Image.fromarray(pixels).resize(
        (w * scale, h * scale if kind == "QRCode" else min(139, h * scale)), Image.Resampling.NEAREST
    ), code.text


def _chart(rng):
    image = Image.new("L", (860, 368), 255)
    draw = ImageDraw.Draw(image)
    for y in range(6, 367, 90):
        draw.line((2, y, 858, y), rng.randint(157, 213), 2)
    draw.line((2, 4, 2, 366, 858, 366), 25, 3)
    style = rng.choice(("bars", "line", "scatter"))
    points = [(70 + 120 * i, rng.randint(12, 326)) for i in range(7)]
    if style == "line":
        draw.line(points, 32, 6)
    for x, y in points:
        if style == "bars":
            draw.rectangle((x - 37, y, x + 37, 365), rng.randint(24, 136))
        else:
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), 12)
    return image, style


def _icon(symbol):
    image = Image.new("L", (96, 96), 255)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((1, 1, 94, 94), 7, outline=0, width=5)
    if symbol == "up":
        for x in (31, 65):
            draw.line((x, 75, x, 20), 0, 6)
            draw.polygon(((x - 14, 36), (x, 17), (x + 14, 36)), 0)
    elif symbol == "dry":
        draw.pieslice((14, 18, 82, 82), 180, 360, 0)
        draw.line((48, 13, 48, 72), 0, 5)
        draw.arc((31, 62, 50, 81), 0, 180, 0, 5)
    else:
        draw.chord((23, -10, 73, 56), 0, 180, 0)
        draw.line((48, 52, 48, 75), 0, 6)
        draw.line((29, 75, 67, 75), 0, 5)
    return image


def scene(records, seed, layout, language):
    rng = random.Random(seed)  # noqa: S311
    plan = Plan(1280, 1536, language, layout)
    fr = language == "fr"
    body, heavy, small = rng.choices(records, k=3)

    def label(text, x, y, width, size, kind="label", angle=0, mirror=False, parent=None, face=None):
        font = Face(face or body, size, rng.choice((400, 450, 600)))
        plan.slots.append(
            Slot(
                text,
                x - width // 2,
                y - size // 2,
                width,
                font,
                kind,
                len(plan.slots),
                "center",
                angle=angle,
                mirrored=mirror,
                region=parent,
            )
        )

    def graphic(kind, x, y, bitmap, **info):
        box = [x, y, x + bitmap.width, y + bitmap.height]
        plan.graphics.append((bitmap, {"kind": kind, "source_box": box, **info}))
        return len(plan.graphics) - 1

    def plate(x, y, face, scale=1, angle=0, mirror=False):
        frame = Image.new("L", (498, 153), 255)
        draw = ImageDraw.Draw(frame)
        draw.rounded_rectangle((1, 1, 496, 151), 12, outline=15, width=5)
        draw.rectangle((6, 10, 38, 142), rng.randint(60, 142))
        if layout == "plates":
            for center in (62, 475):
                draw.ellipse((center - 5, 70, center + 5, 80), rng.randint(64, 126))
            frame = frame.resize((round(498 * scale), round(153 * scale)))
            if mirror:
                frame = frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            frame = frame.rotate(-angle, expand=True)
        idx = graphic("plate", x - frame.width // 2, y - frame.height // 2, frame)
        letters = "".join(rng.choices(string.ascii_uppercase, k=4))
        number = str(rng.randint(100, 999))
        if rng.random() < 0.75:
            value = rng.choice((" ", "-", "")).join((letters[:2], number, letters[2:]))
            rows = [(0, value, 402, rng.randint(48, 74))]
        else:
            rows = [(-32, letters, 361, 51), (36, number, 361, 51)]
        for dy, text, width, size in rows:
            a = math.radians(angle)
            dx = -18 if mirror else 18
            cx = x + round(scale * (dx * math.cos(a) - dy * math.sin(a)))
            cy = y + round(scale * (dx * math.sin(a) + dy * math.cos(a)))
            label(text, cx, cy, round(scale * width), round(scale * size), "plate", angle, mirror, idx, face)

    if layout == "plates":
        for i in range(6):
            row, col = divmod(i, 2)
            x, y = 320 + col * 640 + rng.randint(-40, 40), 256 + row * 512 + rng.randint(-12, 12)
            plate(x, y, rng.choice(records), rng.uniform(0.45, 0.93), rng.randrange(4) * 90, rng.random() < 0.15)
        return plan

    if layout == "margin":
        # A dense page with the only sideways text in its margins.
        plan = compose(records, f"margin-{seed}", rng.choice(("contract", "invoice", "paper")), language)
        plan.layout = layout
        height = plan.height
        stamp = ("Copie de contrôle" if fr else "Reference copy") + " " + _token(rng, 6)
        label(stamp, 24, height // 2, height // 2, 24, "margin", rng.choice((90, 270)))
        return plan

    title = rng.choice(("ATLAS", "MERIDIAN", "ORBITAL", "POLARIS", "ALPINE"))
    label(title, 222, 84, 335, rng.randint(38, 54), "title", face=heavy)
    label("LOT " + _token(rng, 9), 1010, 84, 400, 28, face=small)
    plan.marks.append((65, 144, 1215, 147, 32))
    if layout == "labels":
        # Place two lines on each label. Their centers rotate with the local baseline.
        poses = [(r, m) for r in range(0, 360, 90) for m in (False, True)]
        poses.append((rng.choice((25, 45, 130, 205, 325)), False))
        rng.shuffle(poses)
        names = (
            ("Sortie", "Arrivée", "Fragile", "Dépôt", "Quai", "Contrôle", "Réserve", "Entrée", "Retours")
            if fr
            else ("Dispatch", "Transfer", "Fragile", "Station", "Gate", "Inspection", "Storage", "Entrance", "Returns")
        )
        for i, (base, mirror) in enumerate(poses):
            row, col = divmod(i, 3)
            x, y = 234 + col * 406 + rng.randint(-16, 16), 391 + row * 426 + rng.randint(-16, 16)
            angle = round((base + rng.uniform(-36, 36)) % 360, 2) if rng.random() < 0.3 else base
            a = math.radians(angle)
            size = rng.randint(21, 43)
            face = rng.choice(records)
            name = (
                names[i]
                if rng.random() < 0.65
                else rng.choice((
                    "Nantes",
                    "Québec",
                    "Tours",
                    "Bordeaux",
                    "Lille",
                    "Manchester",
                    "York",
                    "Leeds",
                    "Dublin",
                    "Oxford",
                ))
            )
            for offset, text, height in [(-23, name, size), (24, _token(rng, rng.randint(5, 11)), rng.randint(16, 31))]:
                label(
                    text,
                    round(x - offset * math.sin(a)),
                    round(y + offset * math.cos(a)),
                    304,
                    height,
                    angle=angle,
                    mirror=mirror,
                    face=face,
                )
        return plan

    label("Expédition" if fr else "Dispatch", 262, 225, 390, 48, face=heavy)
    city = rng.choice(("Lyon", "Nantes", "Rouen", "Oxford", "Bristol", "Cork"))
    label(("Plateforme de " if fr else "Delivery to ") + city, 262, 302, 405, 32)
    label(("Quai " if fr else "Dock ") + str(rng.randint(1, 99)), 262, 358, 355, 29)
    qr, value = _code("LOT-" + _token(rng, 9), rng.randint(192, 290), "QRCode")
    graphic("qr", 1005 - qr.width // 2, 178, qr, payload=value)
    kind = rng.choice(("EAN13", "Code128"))
    code, value = _code(
        "".join(rng.choices(string.digits, k=12)) if kind == "EAN13" else _token(rng, 9), rng.randint(340, 465), kind
    )
    graphic("barcode", 275 - code.width // 2, 408, code, payload=value, symbology=kind)
    label(value, 275, 590, 358, 27, "caption", face=small)
    label(rng.choice(("SCAN", "LOT", "FRAGILE", "PRIORITY", "EXPRESS")), 1055, 527, 260, 34, angle=180)
    plan.marks.append((65, 630, 1215, 632, 136))
    chart, style = _chart(rng)
    idx = graphic("chart", 220, 780, chart, style=style)
    label("Volume hebdomadaire" if fr else "Weekly volume", 329, 701, 530, 39, "caption", parent=idx, face=heavy)
    label("Colis par jour" if fr else "Boxes per day", 106, 964, 340, 31, "axis", 270, parent=idx)
    label(
        rng.choice(("Janvier", "Février", "Décembre") if fr else ("January", "February", "December")),
        1153,
        964,
        329,
        28,
        "axis",
        90,
        parent=idx,
    )
    unit = rng.choice((5, 10, 15, 20, 25, 50))
    for i in range(4):
        label(str((4 - i) * unit), 174, 786 + i * 90, 62, 27, "tick", parent=idx)
    days = (
        ("Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim") if fr else ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    )
    for i, day in enumerate(days):
        label(day, 290 + i * 120, 1189, 107, 25, "tick", parent=idx)
    plan.marks.append((65, 1252, 1215, 1254, 136))
    plate(322, 1390, heavy)
    label(
        rng.choice(("Contrôle", "Réception", "Approuvé") if fr else ("Checked", "Received", "Approved")),
        764,
        1390,
        300,
        36,
        mirror=True,
    )
    for x, symbol in zip((974, 1106), rng.sample(("up", "dry", "fragile"), 2), strict=True):
        graphic("icon", x, 1341, _icon(symbol), symbol=symbol)
    return plan
