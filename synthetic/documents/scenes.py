# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Rotated labels and illustrated dispatch sheets. All coordinates precede camera capture."""

import math
import random
import string

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from synthetic.imaging import perspective, project

from .backdrops import store
from .capture import _corners
from .layout import CAMERA_LAYOUTS, Face, Plan, Slot, _amount, _token, compose, font

_PLATES = ("LLDDDLL",) * 4 + ("LLLDDDD", "LLDDLLL", "LLLDDD", "LLDDDDD", "DLDDDDD", "LDLDDL", "DDDLLDD")
_OPS = ["!=", "==", ">=", "<=", "&&", "||", "+=", "-=", ">>", "*=", "+", "=", "!==", "|"]


def _mac(rng):
    return ":".join(f"{rng.randrange(256):02X}" for _ in range(6))


def _serial(rng):
    if rng.random() < 0.15:
        return _mac(rng)
    alphabet = rng.choice((
        "1lI0OS5U2ZB8G6",
        string.ascii_letters + string.digits,
        string.ascii_uppercase + string.digits,
    ))
    return rng.choice(("-", "/", "", " ")).join(
        "".join(rng.choices(alphabet, k=rng.randint(2, 6))) for _ in range(rng.randint(2, 4))
    )


def _rating(rng):
    level = rng.choice(("I", "II", "III", "IV", "V", "VI", "VII", "IX", "XI", "XII"))
    grade = rng.choice(("Classe", "Class", "Type", "Category", "Rev.", "CAT", "Series", "Niveau"))
    unit = rng.choice(("V", "mA", "A", "Hz", "W", "kW", "V DC", "V AC"))
    value = rng.choice((f"{rng.randint(1, 480)} {unit}", f"IP{rng.randint(20, 69)}", _token(rng, 6)))
    if rng.random() < 0.45:
        value = f"{rng.randint(5, 400)} {unit}"
        other = f"{rng.randint(1, 21)}.{rng.randrange(10)} {rng.choice(('A', 'W', 'V', 'mA'))}"
        return value + rng.choice((" / ", " - ", " | ")) + other
    return rng.choice((" / ", " - ", " ", " | ")).join(rng.sample((value, f"{grade} {level}"), 2))


def identifier(rng, kind):
    if kind == "plate":
        pattern = rng.choice(_PLATES)
        return "".join(rng.choice(string.ascii_uppercase if c == "L" else string.digits) for c in pattern)
    if kind in {"serial", "rating"}:
        return _serial(rng) if kind == "serial" else _rating(rng)
    name = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9)))
    number = rng.randint(1, 9999)
    if kind == "price":
        value = _amount(rng.randint(1, 150000), rng.random() < 0.5)
        unit = rng.choice(("h", "kg", "kWh", "km", "mois", "item", "V", "pc", "ml", "lot"))
        symbol = rng.choice(("USD", "CAD", "EUR", "GBP", "$", "€"))
        amount = rng.choice((f"{symbol} {value}", f"{value} {symbol}", symbol + value))
        tag = rng.choice(("net", "TTC", "HT", "incl.", "TVA", "Tax"))
        return f"{amount} {tag} {rng.choice(('/', ':', '-', 'x', '+', '/'))} {rng.randint(1, 40)} {unit}"
    if kind == "address":
        place = rng.choice((
            "de la Gare",
            "du Marché",
            "des Érables",
            "d\u2019Azur",
            "de l\u2019Est",
            "Sainte-Croix",
            "du Parc",
        ))
        start = rng.choice((f"{number} rue", f"{number} av.", "Café", "Hôtel", "Institut", "École", "Immeuble"))
        end = rng.choice(("", "", " - entrée B", " - ét. 2", ", Québec", ", Rennes", ", Montréal"))
        return f"{start} {place}{end}"
    if kind == "url":
        host = f"{name}.{rng.choice(('io', 'fr', 'test', 'example', 'org', 'net', 'com'))}"
        port = rng.choice(("", f":{number}", f":{10 * rng.randint(3, 500)}"))
        path = rng.choice((f"v{rng.randrange(15)}", "api", "go", "p"))
        query = rng.choice((f"?key={name}", "?id=" + _token(rng, 3), "/" + str(number)))
        return f"{rng.choice(('https://', 'http://', ''))}{host}{port}/{path}{query}"
    return _command(rng, name, number, kind)


def _command(rng, name, number, kind):
    ext = rng.choice(("json", "py", "toml", "yaml", "txt", "log", "rs", "sh"))
    quote = rng.choice(('"', "'"))
    path = f"{rng.choice(['./', '../', '/tmp/', 'src/'])}{name}-{rng.randint(0, 9)}.{ext}"  # noqa: S108
    quoted = f"{quote}{path}{quote}"
    if kind == "code":
        op = rng.choice(_OPS)
        key = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 7)))
        rhs = rng.choice((str(number), f"{quote}{key}{quote}", key, f"{key}({number})", "true"))
        return rng.choice((
            f"if ({name} {op} {rhs}) {{",
            f"{name}[{number}] {op} {rhs};",
            f"{name}.{key}({quoted})",
            f"{name} --{key} {quoted}",
            f"{{ {key}: {rhs}, {name}: {number} }}",
            f"{name} {op} {rhs}",
            f"{name}.map {{ {key}($0) }}",
            f"{name} && {key} -i {number}",
        ))
    return rng.choice((
        f"ERR_{number}: {name}({quoted})",
        f"{path}:{number}: {rng.choice(('missing key', 'invalid type', 'unexpected EOF'))}",
        f"[{name.upper()}] {path} -> {number}",
        f"{name}_{number} = [{quoted}]",
        f"$ {name} --file {path} -n {number}",
        f"{name}[{number}] = {name}.get({quote}{_token(rng, 4)}{quote})",
        f"if ({name}[{number}] == 0) return 1;",
        f"log.warn({quote}status_{number}{quote})",
        f"var {name} = {quote}{_token(rng, 4)}{quote}",
    ))


def _plate_frame(rng, width, height):
    image = Image.new("L", (width, height), rng.randint(180, 255))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (0, 0, width - 1, height - 1), height // 10, outline=rng.randrange(90), width=max(1, height // 24)
    )
    band = round(rng.uniform(0.055, 0.095) * width)
    for left in rng.choice(((0,), (0, width - band), (0, width - band), ())):
        draw.rectangle((left, 1, left + band - 1, height - 2), rng.randint(18, 110))
        for _ in range(4):
            x, y = left + rng.randrange(band), rng.randrange(height)
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), 230)
    if rng.random() < 0.7:
        r = max(1, height // 25)
        for x in (width // 4, 3 * width // 4):
            y = rng.choice((height // 9, height * 8 // 9))
            draw.ellipse((x - r, y - r, x + r, y + r), rng.randrange(135))
    return image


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


def _mark(rng, side, *, control=False):
    # Procedural silhouettes, cutouts, toolbar controls and emblems.
    im = Image.new("L", (96, 96), 255)
    draw = ImageDraw.Draw(im)
    tone, stroke = rng.randrange(96), rng.randint(4, 12)
    kind = rng.randrange(16 if control else 10)
    if kind in {10, 11}:
        draw.ellipse((4, 4, 91, 91), outline=tone, width=stroke)
        for x in (32, 63):
            draw.ellipse((x - 5, 28, x + 5, 40), tone)
        draw.arc((21, 30, 75, 74), 10, 170, tone, 6)
    elif kind == 12:
        draw.arc((9, 10, 87, 88), -60, 240, tone, stroke)
        draw.line((48, 0, 48, 42), tone, stroke)
    elif kind == 13:
        draw.polygon(((48, 3), (94, 88), (2, 88)), outline=tone, width=stroke)
        draw.line((48, 38, 48, 60), tone, 7)
        draw.ellipse((44, 66, 52, 74), tone)
    elif kind >= 14:
        for x in (18, 78):
            draw.line((x, 18, 96 - x, 78), tone, stroke)
        draw.rounded_rectangle((1, 1, 94, 94), rng.choice((9, 46)), outline=tone, width=5)
    elif kind == 0:
        draw.ellipse((6, 6, 63, 63), outline=tone, width=stroke)
        draw.line((55, 55, 90, 90), tone, stroke)
    elif kind == 1:
        for y in (18, 46, 74):
            draw.line((4, y, 92, y), tone, stroke)
            x = rng.randint(18, 78)
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), tone)
    elif kind == 2:
        draw.rounded_rectangle((5, 5, 90, 90), rng.randint(2, 42), outline=tone, width=stroke)
        draw.line((22, 48, 42, 66, 74, 28), tone, stroke)
    elif kind == 3:
        draw.ellipse((2, 2, 94, 94), tone)
        draw.polygon(((34, 24), (76, 48), (34, 72)), 255)
    elif kind == 4:
        for x in range(7, 90, 14):
            y = rng.randrange(5, 43)
            draw.rounded_rectangle((x, y, x + 8, 96 - y), 4, tone)
    elif kind == 5:
        for _ in range(rng.randint(2, 6)):
            draw.polygon([(rng.randrange(96), rng.randrange(96)) for _ in range(4)], tone)
        draw.ellipse((38, 38, 58, 58), 255)
    else:
        sides = rng.randint(3, 10)
        start = rng.randrange(360)
        for radius, color in ((46, tone), (rng.randint(12, 35), 255), (rng.randint(1, 20), tone)):
            draw.regular_polygon((48, 48, radius), sides, start + rng.choice((0, 45)), color)
    return im.resize((side, side), Image.Resampling.LANCZOS)


def sign_word(rng, fr):
    # Sample letters independently so even unfamiliar sequences get supervision.
    p = rng.random()
    if p < 0.035:
        return str(rng.randint(10, 9999))
    if p < 0.06:
        return f"{rng.choice(('', '', '-'))}{rng.randrange(1, 20) * 5}%"
    if p < 0.12:
        units, cents = rng.randint(1, 99), f"{rng.randrange(100):02}"
        return f"{units},{cents}€" if fr else f"{rng.choice(('£', '$', '$'))}{units}.{cents}"
    n = round(rng.triangular(2, 10, 3))
    if p < 0.25:
        pool = rng.choice(("1lI0OS5U2ZB8G6", string.ascii_letters + string.digits))
        return "".join(rng.choices(pool, k=n))
    text = "".join(rng.choices(string.ascii_lowercase, k=n))
    if rng.random() < 0.32:
        i = rng.randrange(1, len(text))
        insert = rng.choice("éèàçêô") if fr and rng.random() < 0.5 else rng.choice((text[i], "-", "'", "&"))
        text = text[:i] + insert + text[i:]
    return rng.choice((text.upper(),) * 4 + (text.capitalize(), text))


def sign_pair(rng, fr):
    # Change one glyph, often at a vulnerable end of the crop.
    text = sign_word(rng, fr)
    i = rng.choice((0, len(text) - 1, rng.randrange(len(text))))
    groups = "Il1i", "DOQ0", "GC6", "B8", "Z2", "S5", "EF", "UVY", "oce", "hnm"
    pool = next((g for g in groups if text[i] in g), string.ascii_letters)
    other = rng.choice(pool.replace(text[i], ""))
    return text, text[:i] + other + text[i + 1 :]


def _signs(plan, rng, records, graphic, backdrop):
    image, panels = (backdrop[0], backdrop[1].panels) if backdrop else store(rng, graphic, _mark)
    # Render the lettering above final sensor resolution, even on a small background.
    if image.width < 900:
        size = 960, round(image.height * 960 / image.width)
        panels = (np.asarray(size) / image.size) * panels
        image = image.resize(size)
    plan.width, plan.height = image.size
    plan.background = image
    sans = [r for r in records if "Sans" in r.family and "Italic" not in r.path.name] or records
    fr = plan.language == "fr"
    for i, quad in enumerate(panels):
        # Size type in the plane of the sign, before perspective and camera sampling.
        sides = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
        w, h = sides[1::2].mean(), sides[::2].mean()
        plane = perspective(np.array(_corners((0, 0, w, h))), quad)
        center = quad.mean(0)
        red, green, blue = image.getpixel(tuple(center.astype(int)))
        luma = 0.299 * red + 0.587 * green + 0.114 * blue
        light = luma > 125
        ink = (
            rng.choice(((31, 30, 26), (24, 49, 72), (99, 32, 28)))
            if light
            else rng.choice(((255, 249, 230), (253, 210, 126), (255, 255, 255)))
        )
        opacity = rng.triangular(0.42, 0.99, 0.93)
        rows = _lettering(rng, w, h, fr, backdrop[1].roles[i] if backdrop else "shop")
        face = rng.choice(sans if rng.random() < 0.62 else records)
        # Foreshortening and condensed type both reduce the horizontal pitch.
        aspect = rng.triangular(0.46, 1.10, 0.8)
        for row, words in enumerate(rows):
            height = min(rng.triangular(0.32, 0.92, 0.67) * h / len(rows), w / (sum(map(len, words)) * 0.91))
            if row and w > h and len(rows) == 2:
                height *= 0.65
            # A translucent decal and soft focus can jointly erase small strokes.
            paint = ink
            if height < 18 and 80 < luma < 170:
                paint = (15, 20, 25) if light else (250, 250, 248)
            size = round(min(256, max(16, 2 * height)))
            weight = rng.randint(300, 930)
            tracking = min(24, max(-size * 0.06, height * rng.triangular(-0.06, 0.16, 0)))
            typeface = Face(face, size, weight, tracking)
            f = font(typeface)
            widths = [f.getlength(t) + len(t) * typeface.tracking for t in words]
            gap = height * rng.triangular(0.12, 0.85, 0.34)
            factor = min((w * 0.94 - gap * (len(words) - 1)) / sum(widths), height * 1.28 * aspect / typeface.size)
            span = sum(widths) * factor + gap * (len(words) - 1)
            x = w * 0.03 if len(rows) > 2 and w > h else (w - span) / 2
            y = h * (row + 0.5) / len(rows)
            for col, (text, width) in enumerate(zip(words, widths, strict=True)):
                right = x + width * factor
                corners = project(np.array(_corners((x, y - height / 2, right, y + height / 2))), plane)
                plan.slots.append(
                    Slot(
                        text,
                        0,
                        0,
                        round(width) + 2 * typeface.size,
                        typeface,
                        "sign",
                        i,
                        column=col,
                        ink=paint,
                        surface=corners,
                        opacity=max(opacity, 1 - height / 115),
                    )
                )
                x = right + gap


def _lettering(rng, w, h, fr, role):
    # Choose the kind of inscription from the surface, never from a list of street names.
    def name():
        onset = "BCDFGHJKLMNPQRSTVWXYZ"
        text = "".join(
            rng.choice(onset) + rng.choice("AEIOU") + rng.choice(("", "", "", "L", "N", "R"))
            for _ in range(rng.randint(2, 3))
        )
        return rng.choice((text, text, text.title(), text.lower()))

    number = str(rng.randint(1, 24))
    if role in {"level", "notice"}:
        code = [rng.choice("ABCD") + number]
        return [code] if role == "level" else [["ZONE"], code]
    if role in {"route", "exit"}:
        if role == "route":
            prefix = rng.choice(("Rue", "Place", "Av.") if fr else ("North", "West", "East"))
            return [[prefix, name().title()]]
        return [[rng.choice(("Quai", "Sortie") if fr else ("Platform", "Exit")), number]]
    if role == "sale":
        return [["SOLDES" if fr else "SALE"], [f"-{rng.randint(2, 12) * 5}%"]]
    if h > w:
        opening = rng.randrange(6, 12)
        return rng.choice((
            [["OUVERT" if fr else "OPEN"], [f"{opening}:00"], [f"{opening + 10}:00"]],
            [[name()], [f"-{rng.randint(2, 12) * 5}%"]],
            [["MENU"], [f"{rng.randint(4, 24)},50€" if fr else f"${rng.randint(5, 25)}.95"]],
            [[name()], [sign_word(rng, fr)]],
        ))
    # Dense address boards and signs with tightly spaced words.
    if w >= 2 * h and w > 210 and h > 45 and rng.random() < 0.45:
        rows = rng.randint(1, min(4, int(h / 32)))
        columns = min(4, int(w / 89))
        lines = [
            [sign_word(rng, fr) if rng.random() < 0.32 else name() for _ in range(rng.randint(2, columns))]
            for _ in range(rows)
        ]
        if rows > 1 and rng.random() < 0.3:
            lines[-1] = [f"{rng.randrange(100):02}" for _ in range(5)]
    else:
        headline = [sign_word(rng, fr) if rng.random() < 0.16 else name()]
        if w > 5 * h and rng.random() < 0.62:
            headline.extend(rng.choice(([name()], ["CAFÉ" if fr else "CAFE"], ["&", name()], ["STUDIO"], ["CO."])))
        lines = [headline]
        if h >= 28 and w > 2 * h and rng.random() < 0.27:
            lines.append(["DEPUIS" if fr else "EST.", str(rng.randint(1908, 2025))])
    return lines


def _panel(plan, rng, records):
    cols, n, size = rng.choice((1, 1, 2)), rng.randint(3, 10), rng.randint(14, 32)
    step, width = round(size * rng.uniform(1.6, 2.8)), rng.randint(17, 26) * size
    plan.width, plan.height = width * cols, n * step + 2 * size
    paper, ink = rng.randint(215, 255), rng.randint(0, 160)
    if rng.randrange(2):
        paper, ink = ink, paper
    plan.marks.append((0, 0, plan.width, plan.height, paper))
    if cols == 2 and rng.randrange(2):
        plan.marks.append((width, size, width + 1, plan.height - size, ink))
    for i in range(n * cols):
        col, row = divmod(i, n)
        kind = rng.choice(("price", "address", "serial", "url", "terminal", "code"))
        x = col * width + rng.randint(size, 2 * size)
        y = size + row * step + (step - size) // 2
        face = Face(rng.choice(records), size, 400)
        plan.slots.append(Slot(identifier(rng, kind), x, y, width - 3 * size, face, kind, i, ink=ink))


def _on_keys(plan, rng, body, rows, backdrop):
    image, source = backdrop
    panels = source.panels
    plan.width, plan.height = image.size
    plan.background = image
    face = Face(body, 52, rng.choice((400, 450, 540, 620)))
    # Panels are individual key tops in row order, including partial keyboards.
    centers = panels.mean(1)
    groups = np.split(panels, np.nonzero(np.diff(centers[:, 0]) < 0)[0] + 1)
    if len(groups) < 4 and rng.random() < 0.5:
        rows = rows[1:]
    start = rng.randint(0, max(0, min(len(rows[j % len(rows)]) - len(caps) for j, caps in enumerate(groups))))
    scale = rng.uniform(0.42, 0.72)
    for j, caps in enumerate(groups):
        row = rows[j % len(rows)]
        for k, q in enumerate(caps):
            letter = row[(start + k) % len(row)]
            a, b, right, bottom = font(face).getmask(letter).getbbox()
            w, h = right - a, bottom - b
            center = q.mean(0)
            a, b = (q[1] - q[0]) * min(1, max(0.16, w / h)) * scale / 2, (q[3] - q[0]) * scale / 2
            ink = (33, 38, 47) if sum(image.getpixel(tuple(center.astype(int)))) > 395 else (243, 245, 245)
            surface = center + np.array([-a - b, a - b, a + b, -a + b])
            plan.slots.append(Slot(letter, 0, 0, 96, face, "key", j, "center", ink=ink, surface=surface))


def _keys(plan, rng, body, graphic, backdrop):
    keys = plan.layout == "keyboard"
    fr = plan.language == "fr"
    rows = ("1234567890", *("AZERTYUIOP QSDFGHJKLM WXCVBN" if fr else "QWERTYUIOP ASDFGHJKL ZXCVBNM").split())
    if backdrop:
        _on_keys(plan, rng, body, rows, backdrop)
        return
    if keys and rng.randrange(3) == 0:
        start = rng.randint(0, 3)
        rows = tuple(row[start : start + 5] for row in rows)
    if not keys:
        cols = rng.randint(3, 6)
        rows = tuple(_token(rng, cols) for _ in range(rng.randint(3, 6)))
        if not rng.randrange(8):
            rows = (rows[0][0],)
    if not rng.randrange(4):
        rows = tuple(row.lower() for row in rows)
    pitch = rng.randint(74, 145)
    plan.width, plan.height = (len(rows[0]) + 1) * pitch, (len(rows) + 1) * pitch
    deck, cap, tone = rng.choice([
        ((161, 165, 170), (34, 35, 38), (234, 236, 231)),
        ((43, 47, 51), (47, 52, 58), (219, 227, 233)),
        ((178, 184, 190), (236, 236, 234), (59, 62, 69)),
        ((31, 35, 39), (38, 39, 43), (106, 212, 238)),
        ((170, 156, 130), (221, 213, 191), (43, 38, 33)),
    ])
    plan.background = Image.new("RGB", (plan.width, plan.height), deck)
    draw = ImageDraw.Draw(plan.background)
    side = pitch // 2 - rng.randint(5, 9)
    size = round(side * rng.uniform(0.47 if keys else 0.62, 1.03))
    dx = round((side - size / 2) * rng.uniform(0.25, 0.82)) if keys and rng.randrange(2) else 0
    depth = rng.randint(3, pitch - 2 * side - 3)
    face = Face(body, size, rng.choice((400, 450, 600, 700)))
    radius = rng.randint(5, max(5, side // 3)) if keys or rng.randrange(2) else side

    # Molded caps have a dark well, a recessed face and a highlight on the upper rim.
    def key(x, y, width):
        left, t, r, b = x - width, y - side, x + width, y + side
        color = rng.choice(((49, 97, 128), (161, 71, 41))) if not keys and rng.random() < 0.14 else cap

        def shade(v):
            return tuple(min(255, max(0, c + v)) for c in color)

        draw.rounded_rectangle((left - 2, t - 2, r + 2, b + depth + 1), radius + 1, (18, 18, 19))
        draw.rounded_rectangle((left, t, r, b + depth), radius, shade(-44))
        draw.rounded_rectangle((left, t, r, b), radius, shade(31))
        draw.rounded_rectangle((left + 2, t + 2, r - 2, b), radius, shade(-10))
        draw.rounded_rectangle((left + 3, t + 3, r - 3, b - 3), radius, shade(rng.randrange(-3, 6)))

    for j, row in enumerate(rows):
        y = (j + 1) * pitch
        offset = round((0.82, 1, 1.22, 1.7)[j] * pitch) if keys and len(rows[0]) > 5 else pitch
        if keys and j == 3 and len(row) < len(rows[0]):
            for left, right in (
                (pitch // 4, offset - pitch // 2),
                (offset + len(row) * pitch - pitch // 2, plan.width - pitch // 4),
            ):
                width = (right - left) // 2
                cx = left + width
                key(cx, y, width - 6)
                icon = ImageOps.colorize(_mark(rng, size, control=True), tone, cap)
                graphic("icon", cx - size // 2, y - size // 2, icon)
        for i, char in enumerate(row):
            x = offset + i * pitch
            key(x, y, side)
            if not keys and (i or j) and rng.random() < 0.39:
                mark = ImageOps.colorize(_mark(rng, size, control=True), tone, cap)
                graphic("icon", x - size // 2, y - size // 2, mark)
            else:
                text = (
                    char if keys or len(rows) == 1 or rng.randrange(3) else rng.choice(("OK", "F1", "ON", "A2", "12"))
                )
                left, top = x - side + 4 - dx, y - size // 2 - dx
                plan.slots.append(Slot(text, left, top, 2 * side - 8, face, "key", j, "center", ink=tone))


def _display(plan, rng, body, graphic):
    monitor = plan.layout == "monitor"
    plan.width, plan.height = (1280, 800) if monitor else (720, 880)
    plan.background = Image.new("L", (plan.width, plan.height), rng.randrange(32, 224))
    draw = ImageDraw.Draw(plan.background)
    paper, ink = rng.randint(196, 255), rng.randint(0, 80)
    if monitor:
        draw.rectangle((0, 0, 1280, 800), paper)
        draw.rectangle((0, 0, 1280, 50), max(145, paper - 40))
        for x in (30, 55, 80):
            draw.ellipse((x - 8, 17, x + 8, 33), rng.randint(36, 120))
    else:
        draw.rounded_rectangle((55, 10, 665, 870), 68, ink)
        draw.rectangle((55, 72, 665, 810), paper)
        for y in (10, 829):
            draw.rounded_rectangle((57, y, 663, y + 41), 16, rng.randint(65, 195))
    n = rng.randint(7, 18) if monitor else rng.randint(6, 12)
    fields = (
        rng.choice((("terminal", "code", "url", "terminal"), ("address", "price", "serial")))
        if monitor
        else ("serial", "price", "rating", "address")
    )
    step = (plan.height - 170) // n
    size = min(rng.randint(16, 40), step * 2 // 3)
    top = rng.choice((0, 0, 1, 2))
    for i in range(n):
        y = 82 + i * step
        icon = rng.random() < 0.32
        x = 95 + (step if icon else 0)
        if icon:
            graphic("icon", 86, y, _mark(rng, size, control=True))
        if i < top:
            draw.rectangle((x - 8, y - 5, plan.width - 86, y + size + 5), ink)
        kind = rng.choice(fields)
        text = identifier(rng, kind)
        if monitor and rng.random() < 0.55:
            text += "   " + identifier(rng, kind)
        face = Face(body, size, 400 if i else 700)
        plan.slots.append(Slot(text, x, y, plan.width - x - 100, face, kind, i, ink=paper if i < top else ink))


def scene(records, seed, layout, language, backdrop=None):
    rng = random.Random(seed)  # noqa: S311
    plan = Plan(1280, 1536, language, layout)
    fr = language == "fr"
    body, heavy, small = rng.choices(records, k=3)

    def label(text, x, y, width, size, kind="label", angle=0, mirror=False, parent=None, face=None):
        font = Face(face or body, size, rng.choice((400, 450, 600)))
        left, top = x - width // 2, y - size // 2
        slot = Slot(
            text, left, top, width, font, kind, len(plan.slots), "center", angle=angle, mirrored=mirror, region=parent
        )
        plan.slots.append(slot)

    def graphic(kind, x, y, bitmap, **info):
        box = [x, y, x + bitmap.width, y + bitmap.height]
        plan.graphics.append((bitmap, {"kind": kind, "source_box": box, **info}))
        return len(plan.graphics) - 1

    if layout in CAMERA_LAYOUTS or layout in {"signs", "panel"}:
        if layout == "signs":
            _signs(plan, rng, records, graphic, backdrop)
        elif layout == "panel":
            _panel(plan, rng, (body, heavy, small))
        else:
            sans = [r for r in records if "Sans" in r.family and "Italic" not in r.path.name] or records
            if layout in {"keyboard", "controls"}:
                _keys(plan, rng, rng.choice(sans), graphic, backdrop)
            else:
                mono = [r for r in records if "Mono" in r.family or r.family in {"Cousine", "Inconsolata"}]
                _display(plan, rng, rng.choice(mono or sans), graphic)
        return plan

    if layout in {"screen", "graphics", "equipment", "vehicle"}:
        plan.width, plan.height = 960, 540
        sans = [r for r in records if "Italic" not in r.path.name and "Serif" not in r.family] or records
        body = rng.choice(sans)
        if layout == "vehicle":
            # Bodywork, light clusters, grille, trim and a variable plate recess.
            shade = rng.randint(22, 225)
            plan.marks += [(0, 0, 960, 540, shade), (0, 410, 960, 540, rng.randrange(82))]
            for x in (0, 720):
                plan.marks.extend((x, y, x + 240, y + 8, rng.randrange(256)) for y in range(84, 190, 10))
            plan.marks.extend((0, y, 960, y + 4, rng.randrange(114)) for y in range(424, 523, 9))
            graphic("logo", 440, 76, _mark(rng, 80))
            two = rng.random() < 0.12
            width = rng.randint(200, 414) if two else rng.randint(170, 580)
            height = round(width / rng.uniform(1.95, 2.4) if two else width / rng.uniform(3.9, 5.1))
            x, y = rng.randint(392, 568), rng.randint(286, 301)
            left, top = x - width // 2, y - height // 2
            plan.marks.append((left - 12, top - 9, left + width + 12, top + height + 13, rng.randrange(74)))
            idx = graphic("plate", left, top, _plate_frame(rng, width, height))
            text = identifier(rng, "plate")
            rows = (
                (text[:3], text[3:]) if two else (rng.choice(("", " ", "-")).join((text[:2], text[2:-2], text[-2:])),)
            )
            pitch = height / len(rows)
            font = Face(body, round(pitch * 0.81), rng.choice((400, 500, 600, 700)), rng.random() * pitch * 0.09)
            for i, value in enumerate(rows):
                origin = left + width // 10, round(top + pitch * (i + 0.095))
                plan.slots.append(Slot(value, *origin, round(0.8 * width), font, "plate", i, "center", region=idx))
        elif layout == "equipment":
            plan.marks += [(0, 0, 960, 540, rng.randrange(150)), (42, 36, 918, 504, rng.randint(185, 255))]
            graphic("logo", 76, 64, _mark(rng, 80))
            brand = rng.choice(("AXIAL", "ORBIT", "VECTOR", "PULSE"))
            label(brand + " " + _token(rng, 4), 458, 104, 550, 48, "title")
            fields = (
                "S/N " + identifier(rng, "serial"),
                "MAC " + _mac(rng),
                ("Entrée" if fr else "Input") + f" {rng.choice((5, 12, 24, 48))} V DC  /  {rng.randint(1, 8)} A",
            )
            for i, text in enumerate(fields):
                label(text, 414, 206 + i * 71, 635, 35, "field")
            label(identifier(rng, "url"), 416, 450, 640, 23, "url")
            for y in (187, 289, 391):
                graphic("icon", 773, y, _mark(rng, 72))
        else:
            mono = rng.choice([f for f in records if "Mono" in f.family or f.family == "Inconsolata"] or sans)
            if rng.random() < 0.65:
                plan.marks += [(0, 0, 960, 86, 232), (0, 84, 960, 86, 134)]
            for x in range(40, 930, rng.randrange(82, 149)):
                side = rng.randint(22, 58)
                graphic("icon", x - side // 2, 43 - side // 2, _mark(rng, side))
            plot, style = _chart(rng)
            graphic("chart", 590, 142, plot.resize((332, 246)), style=style)
            if layout == "screen":
                for i in range(9):
                    kind = rng.choice(("serial", "terminal", "terminal", "url"))
                    text = identifier(rng, kind)
                    font = Face(mono, rng.randint(17, 26), 400)
                    plan.slots.append(Slot(text, 32, 111 + i * 46, 515, font, kind, i))
                label("Trafic" if fr else "Traffic", 756, 113, 320, 22, "caption")
                for j in range(5):
                    label(f"{8 + j}:00", 610 + j * 72, 408, 64, 15, "tick")
        return plan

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
        a = math.radians(angle)
        dx = -18 if mirror else 18
        for dy, text, width, size in rows:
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
            "Sortie Arrivée Fragile Dépôt Quai Contrôle Réserve Entrée Retours"
            if fr
            else "Dispatch Transfer Fragile Station Gate Inspection Storage Entrance Returns"
        ).split()
        cities = ["Nantes", "Québec", "Tours", "Bordeaux", "Lille", "Manchester", "York", "Leeds", "Dublin", "Oxford"]
        for i, (base, mirror) in enumerate(poses):
            row, col = divmod(i, 3)
            x, y = 234 + col * 406 + rng.randint(-16, 16), 391 + row * 426 + rng.randint(-16, 16)
            angle = round((base + rng.uniform(-36, 36)) % 360, 2) if rng.random() < 0.3 else base
            a = math.radians(angle)
            size = rng.randint(21, 43)
            face = rng.choice(records)
            name = names[i] if rng.random() < 0.65 else rng.choice(cities)
            token = _token(rng, rng.randint(5, 11))
            for offset, text, height in ((-23, name, size), (24, token, rng.randint(16, 31))):
                cx, cy = round(x - offset * math.sin(a)), round(y + offset * math.cos(a))
                label(text, cx, cy, 304, height, angle=angle, mirror=mirror, face=face)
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
    month = rng.choice(("Janvier", "Février", "Décembre") if fr else ("January", "February", "December"))
    label(month, 1153, 964, 329, 28, "axis", 90, parent=idx)
    unit = rng.choice((5, 10, 15, 20, 25, 50))
    for i in range(4):
        label(str((4 - i) * unit), 174, 786 + i * 90, 62, 27, "tick", parent=idx)
    days = ("Lun Mar Mer Jeu Ven Sam Dim" if fr else "Mon Tue Wed Thu Fri Sat Sun").split()
    for i, day in enumerate(days):
        label(day, 290 + i * 120, 1189, 107, 25, "tick", parent=idx)
    plan.marks.append((65, 1252, 1215, 1254, 136))
    plate(322, 1390, heavy)
    stamp = rng.choice(("Contrôle", "Réception", "Approuvé") if fr else ("Checked", "Received", "Approved"))
    label(stamp, 764, 1390, 300, 36, mirror=True)
    for x, symbol in zip((974, 1106), rng.sample(("up", "dry", "fragile"), 2), strict=True):
        graphic("icon", x, 1341, _icon(symbol), symbol=symbol)
    return plan
