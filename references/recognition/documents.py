# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Synthetic printed English and French documents."""

import random
import string
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ALPHABET = string.digits + string.ascii_uppercase + string.ascii_lowercase + " .,;:!?-+/=()@%$#'\"_&"

DOCUMENT_ALPHABET = ALPHABET + "éèêëàâäîïôöùûüçÿœæÉÈÊËÀÂÄÎÏÔÖÙÛÜÇŸŒÆ«»’–—°€…“”·[]*<>|£"  # noqa: RUF001

ROLES = ("title", "body", "cell", "footer")
LAYOUTS = ("report", "columns", "invoice", "journal")


@dataclass(frozen=True)
class Line:
    text: str
    box: tuple[int, int, int, int]
    role: str
    row: int = -1
    column: int = -1


@dataclass
class Document:
    image: Image.Image
    lines: list[Line]
    language: str
    layout: str
    quads: list | None = None
    renderer: str | None = None


def sentence(rng, language):
    number = rng.randint(2, 999)
    if language == "fr":
        subject = rng.choice((
            "Le musée",
            "L’équipe",  # noqa: RUF001
            "La société",
            "Le réseau",
            "L’atelier",  # noqa: RUF001
            "L'agence",
            "L’université",  # noqa: RUF001
        ))
        verb = rng.choice(("prépare", "a reçu", "vérifie", "a livré", "présente", "réunit", "prévoit", "étudie"))
        obj = rng.choice((
            "pièces détachées",
            "dossiers",
            "plans détaillés",
            "œuvres",
            "boîtes",
            "projets",
            "véhicules",
        ))
        place = rng.choice(("à Lyon", "à Paris", "en Île-de-France", "à Orléans", "à Saint-Étienne", "à Nîmes"))
        date = rng.choice(("ce mois-ci", "en été", "en février", "cette année", "en août", "avant Noël"))
    else:
        subject = rng.choice(("The museum", "Our team", "The agency", "The company", "The university", "A local shop"))
        verb = rng.choice(("sent", "ordered", "received", "delivered", "will inspect", "expects", "reviewed"))
        obj = rng.choice(("documents", "reports", "new vehicles", "designs", "packages", "proposals", "books", "plans"))
        place = rng.choice(("in Oxford", "in Leeds", "in York", "in London", "in Belfast", "in Glasgow"))
        date = rng.choice(("this month", "in May", "on Monday", "this week", "by the end of June", "in September"))
    return f"{subject} {verb} {number} {obj} {place} {date}."


def _degrade(image, rng):
    # Apply acquisition artifacts to the entire page, including its margins and rules.
    if rng.random() < 0.6:
        width, height = image.size
        scale = rng.uniform(0.54, 0.92)
        image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS).resize(
            image.size, Image.Resampling.BICUBIC
        )
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.15, 0.85)))
    pixels = np.asarray(image, dtype=np.float32)
    pixels = 255 - (255 - pixels) * rng.uniform(0.62, 1)
    pixels -= np.linspace(rng.uniform(0, 25), rng.uniform(0, 25), image.width)
    pixels += np.random.default_rng(rng.getrandbits(32)).standard_normal(pixels.shape, dtype=np.float32) * rng.uniform(
        1, 7
    )
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def render_document(records, seed, *, language=None, layout=None, degrade=True):
    from references.classification._fonts import load_font  # noqa: PLC0415

    rng = random.Random(seed)  # noqa: S311
    language = language or rng.choice(("fr", "en"))
    layout = layout or rng.choice(LAYOUTS)
    if language not in {"fr", "en"} or layout not in LAYOUTS or not records:
        raise ValueError("specify en or fr, a supported document layout and at least one font")
    french = language == "fr"
    width, height = rng.choice(((1280, 1664), (1440, 1920), (1344, 1792)))
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    margin = rng.randint(58, 112)
    right = width - margin
    size = rng.randint(22, 32)
    leading = round(size * rng.uniform(1.25, 1.65))
    font = load_font(str(rng.choice(records).path), size)
    title_font = load_font(str(rng.choice(records).path), round(size * 1.65))
    lines = []

    def put(text, x, y, role="body", face=font, row=-1, column=-1):
        # The ink rectangle is the training target, independently of neighboring text.
        mask, offset = face.getmask2(text, mode="L", anchor="lt")
        left, top, end, bottom = mask.getbbox()
        x0, y0 = x + offset[0], y + offset[1]
        box = (x0 + left, y0 + top, x0 + end, y0 + bottom)
        if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
            raise ValueError("page overflow")
        draw.text((x, y), text, font=face, anchor="lt", fill=0)
        lines.append(Line(text, box, role, row, column))

    code = f"{rng.choice(('AB', 'OC', 'TV', 'MZ', 'RP'))}-{rng.randint(1000, 99999)}"
    title = (
        rng.choice(("Bilan annuel", "Étude de marché", "Rapport d’activité"))  # noqa: RUF001
        if french
        else rng.choice(("Annual review", "Quarterly report", "Project summary"))
    )
    if layout == "invoice":
        title = "Facture" if french else "Invoice"
    title = f"{title} — {code}"
    x = margin if rng.random() < 0.6 else round((width - title_font.getlength(title)) / 2)
    put(title, x, margin, "title", title_font)
    start = margin + 3 * size
    if rng.random() < 0.6:
        draw.line((margin, start - size // 2, right, start - size // 2), fill=130, width=2)
    table = layout in {"journal", "invoice"}
    ncols = 2 if layout in {"columns", "journal"} else 1
    gap = rng.randint(45, 93)
    column_width = (right - margin - (ncols - 1) * gap) // ncols
    end = height - margin - 2 * leading
    if table:
        end = (
            round(height * rng.uniform(0.28, 0.43)) if layout == "invoice" else round(height * rng.uniform(0.47, 0.60))
        )
    for col in range(ncols):
        x = margin + col * (column_width + gap)
        y = start
        while y + leading < end:
            words = " ".join(sentence(rng, language) for _ in range(rng.randint(2, 5))).split()
            text = ""
            for word in words:
                candidate = f"{text} {word}" if text else word
                if font.getlength(candidate) > column_width:
                    put(text, x, y)
                    y += leading
                    text = word
                    if y + leading >= end:
                        break
                else:
                    text = candidate
            if text and y + leading < end:
                put(text, x, y)
                y += leading
            y += leading // 2

    if table:
        y = end + leading
        headers = ("Article", "Quantité", "Prix", "Total") if french else ("Item", "Quantity", "Price", "Total")
        products = (
            ("Câble", "Filtre", "Clé", "Boîtier", "Pièce") if french else ("Cable", "Filter", "Key", "Case", "Part")
        )
        compact = rng.random() < 0.4
        fractions = (0, rng.uniform(0.36, 0.45), 0.7, 1) if compact else (0, rng.uniform(0.32, 0.39), 0.60, 0.79, 1)
        borders = [margin + round(f * (right - margin)) for f in fractions]
        step = round(size * rng.uniform(1.6, 2.15))
        count = min((height - margin - leading - y) // step, rng.randint(5, 12))
        if rng.random() < 0.6:
            for border in borders:
                draw.line((border, y - 10, border, y + count * step - 10), fill=145, width=2)
        for row in range(count):
            if row:
                qty, price = rng.randint(1, 99), rng.randint(10, 999)
                currency = "€" if french else "£"
                item = f"{rng.choice(products)} {rng.randint(101, 9999)}"
                values = (item, str(qty), f"{price} {currency}", f"{qty * price} {currency}")
            else:
                values = headers
            draw.line((margin, y - 10, right, y - 10), fill=160)
            if compact:
                values = (*values[:2], values[-1])
            for column, text in enumerate(values):
                put(text, borders[column] + 12, y, "cell", font, row, column)
            y += step
    put(
        f"Page {rng.randint(1, 99)}",
        margin,
        height - margin,
        "footer",
        load_font(str(rng.choice(records).path), size - 4),
    )
    if degrade:
        image = _degrade(image, random.Random(seed + 13_071))  # noqa: S311
    return Document(image, lines, language, layout)


def crop_line(image, box):
    # Detector offsets are estimates. Allow space for ascenders and accents without
    # crossing the horizontal rules of neighboring rows.
    x0, y0, x1, y1 = box
    margin = max(2, round((y1 - y0) * 0.18))
    return image.crop((
        max(0, x0 - margin),
        max(0, y0 - margin),
        min(image.width, x1 + margin),
        min(image.height, y1 + margin),
    ))
