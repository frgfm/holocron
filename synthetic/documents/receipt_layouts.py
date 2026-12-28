# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Reconstruct till slips from text-free rectangles and newly generated transactions."""

import json
import random
from operator import itemgetter
from statistics import median

import numpy as np
from PIL import Image, ImageChops

from .layout import Face, Plan, Slot, _amount, _token
from .receipts import _price, issue_date, merchant


def _layout(width, height, boxes):
    # Normalize camera resolution, ignoring speckles, signs and tall graphics.
    if not (width > 0 and 0.55 * width <= height <= 5 * width) or len(boxes) < 5:
        return None
    rects = np.asarray(boxes, dtype=np.float64)
    if rects.shape != (len(boxes), 4) or not np.isfinite(rects).all():
        raise ValueError("expected finite left, top, right, bottom coordinates")
    rects = rects.clip(0, [width, height, width, height])
    dx, dy = (rects[:, 2:] - rects[:, :2]).T
    keep = (dx >= 0.45 * dy) & (dy > height * 0.003) & (dy <= height * 0.127)
    if keep.sum() < 5:
        return None
    pitch = np.median(dy[keep])
    scale = min(2440 / height, np.clip(20 / pitch, 512 / width, 1152 / width))
    w, h = round(scale * width), round(scale * height)
    rects = rects[keep & (dy > max(7 / scale, pitch * 0.46)) & (dy < 2.8 * pitch)] * scale

    # Merge fragments within a field, keeping gaps between columns. Limit
    # glyph height by both adjacent baselines, including the paper edges.
    groups = []
    for left, top, right, bottom in sorted(rects, key=lambda a: a[1] + a[3]):
        mid = (top + bottom) / 2
        if not groups or mid - groups[-1][0][0] > 0.52 * pitch * scale:
            groups.append([])
        groups[-1].append((mid, bottom - top, round(left), round(right)))
    centers = [round(median(v[0] for v in group)) for group in groups]
    rows = []
    for i, group in enumerate(groups):
        y = centers[i]
        above = y - centers[i - 1] if i else 2 * y
        below = centers[i + 1] - y if i + 1 < len(groups) else 2 * (h - y)
        size = round(0.88 * min(round(median(v[1] for v in group)), above, below))
        if size < 8:
            continue
        cells = []
        for _, _, x, r in sorted(group, key=itemgetter(2)):
            if r - x < 0.63 * size:
                continue
            if cells and x - cells[-1][1] < 0.48 * size:
                cells[-1][1] = max(cells[-1][1], r)
            else:
                cells.append([x, r])
        if cells:
            rows.append((y, size, cells))
    return (w, h, rows) if len(rows) >= 5 else None


def load_layouts(path):
    """Read numeric profiles once.

    Returns:
        Usable sheets with vertically ordered rows and disjoint cell spans.

    Raises:
        ValueError: No sheet has enough text rows to place a transaction.
    """
    with path.open(encoding="utf-8") as file:
        layouts = [shape for row in map(json.loads, file) if (shape := _layout(**row))]
    if not layouts:
        raise ValueError("no usable receipt layouts with at least five rows")
    return layouts


def replay(records, seed, layout, language, shape):
    """Keep row and column geometry while replacing every printed value.

    Returns:
        A fresh receipt plan with a merchant, date, purchases and final amount.
    """
    rng = random.Random(seed)  # noqa: S311
    width, height, rows = shape
    plan = Plan(width, height, language, layout)
    fr, register = language == "fr", layout == "register"
    mono = [f for f in records if "Mono" in f.family or f.family in {"Cousine", "Inconsolata"}]
    face = rng.choice(mono if mono and rng.random() < 0.78 else records)
    headline = rng.choice(records)
    track, weight = rng.choice((0.0, 0.01, 0.04)), rng.choice((380, 400, 490, 540))
    n = len(rows)

    def span(i):
        return rows[i][2][-1][1] - rows[i][2][0][0]

    title = max(range(min(4, n // 4)), key=lambda i: min(span(i), 14 * rows[i][1]) * rows[i][1])
    date = max(
        range(title + 1, max(title + 2, min(n - 5, max(title + 3, n // 3)))),
        key=lambda i: span(i) / rows[i][1] - 0.1 * abs(i - n * 0.18),
    )
    # Prefer an amount column and a prominent total near the foot of the slip.
    prices = [i for i in range(date + 1, n - 1) if len(rows[i][2]) >= 2 and span(i) > 7 * rows[i][1]]
    if len(prices) < 3:
        prices = list(range(date + 1, n - 1))
    end = max(prices[len(prices) * 2 // 3 :], key=lambda i: rows[i][1] * (1 - 0.5 * abs(i / n - 0.8)))
    charges = prices[: prices.index(end)]
    footers = (
        "Merci de votre visite|Articles non remboursables|Conservez votre ticket|À bientôt|Service client|TVA incluse"
        if fr
        else "Thank you for shopping|Keep this receipt|Customer service|Visit again|Cardholder copy|Tax included"
    ).split("|")
    goods = (
        "Savon|Lait|Citron|Pâtes|Pain de mie|Jus de pomme|Eau minérale|Chocolat noir|Fromage frais|Yaourt vanille"
        if fr
        else "Tea|Rice|Soda|Eggs|Milk|Orange juice|Brown bread|Fresh produce|Ground coffee|Paper towels|Vanilla yogurt"
    ).split("|")
    separator = rng.choice((",", ".", " "))

    def amount(x):
        return f"{x:,}".replace(",", separator) if register else _amount(x, fr)

    def place(text, box, kind="body", align="left", bold=False):
        a, b = box
        style = Face(headline if kind == "company" else face, size, 700 if bold else weight, round(size * track, 1))
        plan.slots.append(Slot(text, a, y - size // 2, b - a, style, kind, y, align))

    total = due = 0
    for i, (y, size, cells) in enumerate(rows):
        left, right = cells[0][0], cells[-1][1]
        if i == title:
            store = min((merchant(rng, fr) for _ in range(5)), key=lambda t: abs(len(t) * size * 0.6 - span(i)))
            place(store, (left, right), "company", "center", True)
        elif i == date:
            stamp = issue_date(rng, fr)
            if span(i) > 18 * size:
                mark = left + span(i) // 4
                place("DATE", (left, mark))
                place(stamp, (mark, right), "date", "right")
            else:
                place(stamp, (left, right), "date")
        elif i in charges or i in {end, end + 1}:
            qty = rng.randint(1, 4)
            unit = rng.randint(1, 110) * 500 if register else _price(rng, 40, 2400)
            capacity = (cells[0][1] - left) / size
            item = rng.choice([s for s in goods if len(s) < capacity * 1.9] or goods[:3]).upper()
            if i == end:
                label, value = ("TOTAL TTC" if fr else "TOTAL"), due or total
            elif i > end:
                label, value = ("CARTE" if fr else "CARD"), due or total
            elif len(charges) > 3 and i == charges[-2]:
                label, value = ("SOUS-TOTAL" if fr else "SUBTOTAL"), total
            elif len(charges) > 3 and i == charges[-1]:
                value = ((total * 7 + 5000) // 10000) * 100 if register else (total * 7 + 50) // 100
                label, due = ("TVA 7%" if fr else "TAX 7%"), total + value
            else:
                label, value = item, qty * unit
                total += value
            stop = min(
                cells[-1][0] if len(cells) > 1 else right - 4 * size, right - round((4.7 if register else 3.65) * size)
            )
            stop = max(stop, left + round(2.5 * size))
            if span(i) < 6.5 * size:
                left = max(0, min(left, (width - 8 * size) // 2))
                right = min(width, max(right, left + 8 * size))
                stop = (right + left) // 2
            if len(cells) > 2 and label == item and cells[-2][1] + size * 0.2 <= stop:
                desc = max(range(len(cells) - 1), key=lambda j: cells[j][1] - cells[j][0])
                for j, box in enumerate(cells[:-1]):
                    place(label if j == desc else amount(unit) if box[1] - box[0] >= 3 * size else str(qty), box)
            else:
                place(label, (left, stop - size // 3), "label", bold=i == end)
            place(amount(value), (stop, right), "total" if i == end else "body", "right", i == end)
        else:
            for box in cells:
                count = max(1, round((box[1] - box[0]) / size * 1.6))
                if i < date:
                    text = (
                        rng.choice(("Tél." if fr else "TEL", "REF", "N°" if fr else "No.", "REG"))
                        + " "
                        + str(rng.randrange(10**11))
                    )
                    if i == title + 1:
                        text = str(rng.randint(1, 299)) + (" rue du Port" if fr else " Market Street")
                elif i > end:
                    j = i - end - 2
                    text = footers[j] if j < len(footers) else "Ref. " + _token(rng, 11)
                elif i == date + 1:
                    text = "Qté  Article    PU" if fr else "Qty  Item   Price"
                else:
                    text = rng.choice(goods).upper() + " " + _token(rng, 6)
                if len(text) > count + 3:
                    text = str(rng.randint(1, 8)) if count == 1 else _token(rng, min(12, count))
                place(text, box, align="center" if i < date or i > end else "left")
        if i and y - rows[i - 1][0] > 2.5 * max(size, rows[i - 1][1]) and rng.random() < 0.45:
            mid = (y + rows[i - 1][0]) // 2
            plan.marks.append((left, mid, right, mid + 1, rng.randint(64, 160)))
    return plan


def shade(pic, shape, seed):
    """Synthesize uneven lighting on a slip.

    Returns:
        A grayscale image with optional table texture outside the paper.
    """
    rng = np.random.default_rng(seed)
    w, h, rows = shape
    grid = rng.integers(128, 256, (rng.integers(2, 5), rng.integers(2, 6)), dtype="u1")
    light = Image.fromarray(grid).resize((w, h), Image.Resampling.BICUBIC)
    if rng.random() < 0.77:
        x = min(b[0] for _, _, cells in rows for b in cells)
        end = max(b[1] for _, _, cells in rows for b in cells)
        pad = int(w * rng.uniform(0.016, 0.09))
        area = (
            max(0, x - pad),
            max(0, rows[0][0] - 2 * pad - rows[0][1]),
            min(w, end + pad),
            min(h, rows[-1][0] + 2 * pad + rows[-1][1]),
        )
        back = Image.fromarray(rng.integers(30, 200, (7, 9), dtype="u1")).resize((w, h), Image.Resampling.BILINEAR)
        back.paste(light.crop(area), area)
        light = back
    return ImageChops.multiply(pic, light)
