# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Seeded page composition. Coordinates are in the clean page's pixel space."""

import random
import string
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate

from PIL import Image, ImageFont

from references.classification._fonts import FontRecord

LAYOUTS = ("invoice", "statement", "catalog", "directory", "newspaper", "paper", "contract")
TYPE_FONTS = {"Courier Prime", "Cutive Mono", "Tinos"}
PRINT_LAYOUTS = (*LAYOUTS, "columns", "ledger", "form")
SCENES = ("labels", "dispatch", "margin", "plates", "screen", "graphics", "equipment", "vehicle", "signs", "panel")
CAMERA_LAYOUTS = ("keyboard", "controls", "monitor", "package")
SCENES += CAMERA_LAYOUTS
ALL_LAYOUTS = (*PRINT_LAYOUTS, *SCENES, "receipt", "register")


@dataclass(frozen=True)
class Face:
    record: FontRecord
    size: int
    weight: int
    tracking: float = 0


@lru_cache(maxsize=16)
def font(face):
    # Never mutate a cached font shared with a different variation or the old renderer.
    result = ImageFont.truetype(str(face.record.path), face.size, layout_engine=ImageFont.Layout.BASIC)
    try:
        axes = result.get_variation_axes()
    except OSError:
        return result
    values = [
        min(a["maximum"], max(a["minimum"], face.weight)) if a["name"] == b"Weight" else a["default"] for a in axes
    ]
    result.set_variation_by_axes(values)
    return result


@dataclass(frozen=True)
class Slot:
    text: str
    x: int
    y: int
    width: int
    face: Face
    kind: str
    block: int
    align: str = "left"
    row: int = -1
    column: int = -1
    colspan: int = 1
    cell_box: tuple[int, int, int, int] | None = None
    angle: float = 0
    mirrored: bool = False
    region: int | None = None
    ink: int = 0


@dataclass
class Plan:
    width: int
    height: int
    language: str
    layout: str
    slots: list[Slot] = field(default_factory=list)
    # Filled rectangles (left, top, right, bottom, grayscale) behind the text.
    marks: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    graphics: list[tuple[Image.Image, dict]] = field(default_factory=list)
    background: Image.Image | None = None


def _token(rng, length):
    return "".join(rng.choices(string.ascii_uppercase + string.digits, k=length))


def _amount(cents, fr):
    whole, part = divmod(abs(cents), 100)
    number = f"{whole:,}.{part:02d}"
    if fr:
        number = number.replace(",", " ").replace(".", ",")
    return ("-" if cents < 0 else "") + number


def _paragraph(rng, fr):
    city = rng.choice(("Nîmes", "Québec", "Rouen", "Cork", "Bristol", "Zürich", "Dundee", "London", "Oxford", "Bruges"))
    year = rng.randint(1984, 2026)
    count = rng.randint(25, 9650)
    ratio = rng.randint(2, 98)
    code = _token(rng, 4)
    if fr:
        unit = rng.choice((
            "capteurs",
            "dossiers",
            "relevés",
            "ouvrages",
            "échantillons",
            "registres",
            "essais",
            "sites",
        ))
        subject = rng.choice((
            "Le comité",
            "Le laboratoire",
            "Le musée",
            "Le personnel",
            "Le service régional",
            "Le réseau",
        ))
        return rng.choice((
            f"En {year}, le centre de {city} a réuni {count} {unit}. {subject} en a vérifié {ratio} % au printemps.",
            f"{subject} publie un bilan détaillé de la série {code}. Les chiffres de {city} couvrent la période de mai à août {year}.",
            f"Sur les {count} {unit} de {city}, {ratio} % figurent dans le rapport de {year}. Les autres sont en cours de révision.",
            f"La mise à jour de la base {code} concerne {count} {unit}. {subject} a reçu la première version en février {year}.",
            f"À {city}, les premières études ont débuté en {year}. « Les résultats devront être confirmés », précise la note {code}.",
        ))
    unit = rng.choice(("sensors", "records", "reports", "sites", "samples", "volumes", "trials", "projects"))
    subject = rng.choice((
        "The board",
        "The laboratory",
        "The council",
        "The research team",
        "The museum",
        "The local office",
    ))
    return rng.choice((
        f"In {year} the team in {city} collected {count} {unit}. {subject} checked {ratio}% of them in June.",
        f"{subject} published detailed results for series {code}. The figures for {city} cover May through August {year}.",
        f"Of the {count} {unit} in {city}, {ratio}% appear in the {year} report. The others are still under review.",
        f"The update to file {code} covers {count} {unit}. {subject} received the first version in February {year}.",
        f"Work began in {city} in {year}. According to note {code}, the next phase depends on independent confirmation.",
    ))


@lru_cache(maxsize=2048)
def _width(face, word):
    return font(face).getlength(word)


def _wrap(text, face, width):
    # Keep wrapping independent of the rasterizer. The final image uses measured ink widths.
    line = ""
    length = 0
    space = _width(face, " ") + face.tracking
    for word in text.split():
        span = _width(face, word) + len(word) * face.tracking
        if line and length + span > width * 0.97:
            yield line
            line = ""
            length = 0
        line = f"{line} {word}" if line else word
        length += span + space
    if line:
        yield line


class _Composer:
    def __init__(self, records, rng, plan):
        self.rng, self.plan = rng, plan
        self.fr = plan.language == "fr"
        families = {}
        for record in records:
            families.setdefault(record.family, []).append(record)

        def pick():
            return rng.choice(rng.choice(list(families.values())))

        dense = plan.layout in {"statement", "catalog", "directory", "newspaper", "columns"}
        size = rng.randint(14, 21) if dense else rng.randint(19, 30)
        if plan.layout == "ledger":
            size = rng.randint(10, 16)
        if plan.layout == "form":
            size = rng.randint(21, 34)
            typed = [f for f in records if f.family in TYPE_FONTS]
            body = rng.choice(typed) if typed and rng.random() < 0.7 else pick()
        else:
            body = pick()
        self.body = Face(body, size, rng.choice((350, 400, 400, 450, 500)), rng.choice((0, 0, 0, 0, 0.5)))
        self.small = Face(pick(), max(12, round(0.8 * size)), 400)
        self.heading = Face(pick(), round(1.25 * size), rng.choice((550, 650, 750)), rng.choice((0, 0.5, 1)))
        self.title = Face(self.heading.record, rng.randint(38, 54), 700)
        self.margin = rng.randint(50, 96)
        self.width = plan.width - 2 * self.margin
        self.leading = round(size * rng.uniform(1.4, 1.67))
        self.bottom = plan.height - self.margin - 44
        self.block = 0

    def put(self, text, x, y, width, face, kind="paragraph", align="left", **cell):
        self.plan.slots.append(Slot(text, x, y, width, face, kind, self.block, align, **cell))

    def mark(self, x, y, w, h, gray):
        self.plan.marks.append((x, y, x + w, y + h, gray))

    def form(self, y):
        rng = self.rng
        labels = (
            "Demande Service Date Quantité Référence Responsable Destination Adresse Société Identification"
            if self.fr
            else "Request Department Date Quantity Reference Contact Destination Address Company Authorization"
        ).split()
        size = self.body.size
        while y + 3 * self.leading <= self.bottom:
            self.block += 1
            if rng.random() < 0.26:
                body = _paragraph(rng, self.fr)
                for text in _wrap(body.upper() if rng.random() < 0.25 else body, self.body, self.width):
                    if y + self.leading > self.bottom:
                        return
                    self.put(text, self.margin, y, self.width, self.body)
                    y += self.leading
                continue
            count = rng.choice((1, 2, 2, 3))
            span = self.width // count
            for col in range(count):
                x = self.margin + col * span
                if rng.random() < 0.33:
                    side = size * 3 // 4
                    self.mark(x, y, side, side, 30)
                    self.mark(x + 2, y + 2, side - 4, side - 4, rng.choice((40, 255, 255)))
                    x += size
                key = rng.choice(labels) + rng.choice(("", ":", " #"))
                if rng.random() < 0.5:
                    key = key.upper()
                self.put(key, x, y, span // 3, self.small, "label")
                x += span // 3 + size // 2
                width = self.margin + (col + 1) * span - x - size
                if rng.random() < 0.82:
                    self.mark(x, y + size + rng.randint(-4, 6), width, rng.randint(1, 4), rng.randrange(120))
                if rng.random() < 0.86:
                    n = max(4, int(width / (0.62 * size)))
                    text = rng.choice((
                        _token(rng, min(n, 12)),
                        str(rng.randrange(10 ** min(n, 8))),
                        next(_wrap(_paragraph(rng, self.fr), self.body, width)),
                        rng.choice(labels),
                    ))
                    self.put(text.upper() if rng.random() < 0.4 else text, x, y, width, self.body, "value")
            y += rng.randint(self.leading, self.leading * 2)

    def compose(self):
        layout = self.plan.layout
        rng = self.rng
        title = {
            "invoice": ("Facture", "Invoice"),
            "statement": ("Relevé de compte", "Account statement"),
            "catalog": ("Catalogue technique", "Parts catalogue"),
            "directory": ("Annuaire régional", "Regional directory"),
            "newspaper": ("Le Courrier du matin", "The Morning Gazette"),
            "columns": ("Bulletin des séances", "Record of proceedings"),
            "ledger": ("Effectifs par service", "Staffing by department"),
            "form": ("Fiche de demande", "Application form"),
            "paper": ("Analyse des variations saisonnières", "Analysis of seasonal variations"),
            "contract": ("Convention de services", "Service agreement"),
        }[layout][0 if self.fr else 1]
        date = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1990, 2026)}"
        x, w = self.margin, self.width
        y = self.margin
        self.put(
            rng.choice(("ATLAS", "MERIDIAN", "NORD & SUD", "ORBITAL", "POLARIS")) + "   /   " + _token(rng, 8),
            x,
            y,
            w * 2 // 3,
            self.small,
            "running_head",
        )
        self.put(date, x + w * 2 // 3, y, w // 3, self.small, "running_head", "right")
        y += self.small.size * 2
        self.mark(x, y, w, 3, 36)
        y += 16
        self.block += 1
        self.put(title, x, y, w, self.title, "title", "center" if layout in {"paper", "newspaper"} else "left")
        y += round(1.42 * self.title.size)
        if layout == "form":
            self.form(y)
        elif layout == "directory":
            self.directory(y)
        elif layout in {"statement", "catalog", "invoice", "ledger"}:
            self.table(y)
        elif layout == "columns":
            self.columns(y)
        else:
            self.article(y)
        self.block += 1
        self.mark(x, self.bottom + 12, w, 1, 100)
        self.put(
            f"Page {rng.randint(1, 95)}", x, self.bottom + 25, w, self.small, "footer", rng.choice(("center", "right"))
        )

    def columns(self, y):
        # Align baselines across columns to mimic table rows.
        rng = self.rng
        count = rng.randint(2, 8)
        gap = round(self.body.size * rng.uniform(0.55, 1.65))
        width = (self.width + gap) // count - gap
        step = round(self.body.size * rng.uniform(1.2, 1.5))
        ruled = rng.random() < 0.7
        for col in range(count):
            x = self.margin + col * (width + gap)
            if col and ruled:
                self.mark(x - gap // 2, y, rng.choice((1, 1, 2)), self.bottom - y, rng.randint(5, 170))
            top = y
            while top + 3 * step < self.bottom:
                self.block += 1
                text = " ".join(_paragraph(rng, self.fr) for _ in range(rng.randint(1, 4)))
                for line in _wrap(text, self.body, width):
                    if top + step > self.bottom:
                        break
                    self.put(line, x, top, width, self.body, column=col)
                    top += step
                top += rng.choice((0, 0, step // 2))

    def directory(self, y):
        rng = self.rng
        count = rng.choice((2, 3))
        gutter = rng.randint(24, 58)
        width = (self.width - (count - 1) * gutter) // count
        # A vertical reading order with rows that deliberately align across columns.
        entries = sorted({
            f"{rng.choice(('Le', 'Al', 'Ber', 'Du', 'Per', 'Sa', 'Lo', 'Ca', 'Hen', 'Ma', 'Cl', 'Mi', 'Ro', 'Va'))}"
            f"{rng.choice(('mar', 'lin', 'vin', 'mont', 'ran', 'ville', 'ton', 'sel', 'lay', 'van', 'ney', 'fort', 'tin', 'tier'))}"
            f", {rng.choice(string.ascii_uppercase)}."
            for _ in range(900)
        })
        pos = 0
        for col in range(count):
            self.block += 1
            x = self.margin + col * (width + gutter)
            if col:
                self.mark(x - gutter // 2, y, 1, self.bottom - y, 132)
            top = y
            while top + self.leading <= self.bottom and pos < len(entries):
                name = entries[pos]
                suffix = f"{rng.randint(1, 99):02d} {rng.randint(1, 99):02d} {rng.randint(1, 99):02d}"
                joiner = rng.choice(("    ", "  ·  ", " ... "))
                self.put(name + joiner + suffix, x, top, width, self.body, "index_entry")
                pos += 1
                top += self.leading

    def table(self, y):
        rng = self.rng
        fr = self.fr
        kind = self.plan.layout
        invoice = kind == "invoice"
        statement = kind == "statement"
        ledger = kind == "ledger"
        x, w = self.margin, self.width
        self.block += 1
        ref = _token(rng, 3) + "-" + _token(rng, 9)
        self.put(("Référence " if fr else "Reference ") + ref, x, y, w, self.heading, "heading")
        y += self.heading.size * 2
        if invoice:
            company = rng.choice(("Éditions du Lac", "Red Oak Ltd", "Atelier Cœur", "Office Supplies", "Quai 24"))
            self.put(("Client  " if fr else "Customer  ") + company, x, y, w, self.body, "field")
            y += self.leading
            self.put(
                f"{rng.randint(1, 740)} {rng.choice(('rue du Moulin', 'Market Street', 'place des Arts', 'Station Road'))}, {rng.randint(10000, 99999)}",
                x,
                y,
                w,
                self.body,
                "field",
            )
            y += self.leading * 2
        if ledger:
            years = rng.randint(2, 7)
            titles = ("Service" if fr else "Department", *(str(2025 - i) for i in range(years)))
            widths = [0.35] + [0.65 / years] * years
        elif statement:
            titles = (
                ("Date", "Opération", "Débit", "Crédit", "Solde")
                if fr
                else ("Date", "Description", "Debit", "Credit", "Balance")
            )
            widths = [0.14, 0.36, 0.15, 0.15, 0.2]
        elif invoice:
            titles = (
                ("Réf.", "Désignation", "Qté", "Prix HT", "Total HT")
                if fr
                else ("Code", "Item", "Qty", "Unit price", "Amount")
            )
            widths = [0.17, 0.32, 0.09, 0.19, 0.23]
        else:
            titles = (
                ("Code", "Pièce", "Série", "Type", "Poids", "Prix")
                if fr
                else ("Code", "Component", "Series", "Type", "Weight", "Price")
            )
            widths = [0.19, 0.25, 0.13, 0.13, 0.15, 0.15]
        edges = [x] + [x + round(w * part) for part in accumulate(widths)]
        step = round(self.body.size * rng.uniform(1.65, 2.1))
        ruled = rng.choice(("grid", "banded", "open"))
        balance = rng.randint(45000, 700000)
        total = 0
        currency = "EUR" if fr else "GBP"
        self.block += 1
        top = y
        grouped = not invoice and not ledger and rng.random() < 0.65
        stroke = rng.choice((1, 2, 3)) if ledger else 1
        if grouped:
            headings = (
                ("Opérations", "Montants")
                if statement and fr
                else ("Entries", "Amounts")
                if statement
                else (("Identification", "Spécifications") if fr else ("Identification", "Specifications"))
            )
            self.mark(x, y, w, step, 218)
            for col, span, text in ((0, 2, headings[0]), (2, len(widths) - 2, headings[1])):
                self.put(
                    text,
                    edges[col] + 8,
                    y + round((step - self.body.size) / 2),
                    edges[col + span] - edges[col] - 16,
                    self.body,
                    "table_header",
                    "center",
                    row=0,
                    column=col,
                    colspan=span,
                    cell_box=(edges[col], y, edges[col + span], y + step),
                )
            y += step
            top = y
        count = min(
            (self.bottom - y - (6 * self.heading.size if invoice else 0)) // step - 1,
            rng.randint(5, 15) if invoice else 70,
        )
        for row in range(count + 1):
            if row == 0:
                values = titles
            elif ledger:
                unit = rng.choice(
                    ("Ventes", "Gestion", "Achats", "Support") if fr else ("Sales", "Finance", "IT", "Services")
                )
                limit = rng.choice((9, 15, 99, 9000))
                values = (f"{row}. {unit} {_token(rng, 3)}", *(str(rng.randint(0, limit)) for _ in range(years)))
            elif statement:
                amount = rng.randint(500, 350000) * rng.choice((1, -1))
                balance += amount
                label = (
                    ("Dépôt" if fr else "Deposit")
                    if amount > 0
                    else rng.choice(("Virement", "Retrait", "Frais") if fr else ("Transfer", "Payment", "Fees"))
                )
                values = (
                    f"{1 + (row - 1) * 27 // count:02d}/05",
                    label + " " + _token(rng, 8),
                    _amount(-amount, fr) if amount < 0 else "—",
                    _amount(amount, fr) if amount > 0 else "—",
                    _amount(balance, fr),
                )
            else:
                item = rng.choice(
                    ("Câble", "Écrou", "Capteur", "Clé", "Boîtier", "Réducteur", "Filtre", "Vis")
                    if fr
                    else ("Adapter", "Sensor", "Cable", "Key", "Case", "Coupling", "Filter", "Bolt")
                )
                price = rng.randint(125, 34000)
                qty = rng.randint(1, 99)
                total += qty * price
                values = (
                    (
                        _token(rng, 6),
                        item + " " + str(rng.randint(10, 999)),
                        str(qty),
                        _amount(price, fr),
                        _amount(qty * price, fr),
                    )
                    if invoice
                    else (
                        _token(rng, 3) + "-" + _token(rng, 5),
                        item + " " + rng.choice(("12 V", "M8", "33 mm", "8.5 A")),
                        _token(rng, 5),
                        rng.choice(("IP65", "A-1", "12/B", "V2.0", "M3x4")),
                        f"{qty * 10} g",
                        _amount(price, fr),
                    )
                )
            if row == 0 or (row % 2 == 0 and ruled == "banded"):
                self.mark(x, y, w, step, 199 if row == 0 else 233)
            if row == 0 or ruled == "grid":
                self.mark(x, y, w, stroke, 102)
            for column, value in enumerate(values):
                align = "right" if column >= 2 else "left"
                face = Face(self.body.record, self.body.size, 700) if row == 0 else self.body
                self.put(
                    value,
                    edges[column] + 8,
                    y + round((step - face.size) / 2),
                    edges[column + 1] - edges[column] - 16,
                    face,
                    "table_header" if row == 0 else "cell",
                    align,
                    row=row + int(grouped),
                    column=column,
                    cell_box=(edges[column], y, edges[column + 1], y + step),
                )
            y += step
        if ruled == "grid":
            for edge in edges:
                self.mark(edge, top, stroke, y - top, 126)
        self.mark(x, y, w, 2, 65)
        if invoice:
            caption = ("Total à régler" if fr else "Amount due") + "   " + _amount(total, fr) + " " + currency
            self.put(caption, x, y + 14, w, self.heading, "total", "right")
            y += self.heading.size * 3
            self.block += 1
            self.put(
                ("Paiement sous 30 jours" if fr else "Payment due within 30 days") + "   /   " + ref,
                x,
                y,
                w,
                self.small,
                "field",
            )

    def article(self, y):
        rng = self.rng
        contract = self.plan.layout == "contract"
        paper = self.plan.layout == "paper"
        cols = 1 if contract else 2 if paper else rng.choice((2, 3))
        if paper:
            self.block += 1
            self.put(
                "M. Laurent, C. Martin, A. Dupont — " + _token(rng, 6),
                self.margin,
                y,
                self.width,
                self.body,
                "author",
                "center",
            )
            y += self.leading * 2
        gap = rng.randint(26, 60)
        width = (self.width - gap * (cols - 1)) // cols
        for col in range(cols):
            x = self.margin + col * (width + gap)
            top = y
            if col and rng.random() < 0.5:
                self.mark(x - gap // 2, top, 1, self.bottom - top, 150)
            section = 0
            previous = ""
            while top + 5 * self.leading < self.bottom:
                section += 1
                self.block += 1
                if section == 1 and col == cols - 1 and not contract:
                    h = self.leading * 4
                    self.mark(x, top, width, h, 235)
                    for i in range(10):
                        bar = rng.randint(h // 5, h - 10)
                        self.mark(x + (i * 2 + 1) * width // 21, top + h - bar, width // 21, bar, rng.randint(50, 156))
                    top += h + 6
                    caption = "Fig. 1  Évolution annuelle" if self.fr else "Fig. 1  Annual trend"
                    self.put(caption, x, top, width, self.small, "caption")
                    top += self.leading * 2
                headings = (
                    (
                        "Résultats",
                        "Origines",
                        "Perspectives",
                        "Évaluation",
                        "Méthode",
                        "Synthèse",
                        "Données",
                        "Contexte",
                    )
                    if self.fr
                    else ("Findings", "Background", "Outlook", "Assessment", "Method", "Summary", "Data", "Context")
                )
                if self.plan.layout == "newspaper":
                    headings = (
                        (
                            "Économie locale",
                            "Transports",
                            "Arts et culture",
                            "Le climat",
                            "Vie de quartier",
                            "Éducation",
                            "La région en bref",
                        )
                        if self.fr
                        else (
                            "Local economy",
                            "Transport",
                            "Arts and culture",
                            "Climate",
                            "In the community",
                            "Education",
                            "Regional news",
                        )
                    )
                heading = rng.choice([s for s in headings if s != previous])
                previous = heading
                if contract:
                    heading = f"{section}. " + rng.choice(
                        ("Objet", "Durée", "Paiement", "Données", "Conformité")
                        if self.fr
                        else ("Scope", "Duration", "Payment", "Data", "Compliance")
                    )
                # Only place a heading if its first paragraph also fits.
                section_start = len(self.plan.slots)
                self.put(heading, x, top, width, self.heading, "heading")
                top += self.heading.size * 2
                for _ in range(rng.randint(1, 3)):
                    self.block += 1
                    text = _paragraph(rng, self.fr)
                    if contract:
                        days = rng.randint(2, 90)
                        text = (
                            f"Le titulaire transmet le dossier {_token(rng, 7)} sous {days} jours. "
                            if self.fr
                            else f"The supplier shall submit file {_token(rng, 7)} within {days} days. "
                        ) + text
                    lines = list(_wrap(text, self.body, width))
                    if top + len(lines) * self.leading > self.bottom:
                        if len(self.plan.slots) == section_start + 1:
                            self.plan.slots.pop()
                        break
                    for line in lines:
                        self.put(line, x, top, width, self.body)
                        top += self.leading
                    top += self.leading // 2
                else:
                    continue
                break


def compose(records, seed, layout, language):
    if not records or layout not in PRINT_LAYOUTS or language not in {"en", "fr"}:
        raise ValueError("expected fonts, an en/fr language and a known layout")
    rng = random.Random(seed)  # noqa: S311
    width = rng.choice((1248, 1344, 1504, 1632))
    height = round(width * rng.uniform(1.27, 1.54) / 8) * 8
    plan = Plan(width, height, language, layout)
    _Composer(records, rng, plan).compose()
    return plan
