# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Synthetic till receipts and thermal printer effects."""

import random
import string
from datetime import date, timedelta

import numpy as np
from PIL import Image

from .layout import Face, Plan, Slot, _amount, _contact, _token

_STORES = (
    "MARKET MART SUPPLIES ENTERPRISE TRADING CAFE GROCERY FOODS BAKERY RESTAURANT EXPRESS",
    "MARCHÉ ÉPICERIE COMPTOIR MAISON BOULANGERIE CAFÉ RESTAURANT HALLES",
)
_LABELS = ("SUBTOTAL", "TOTAL", "Tax", "TVA", "TOTAL TTC", "CASH", "VISA", "Amount due", "Total", "NET", "CHANGE")


def merchant(rng, fr):
    def name():
        return "".join(rng.choice("BCDFGHJKLMNPRSTVWZ") + rng.choice("AAEIOUY") for _ in range(rng.randint(1, 4)))

    if rng.random() < 0.3:
        company = rng.choice(("CAFÉ", "MARCHÉ", "ÉPICERIE", "MAISON") if fr else ("BAKERY", "CAFE", "MARKET", "GROCER"))
        brand = rng.choice(
            ("DU PORT", "DES LILAS", "DU MIDI", "LE BELVÉDÈRE")
            if fr
            else ("HILL & DALE", "WILLOW", "CLOVER", "GREY FOX")
        )
        words = [company, brand] if fr else [brand, company]
        if rng.random() < 0.4:
            words.append(name())
        return " ".join(words)
    company = rng.choice(_STORES[fr].split())
    words = [name(), company]
    if fr or rng.random() < 0.4:
        words.reverse()
    if rng.random() < 0.45:
        words.insert(1, rng.choice((name(), "&", "DE" if fr else "AND")))
    if rng.random() < 0.32:
        words.append(f"({rng.choice((name(), 'M', 'HQ', str(rng.randint(1, 99))))})")
    if rng.random() < 0.6:
        words.append(
            rng.choice(("SAS", "SARL", "S.A.", "EURL") if fr else ("LTD", "INC.", "SDN BHD", "SDN. BHD.", "LLC", "CO."))
        )
    text = " ".join(words)
    return text if rng.random() < 0.85 else text.title()


def issue_date(rng, fr):
    day = date(2014, 1, 1) + timedelta(days=rng.randrange(4550))
    months = (
        "JAN FÉV MAR AVR MAI JUN JUL AOÛ SEP OCT NOV DÉC" if fr else "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC"
    )
    month = months.split()[day.month - 1]
    return day.strftime(
        rng.choice(("%d/%m/%Y", "%d/%m/%y", "%d-%m-%Y", "%Y-%m-%d", "%d.%m.%Y", "%d-%m-%y", f"%d {month} %Y"))
    )


def _price(rng, low, high):
    # Retail prices often end in whole units, tenths or five-cent increments.
    step = rng.choice((1, 1, 1, 5, 10, 10, 100, 100))
    return step * rng.randint((low + step - 1) // step, high // step)


def register_field(rng, kind, *, amounts=False):
    if amounts and kind == 12 and rng.random() < 0.3:
        return str(rng.randint(1, 9))
    if amounts and kind in {14, 15} and rng.random() >= 0.32:
        n = rng.randrange(1, rng.choice((100, 1000, 10000))) * rng.choice((100, 500, 1000, 1000, 1000, 50))
        amount = f"{n:,}".replace(",", rng.choice((",", ",", ".", ".", "", " ")))
        return rng.choice(("", "", "", "", "", "@", "-", "Rp", "Rp. ", "$", "IDR ", "Rp ", "TOTAL ")) + amount
    if kind == 13:
        rate = _amount(rng.choice((0, 500, 600, 750, 1000, 2000, rng.randint(1, 2300))), False)
        return rng.choice(("TAX ", "GST @ ", "VAT ", "TVA ", "", "Tax ")) + rate + rng.choice(("%", " %"))
    label = rng.choice(("COUNT", "REF", "TAX NO", "REG", "TEL", "GST", "LOT", "QTY", "Item", "No.", "ID"))
    if kind == 16:
        return label + rng.choice(("", "(%)", "(RM)", "(EUR)", ".NO", "(tax)")) + rng.choice(("", ":", ":"))
    # Serial numbers, receipt references and postal codes often start with zeros.
    length = rng.randint(1, 13) if kind == 12 else rng.randint(5, 14)
    code = str(rng.randrange(10**length)).zfill(length)
    if kind == 15:
        city = "".join(rng.choices(string.ascii_uppercase, k=rng.randint(3, 10)))
        return code[:5] + " " + city + rng.choice((",", "", ".")) + " " + city[:3]
    if kind == 12:
        prefix = rng.choice(("", "", "", "#", "No. ", "ID: ", "Ref. ", "TEL ", "CODE "))
    else:
        prefix = label + rng.choice((":", ": ", " ", " #", " : ", " No.:", "-"))
        prefix += rng.choice(("", "0", "00", _token(rng, 2)))
        code += rng.choice(("", "", "-" + code[:3], " " + _token(rng, 3)))
    return prefix + code


def receipt_text(rng, kind):
    fr = rng.random() < 0.3
    if kind < 4:
        return merchant(rng, fr)
    if kind < 6:
        prefix = rng.choice(("", "", "DATE: ", "Date : ", "TIME "))
        suffix = "" if rng.random() < 0.5 else f" {rng.randrange(24):02}:{rng.randrange(60):02}"
        return prefix + issue_date(rng, fr) + suffix
    if kind < 9:
        prefix = currency = ""
        if kind == 6:
            cents = _price(rng, 0, rng.choice((999, 9999, 99999)))
        else:
            prefix = rng.choice(("", "", "", "TOTAL ", "Total TTC ", "NET ", "AMOUNT ", "TOTAL DUE "))
            currency = rng.choice(("", "", "", "RM", "RM ", "$", "€ "))
            cents = _price(rng, 1, rng.choice((999, 9999, 99999, 999999)))
        return prefix + currency + _amount(cents, fr)
    if kind == 9:
        chars = string.ascii_uppercase + string.digits * 3 + " .-/& "
        label = "".join(rng.choices(chars, k=rng.randint(3, 25))).strip() or "X"
    elif kind == 10:
        label = rng.choice(_LABELS)
    elif kind == 11:
        unit = rng.choice(("KG", "unit", "mL", "pcs", "pack", "Box", "L", "g"))
        label = f"{rng.randint(1, 12)} x {_token(rng, rng.randint(3, 10))} {rng.randint(1, 500)} {unit}"
    else:
        code = "".join(rng.choices(string.digits, k=rng.randint(1, 14)))
        label = rng.choice(("", "", "", "No. ", "TEL ", "#", "Ref. ", "ID: ")) + code
    return label


def thermal(ink, rng):
    # A print head fires a row of dots. A cold pin affects the same column
    # on successive rows, while a paper feed defect spoils a whole row.
    h, w = ink.shape
    noise = np.random.default_rng(rng.getrandbits(64))
    cutoff = rng.randint(55, 170) + noise.integers(-45, 46, ink.shape, dtype=np.int16)
    result = np.uint8(ink >= cutoff) * 192 + ink // 4
    result[:, noise.random(w) < rng.uniform(0, 0.04)] //= 4
    result[noise.random(h) < rng.uniform(0, 0.06)] //= 4
    return result


def thermal_print(image, seed, *, faded=False):
    rng = random.Random(seed)  # noqa: S311
    result = Image.fromarray(255 - thermal(255 - np.asarray(image), rng))
    if faded:
        # A dark background can hide low-contrast print from global normalization.
        paper = rng.randint(125, 246)
        contrast = rng.uniform(0.23, 1)
        result = result.point(lambda p: paper - contrast * (255 - p))
    return result


def receipt(records, seed, layout, language):
    rng = random.Random(seed)  # noqa: S311
    fr = language == "fr"
    register = layout == "register"
    width = rng.choice((384, 480, 576, 640, 768))
    plan = Plan(width, 0, language, layout)
    mono = [f for f in records if "Mono" in f.family or f.family in {"Cousine", "Inconsolata"}]
    family = rng.choice(mono if mono and rng.random() < 0.7 else records)
    size = round(width / (rng.uniform(23, 41) if register else rng.uniform(19, 28)))
    body = Face(family, size, rng.choice((380, 400, 450, 550)), rng.uniform(0, 0.07 * size))
    bold = Face(family, round(size * rng.uniform(1, 1.4)), 700)
    title = Face(rng.choice(records), round(size * rng.uniform(1.1, 1.9)), rng.choice((450, 700, 800)))
    pad = rng.randint(size, size * 2)
    currency = rng.choice(("EUR", "€")) if fr else rng.choice(("RM", "USD", "GBP", "$"))
    align = rng.choice(("center", "center", "left"))
    leading = rng.uniform(1.23, 1.49)
    if register:
        currency = rng.choice(("Rp", "IDR", "VND", "KRW"))
        separator = rng.choice((",", ".", "", " "))
        qty_first = rng.random() < 0.6
        pad = rng.randint(size, size * 4)
    span = width - 2 * pad
    # Extra till fields must not change the underlying seeded transaction.
    printer = random.Random(f"roll-{seed}")  # noqa: S311
    columns = not register and printer.random() < 0.75
    compact = Face(family, round(size * 0.89), 400)
    inline = columns and printer.random() < 0.36
    if columns and printer.random() < 0.48:
        leading = 1.21
    y = pad

    def price(value):
        return f"{value:,}".replace(",", separator) if register else _amount(value, fr)

    def row(left, right="", kind="body", face=body, qty=None):
        nonlocal y
        if right:
            split = round((0.71 if columns else 0.62) * span)
            space = split - 6 - (2 * size if qty else 0)
            x = pad + 2 * size if qty and qty_first else pad
            plan.slots.append(Slot(left, x, y, space, face, "label", y))
            if qty:
                qx = pad if qty_first else x + space + size // 2
                plan.slots.insert(len(plan.slots) - int(qty_first), Slot(str(qty), qx, y, size, face, "quantity", y))
            plan.slots.append(Slot(right, pad + split, y, span - split, face, kind, y, "right"))
        else:
            plan.slots.append(Slot(left, pad, y, span, face, kind, y, "left" if kind == "product" else align))
        y += round(face.size * leading)

    def rule():
        nonlocal y
        y += size // 3
        if rng.random() < 0.72:
            plan.marks.append((pad, y, width - pad, y + rng.choice((1, 2)), rng.choice((10, 70, 130))))
        y += size // 2

    row(merchant(rng, fr), kind="company", face=title)
    street = rng.choice(
        ("rue du Port", "avenue Victor Hugo", "place des Arts") if fr else ("Hill Road", "Pine St", "Broadway")
    )
    row(f"{rng.randint(1, 320)} {street}")
    if columns:
        district = printer.choice(
            ("75004 PARIS", "31000 TOULOUSE", "69002 LYON")
            if fr
            else ("CENTRAL 45702", "WEST END 30642", "RIVERSIDE 92501")
        )
        row(district, face=compact)
    if rng.random() < 0.7:
        area, *phone = (rng.randrange(100) for _ in range(5))
        row(
            "TEL "
            + (
                f"0{1 + area % 5} " + " ".join(f"{v:02}" for v in phone)
                if fr
                else f"({area + 210}) {phone[0] + 260}-{phone[1]:02}{phone[2]:02}"
            )
        )
    if rng.random() < 0.45:
        row("SIRET " + "".join(rng.choices(string.digits, k=14)) if fr else "Reg. No. " + _token(rng, 12))
    if columns:
        row(
            printer.choice(("TICKET DE CAISSE", "FACTURE") if fr else ("CASH BILL", "TAX INVOICE", "SALES RECEIPT")),
            face=bold,
        )
    rule()
    issue = issue_date(rng, fr)
    time = f"{rng.randrange(24):02}:{rng.randrange(60):02}"
    if rng.random() < 0.5:
        row(rng.choice(("DATE", "Date :", "Le" if fr else "Issued")), issue, "date")
        row(f"{'Ticket' if fr else 'Ref'} #{_token(rng, 8)}", time)
    else:
        row(issue, kind="date")
        row(("Caisse " if fr else "Till ") + str(rng.randint(1, 20)), time)
    if columns:
        row(("Vendeur : " if fr else "Cashier: ") + _contact(printer), _token(printer, 6), face=compact)
        row("CODE / DÉSIGNATION" if fr else "CODE / DESCRIPTION", "MONTANT" if fr else "AMOUNT", face=compact)
        if not inline:
            row("QTÉ x PRIX UNIT." if fr else "QTY x UNIT PRICE", currency, face=compact)
    rule()
    goods = (
        ("Café long", "Pain complet", "Confiture", "Riz 1 kg", "Pommes", "Sel de mer", "Brioche", "Lait", "Citrons")
        if fr
        else ("Coffee", "Wholemeal bread", "Tea", "Apples", "Rice 1 kg", "Mineral water", "Milk", "Olive oil", "Pears")
    )
    codes = {}
    subtotal = 0
    for _ in range(rng.randint(3, 16)):
        qty = rng.randint(1, 4)
        unit = rng.randint(2, 189) * 500 if register else _price(rng, 60, 1280)
        amount = qty * unit
        item = rng.choice(goods)
        if columns:
            sku = codes.setdefault((item, unit), f"{printer.randrange(10**12):012d}")
            if inline:
                row(f"{sku[-6:]}   {qty} x {item.upper()}", price(amount), face=compact)
            else:
                row(sku + "  " + item.upper(), kind="product", face=compact)
                row(f"{qty} x {price(unit)}", price(amount))
        elif register:
            row(item.upper() if rng.random() < 0.5 else item, price(amount), qty=qty)
        else:
            row(f"{qty} x {item}" if qty > 1 else item, price(amount))
        subtotal += amount
    rule()
    row("SOUS-TOTAL HT" if fr else "SUBTOTAL", price(subtotal))
    discount = rng.choice((0, subtotal // 10))
    if discount:
        row("REMISE" if fr else "DISCOUNT", price(-discount))
    rate = rng.choice((5, 10, 20))
    tax = ((subtotal - discount) * rate + 50) // 100
    row(f"{'TVA' if fr else 'Tax'} {rate}%", price(tax))
    total = subtotal - discount + tax
    label = rng.choice(
        ("TOTAL TTC", "NET À PAYER", "Total") if fr else ("GRAND TOTAL", "TOTAL", "Amount due", "Total incl. tax")
    )
    cash = rng.random() < 0.5
    if cash and not register and total % 5 and rng.random() < 0.5:
        # Round cash to the nearest five cents, keeping the adjustment visible.
        row(label, _amount(total, fr))
        delta = 2 - (total + 2) % 5
        row("Arrondi" if fr else "Rounding", _amount(delta, fr))
        total += delta
        label = "Net à payer" if fr else "Net total"
    row(f"{label} {currency}", price(total), "total", bold)
    if cash:
        step = 10000 if register else 1000
        paid = (total // step + 1) * step
        row("ESPÈCES" if fr else "CASH", price(paid))
        row("RENDU" if fr else "CHANGE", price(paid - total))
    else:
        row("CARTE" if fr else "CARD", price(total))
    rule()
    if columns:
        row("Conservez ce ticket pour tout échange" if fr else "Keep this receipt for returns", face=compact)
        if printer.random() < 0.45:
            row(
                "Retour sous 30 jours avec emballage" if fr else "Return within 30 days in original packaging",
                face=compact,
            )
    row("Merci de votre visite" if fr else "Thank you for shopping")
    if rng.random() < 0.3:
        row(("Réf. " if fr else "Transaction ") + _token(rng, 9))
    plan.height = y + pad
    return plan
