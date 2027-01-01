# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Rasterize the same ordered type specimens with FreeType, Swash, Chromium or PDFium."""

import base64
import io
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
from holocron_print import strips as native_strips
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from synthetic.imaging import perspective

from .capture import _corners
from .layout import FORM_PITCH, TYPE_FONTS, font

BROWSER_RENDERERS = ("chromium", "pdf")
RENDERERS = ("pillow", "rust", *BROWSER_RENDERERS)


def _rust(slots):
    # Shape in batches, then restore reading order before placing any ink.
    groups = {}
    for i, slot in enumerate(slots):
        groups.setdefault(slot.face, []).append(i)
    ordered = [None] * len(slots)
    for face, indices in groups.items():
        batch = native_strips(
            face.record.path.read_bytes(), face.size, face.weight, face.tracking, [slots[i].text for i in indices]
        )
        for i, result in zip(indices, batch, strict=True):
            ordered[i] = result
    for size, data, edges in ordered:
        yield Image.frombuffer("L", size, data), edges


@lru_cache(maxsize=16384)
def _advance(face, char):
    return font(face).getlength(char) + face.tracking


def _pillow(slots):
    for slot in slots:
        face = slot.face
        f = font(face)
        starts = np.cumsum([0, *[_advance(face, c) for c in slot.text]])
        if face.tracking:
            mask = Image.new("L", (round(starts[-1]) + 2 * face.size, 3 * face.size))
            draw = ImageDraw.Draw(mask)
            for x, char in zip(starts[:-1], slot.text, strict=True):
                draw.text((face.size + round(x), face.size), char, fill=255, font=f, anchor="ls")
            starts += face.size
        else:
            pixels, offset = f.getmask2(slot.text, mode="L")
            mask = Image.frombytes("L", pixels.size, bytes(pixels))
            starts -= offset[0]
        yield mask, starts


# The browser measures shaped advances, including kerning and ligatures, with
# the same local fonts that it paints. The strip atlas keeps neighboring ink
# and table rules out of the measured line bounds.
_MEASURE = """async ({fonts, lines, width, height}) => {
    document.body.replaceChildren();
    document.querySelector("style").textContent =
        '@page { size: '+width+'px '+height+'px; margin:0 } body { margin:0; }';
    for (const [family, data] of Object.entries(fonts)) {
        const font = new FontFace(family, "url(data:font/ttf;base64,"+data+")");
        await font.load();
        document.fonts.add(font);
    }
    const nodes = lines.map(([text, family, size, weight, tracking, top]) => {
        const el = document.createElement('span');
        el.style.cssText = "position:absolute;white-space:pre;left:64px;color:black;"+
            "text-rendering:optimizeLegibility;font-kerning:normal;font-variant-ligatures:common-ligatures;";
        el.style.fontFamily=family;
        el.style.fontVariationSettings="'wght' "+weight;
        el.style.fontSize=size+"px";
        el.style.lineHeight=(size*2)+"px";
        el.style.letterSpacing=tracking+"px";
        el.style.top=top+"px";
        el.textContent=text;
        document.body.append(el);
        return el;
    });
    await document.fonts.ready;
    return nodes.map(el => {
        const range = document.createRange();
        const text = el.firstChild;
        const stops = [64];
        for(let i=0;i<text.length;i++) {
            range.setStart(text,i);
            range.setEnd(text,i+1);
            stops.push(range.getBoundingClientRect().right);
        }
        return stops;
    });
}"""


def _pdf_image(data):
    import pypdfium2 as pdfium  # noqa: PLC0415

    with pdfium.PdfDocument(data) as document:
        if len(document) != 1:
            raise ValueError("unexpected page break in text atlas")
        page = document[0]
        bitmap = page.render(scale=96 / 72, grayscale=True)
        return bitmap.to_pil().copy()


class _Browser:
    def __init__(self, page):
        self.page = page
        self.families = {}

    def strips(self, slots, renderer):
        # Split large pages to bound screenshot and PDF dimensions.
        for start in range(0, len(slots), 64):
            batch = slots[start : start + 64]
            lines = []
            fonts = {}
            height = 8
            for slot in batch:
                face = slot.face
                path = face.record.path
                if path not in self.families:
                    family = "f" + str(len(self.families))
                    self.families[path] = family
                    fonts[family] = base64.b64encode(path.read_bytes()).decode("ascii")
                lines.append([slot.text, self.families[path], face.size, face.weight, face.tracking, height])
                height += 2 * face.size + 8
            width = (
                max(round(font(s.face).getlength(s.text) * 1.3 + len(s.text) * s.face.tracking) for s in batch) + 192
            )
            self.page.set_viewport_size({"width": width, "height": height})
            edges = self.page.evaluate(_MEASURE, {"fonts": fonts, "lines": lines, "width": width, "height": height})
            if renderer == "pdf":
                raster = _pdf_image(self.page.pdf(prefer_css_page_size=True, print_background=True))
            else:
                raster = Image.open(io.BytesIO(self.page.screenshot())).convert("L")
            for slot, (_, _, size, _, _, top), stops in zip(batch, lines, edges, strict=True):
                strip = raster.crop((0, top, width, top + 2 * size))
                mask = strip.point(lambda p: 255 - p)
                bounds = mask.getbbox()
                if not bounds or min(bounds[0], bounds[1], width - bounds[2], 2 * size - bounds[3]) <= 0:
                    raise ValueError(f"empty or clipped {renderer} text in {slot.face.record.family}")
                yield mask, np.array(stops)


@contextmanager
def browser():
    """Reuse a local Chromium instance for a stream of rasterizations.

    Yields:
        A renderer for browser screen or PDF output.
    """
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    with sync_playwright() as runtime, runtime.chromium.launch() as chromium:
        page = chromium.new_page(offline=True)
        page.set_content("<style></style><body></body>")
        yield _Browser(page)


def _letter(image, mask, slot):
    # Transfer only the painted pixels. Preserve the surface texture and ambient light.
    q = slot.surface
    left, top = np.floor(q.min(0)).astype(int)
    size = tuple(np.ceil(q.max(0)).astype(int) - [left, top])
    m = perspective(q - [left, top], np.array(_corners((0, 0, *mask.size))))
    layer = mask.transform(size, Image.Transform.PERSPECTIVE, m.ravel()[:8], Image.Resampling.BICUBIC)
    height = float(np.linalg.norm(q[3] - q[0]))
    if slot.kind == "sign" and height > 26:
        if slot.face.weight > 580:
            depth = max(1, round(height * 0.035))
            shade = layer.filter(ImageFilter.GaussianBlur(depth * 0.55)).point(lambda p: p * 0.54)
            image.paste((17, 15, 12), (left + depth, top + depth), shade)
        elif min(slot.ink) > 120 and slot.face.weight < 450:
            glow = layer.filter(ImageFilter.GaussianBlur(height * 0.08)).point(lambda p: p * 0.32)
            image.paste(slot.ink, (left, top), glow)
    # Backlit, printed and worn vinyl lettering transmit different amounts of the surface.
    image.paste(slot.ink, (left, top), layer.point(lambda p: p * slot.opacity))


def paint(plan, renderer="pillow", session=None, *, advances=True, dark=False):
    if renderer not in RENDERERS or (renderer in BROWSER_RENDERERS and session is None):
        raise ValueError("select pillow, rust or supply a browser session for chromium or pdf")
    if renderer in BROWSER_RENDERERS:
        strips = session.strips(plan.slots, renderer)
    else:
        strips = (_rust if renderer == "rust" else _pillow)(plan.slots)
    image = plan.background.copy() if plan.background else Image.new("L", (plan.width, plan.height), 255)
    draw = ImageDraw.Draw(image)
    for left, top, right, bottom, gray in plan.marks:
        draw.rectangle((left, top, right - 1, bottom - 1), fill=gray)
    display = plan.layout in {"screen", "monitor"}
    stationery = plan.layout in {"invoice", "statement", "form", "ledger", "catalog"}
    if stationery:
        brand = ((25, 64, 98), (80, 44, 74), (21, 85, 78), (43, 46, 53))[plan.slots[0].face.size % 4]
        image = ImageOps.colorize(image, brand, (255, 255, 255))
    if display:
        ink, paper = ((221, 230, 240), (22, 28, 37)) if dark else ((30, 36, 43), (245, 246, 249))
        accent = (
            ((103, 206, 233), (239, 183, 104), (169, 208, 129))
            if dark
            else ((14, 86, 149), (156, 53, 24), (17, 100, 72))
        )
        image = ImageOps.colorize(image, ink, paper)
    for i, (bitmap, region) in enumerate(plan.graphics):
        graphic = ImageOps.colorize(bitmap, accent[i % 3], paper) if display else bitmap
        image.paste(graphic, region["source_box"])
    # A typewriter sets a wider pitch than a receipt printer.
    pitch = FORM_PITCH if plan.layout == "form" else 0.82 if plan.layout == "receipt" else 1
    positions = []
    for slot, (strip, starts) in zip(plan.slots, strips, strict=True):
        bounds = strip.getbbox()
        if bounds is None:
            raise ValueError("missing text ink")
        mask = strip.crop(bounds)
        if plan.layout == "form" and slot.face.record.family in TYPE_FONTS:
            # Each key lands at a slightly different height and ribbon pressure.
            # Keep the horizontal advances and bound the strikes inside their slot.
            rng = np.random.default_rng([plan.width, slot.x, slot.y, slot.block])
            index = np.searchsorted(starts[1:], np.arange(bounds[0], bounds[2]))
            shift = rng.integers(-1, 2, len(starts))[index]
            row = (np.arange(mask.height)[:, None] + shift).clip(0, mask.height - 1)
            strength = rng.uniform(0.69, 1.24, len(starts))[index]
            strikes = np.asarray(mask)[row, np.arange(mask.width)]
            mask = Image.fromarray(np.minimum(255, strikes * strength).astype(np.uint8))
        # Character positions describe advance intervals on the line. In a
        # ligature some characters share ink. They are not segmentation masks.
        stops = None
        if advances:
            stops = ((np.asarray(starts) - bounds[0]) / mask.width).clip(0, 1)
            stops[0], stops[-1] = 0, 1
        ratio = 1 if slot.kind == "company" else pitch
        width = min(slot.width, max(1, round(mask.width * ratio)))
        height = min(round(slot.face.size * 1.14), mask.height)
        if mask.size != (width, height):
            mask = mask.resize((width, height), Image.Resampling.LANCZOS)
        if plan.layout in {"receipt", "register"} and height <= 12:
            # A thin stroke must survive both the thermal head and the scan threshold.
            mask = mask.point(lambda p: 2 * p)
        if plan.layout == "package":
            # Project the label around a cylinder. Move advance boundaries with the ink.
            arc = width / plan.width * 1.45
            u = (np.arange(width) + 0.5) * 2 / width - 1
            cols = ((np.arcsin(u * np.sin(arc)) / arc + 1) * width / 2).astype(int)
            mask = Image.fromarray(np.asarray(mask)[:, cols])
            if stops is not None:
                stops = (np.sin((2 * stops - 1) * arc) / np.sin(arc) + 1) / 2
        offset = {"left": 0, "center": (slot.width - width) // 2, "right": slot.width - width}[slot.align]
        x = slot.x + offset
        y = slot.y + round((slot.face.size - height) / 2)
        if slot.surface is not None:
            _letter(image, mask, slot)
            positions.append((slot.surface, stops))
            continue
        if slot.mirrored:
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if slot.angle:
            mask = mask.rotate(-slot.angle, expand=True, resample=Image.Resampling.BICUBIC)
            x += (width - mask.width) // 2
            y += (height - mask.height) // 2
        box = (x, y, x + mask.width, y + mask.height)
        if x < 0 or y < 0 or box[2] > plan.width or box[3] > plan.height:
            raise ValueError("line outside the clean page")
        color = slot.ink
        if stationery:
            color = (
                brand
                if slot.kind in {"running_head", "label", "heading", "title"}
                else (18, 44, 105)
                if slot.kind == "value"
                else (21, 22, 25)
            )
        if display:
            color = (
                paper
                if slot.ink > 128
                else accent[slot.block % 3]
                if slot.kind in {"code", "serial", "url", "price", "caption"}
                else ink
            )
        image.paste(color, box, mask=mask)
        quad = _corners(box)
        if slot.angle or slot.mirrored:
            # Keep corners in reading order, including the half-pixel translation
            # when a quarter turn swaps an even and an odd side length.
            a = np.deg2rad(slot.angle)
            c, s = np.cos(a), np.sin(a)
            local = np.array(_corners((0, 0, width, height))) - np.array([width, height]) / 2
            if slot.mirrored:
                local[:, 0] *= -1
            quad = local @ [[c, s], [-s, c]] + [x + mask.width / 2, y + mask.height / 2]
        positions.append((quad, stops))
    if plan.layout == "package":
        x = np.linspace(-1, 1, image.width, dtype=np.float32)
        gain = 1 - 0.54 * x**2 + 0.26 * np.exp(-100 * (x - 0.37) ** 2)
        image = Image.fromarray((np.asarray(image) * gain).clip(0, 255).astype(np.uint8))
    return image, positions
