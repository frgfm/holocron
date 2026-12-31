# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Rasterize the same ordered type specimens with FreeType, Swash, Chromium or PDFium."""

import base64
import io
import random
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
from holocron_print import strips as native_strips
from PIL import Image, ImageDraw, ImageFilter

from .capture import _corners
from .layout import font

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


def paint(plan, renderer="pillow", session=None, *, advances=True):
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
    for graphic, region in plan.graphics:
        image.paste(graphic, region["source_box"])
    positions = []
    for slot, (strip, starts) in zip(plan.slots, strips, strict=True):
        bounds = strip.getbbox()
        if bounds is None:
            raise ValueError("missing text ink")
        mask = strip.crop(bounds)
        # Character positions describe advance intervals on the line. In a
        # ligature some characters share ink. They are not segmentation masks.
        stops = None
        if advances:
            stops = ((np.asarray(starts) - bounds[0]) / mask.width).clip(0, 1)
            stops[0], stops[-1] = 0, 1
        width = min(slot.width, mask.width)
        height = min(round(slot.face.size * 1.14), mask.height)
        if mask.size != (width, height):
            mask = mask.resize((width, height), Image.Resampling.LANCZOS)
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
        if slot.mirrored:
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if slot.angle:
            mask = mask.rotate(-slot.angle, expand=True, resample=Image.Resampling.BICUBIC)
            x += (width - mask.width) // 2
            y += (height - mask.height) // 2
        box = (x, y, x + mask.width, y + mask.height)
        if x < 0 or y < 0 or box[2] > plan.width or box[3] > plan.height:
            raise ValueError("line outside the clean page")
        # Simulate the shadow or outline of raised lettering.
        if plan.layout == "signs":
            rng = random.Random((x << 24) + (y << 12) + width)  # noqa: S311
            if rng.random() < 0.28:
                depth = rng.randint(1, max(2, height // 7))
                slope, shade = rng.uniform(-1, 1), rng.randrange(256)
                for step in range(depth, 0, -1):
                    image.paste(shade, (x + round(step * slope), y + step), mask=mask)
            elif height > 20 and rng.random() < 0.18:
                halo = mask.filter(ImageFilter.GaussianBlur(height * 0.09))
                image.paste(slot.ink, box, mask=halo)
            if rng.random() < 0.13:
                image.paste(255 - slot.ink, box, mask=mask.filter(ImageFilter.MaxFilter(3)))
            if rng.random() < 0.54:
                # Vary stroke thickness in the mask so both ink polarities stay balanced.
                spread = ImageFilter.MaxFilter if rng.random() < 0.14 else ImageFilter.MinFilter
                mask = Image.blend(mask, mask.filter(spread(3)), rng.uniform(0.3, 0.65))
        image.paste(slot.ink, box, mask=mask)
        if plan.layout == "signs" and width > 2 * height and rng.random() < 0.16:
            # Poles and window dividers can hide part of an edge character.
            edge = rng.choice((x, box[2])) + rng.randint(-height // 5, height // 5)
            draw.line((edge, y - height, edge, box[3] + height), rng.randrange(256), max(1, height // 10))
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
