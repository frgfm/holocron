# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Read page images with the synthetic document checkpoint."""

import argparse
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from copy import copy
from dataclasses import asdict, replace
from functools import cache
from itertools import combinations, groupby, islice, pairwise, product
from operator import itemgetter
from pathlib import Path
from statistics import median

import holocron_print as native
import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

from references.recognition.documents import ROLES, Line, OrientedLine
from references.recognition.orientation import (
    adjust,
    axes,
    order_features,
    orient,
    rectified_strip,
    rectified_strips,
    regions,
    select,
)
from synthetic.imaging import inverse as invert
from synthetic.imaging import perspective, project, resize, rotation, warp

UNIT = 8.0
PRINT_ROLES = (*ROLES, "header")


def _clusters(items, position, tolerance):
    ordered = sorted(items, key=position)
    keys = list(map(position, ordered))
    start = 0
    while start < len(keys):
        end = bisect_right(keys, keys[start] + tolerance, start + 1)
        yield ordered[start:end]
        start = end


def _rows(cells):
    scale = median(c.box[3] - c.box[1] for c in cells)
    rows = _clusters(cells, lambda c: c.box[3], 0.65 * scale)
    return [sorted(row, key=lambda c: c.box[0]) for row in rows]


def _columns(boxes, height):
    # Look for repeated margins with a shared vertical span.
    if len(boxes) < 32:
        return None
    h = median(b - y for _, y, _, b in boxes)
    body = (p for p in boxes if p[2] - p[0] > 4 * h and 0.55 * h <= p[3] - p[1] <= 1.6 * h)
    minimum = max(10, len(boxes) / 22)
    groups = [g for g in _clusters(body, itemgetter(0), h) if len(g) >= minimum]
    starts = [g[len(g) // 2][0] for g in groups]
    pitch = [b - a for a, b in pairwise(starts)]
    enough = sum(map(len, groups)) >= int(0.87 * len(boxes))
    if not enough or not pitch or min(pitch) <= 5 * h or max(pitch) > 1.25 * min(pitch):
        return None

    def center(p):
        return (p[1] + p[3]) / 2

    ys = [sorted(map(center, g)) for g in groups]
    first, last = [y[1] - 1.85 * h for y in ys], [y[-2] + 1.85 * h for y in ys]
    if min(last) - max(first) < 0.42 * height:
        return None
    top, bottom = min(first), max(last)
    parts = [[] for _ in range(len(starts) + 2)]
    for box in boxes:
        mid = center(box)
        if not top <= mid <= bottom:
            parts[0 if mid < top else -1].append(box)
            continue
        x, y, r, b = box
        i = max(1, bisect_right(starts, x + h))
        while i < len(starts) and starts[i] + 2 * h < r:
            if b - y > 1.65 * h:
                return None
            parts[i].append((x, y, round(starts[i] - 0.65 * h), b))
            x = starts[i]
            i += 1
        parts[i].append((x, y, r, b))
    if sum(map(len, parts)) > 1500:
        return None
    return [p for part in parts for row in _clusters(part, center, 0.5 * h) for p in sorted(row, key=itemgetter(0))]


def table_cells(cells):
    rows = _rows(cells)
    # Overlapping spans form columns, including right-aligned amounts.
    # Skip sparse spanning headers when fitting, then assign them too.
    width = max(map(len, rows))
    regular = (c for row in rows if 2 * len(row) >= width for c in row)
    columns = []
    for cell in sorted(regular, key=lambda c: c.box[0]):
        left, _, right, _ = cell.box
        if not columns or left >= columns[-1][1]:
            columns.append([left, right])
        else:
            columns[-1][1] = max(columns[-1][1], right)

    def column(box):
        return min(range(len(columns)), key=lambda j: max(0, box[0] - columns[j][1], columns[j][0] - box[2]))

    return [replace(cell, row=i, column=column(cell.box)) for i, row in enumerate(rows) for cell in row]


def order_lines(lines, scores):
    ordered = [lines[i] for i in reading_order(scores)]
    result = []
    for is_table, group in groupby(ordered, key=lambda item: item.role == "cell"):
        items = list(group)
        result.extend(table_cells(items) if is_table else items)
    return result


def markdown(lines, *, body_only=False):
    if body_only:
        lines = (line for line in lines if line.role not in {"header", "footer"})
    blocks = []
    for role, group in groupby(lines, key=lambda item: item.role):
        items = list(group)
        if role == "cell":
            width = max(line.column for line in items) + 1
            rows = []
            for _, row in groupby(items, key=lambda cell: cell.row):
                values = [""] * width
                for cell in row:
                    values[cell.column] = (values[cell.column] + " " + cell.text.replace("|", r"\|")).strip()
                rows.append("| " + " | ".join(values) + " |")
            rows.insert(1, "| " + " | ".join(["---"] * width) + " |")
            blocks.append("\n".join(rows))
        else:
            blocks.append("\n".join(("# " if role == "title" else "") + line.text for line in items))
    return "\n\n".join(blocks)


def _skew(pixels, threads, field):
    # Collapse the page to narrow strips before searching for the angle. A
    # vertical shear preserves row sums for small angles. Score each half of
    # the page separately so two columns need not share a baseline.
    h, w = pixels.shape
    scale = 1024 / max(h, w)
    sample = resize(pixels, (max(1, round(w * scale)), max(1, round(h * scale))), area=False, threads=threads)
    h, w = sample.shape
    sample = sample[h // 20 : h - h // 20, w // 20 : w - w // 20]
    h, w = sample.shape
    a, b, c = np.lib.stride_tricks.sliding_window_view(
        np.pad(sample, ((1, 1), (0, 0)), mode="edge"), 3, axis=0
    ).transpose(2, 0, 1)
    edges = np.maximum(np.maximum(a, b), c) - np.minimum(np.minimum(a, b), c)
    strips = resize(edges, (48, h), threads=threads)

    def score(angle):
        delta = np.deg2rad(angle) * w / 48
        matrix = np.float32([[1, 0, 0], [delta, 1, -delta * 24]])
        rows = warp(strips, matrix, (48, h)).reshape(2 * h, 24).sum(axis=1, dtype=np.float32)
        return rows @ rows

    center = max(range(-6, 7), key=lambda k: score(k / 2)) * 4
    best, angle = max((score(k / 8), k / 8) for k in range(max(-24, center - 4), min(24, center + 4) + 1))
    return angle if best > (1.05 if field else 1.015) * score(0) else 0


def _sheet(pixels, threads):
    # Require four visible edges and a perspective distortion. A rectangular
    # border alone is common in tables and should not trigger a page crop.
    h, w = pixels.shape
    scale = 768 / max(w, h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    small = resize(pixels, size, area=False, threads=threads)
    quad = native.sheet(small.tobytes(), size)
    if quad is None:
        return None
    corners = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    points = np.asarray(quad) / size
    points = points[np.argmin(np.square(points[:, None] - corners).sum(-1), axis=0)]
    # The diagonals of an affine image of a rectangle share a midpoint.
    if np.max(abs(points - corners)) > 0.2 or np.max(abs(points[0] + points[2] - points[1] - points[3])) < 0.012:
        return None
    dims = np.float32([w, h])
    return perspective((0.02 + 0.96 * corners) * dims, np.float32(points) * dims)


def _contrast(image, *, field=False):
    """Prepare ink for page correction and line detection.

    Returns:
        Grayscale image with dark strokes on light paper when the polarity is clear.
    """
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", image.size, "white")
        image.paste(rgba, mask=rgba)
    gray = image if image.mode == "L" else image.convert("L")
    sample = np.asarray(gray.resize((96, 96), Image.Resampling.NEAREST), dtype=np.int16)
    low, paper, high = np.percentile(sample, [1, 50, 99], method="inverted_cdf")
    channel = None
    if high - low < 64 and image.mode in {"RGB", "RGBA"}:
        # Luminance alone can erase a colored label.
        rgb = np.asarray(image.resize((96, 96), Image.Resampling.NEAREST), dtype=np.int16)[:, :, :3]
        spans = np.ptp(np.percentile(rgb, [1, 99], axis=(0, 1), method="inverted_cdf"), axis=0)
        if spans.max() > high - low + 10:
            channel = int(spans.argmax())
            sample, gray = rgb[:, :, channel], image.getchannel(channel)
            low, paper, high = np.percentile(sample, [1, 50, 99], method="inverted_cdf")

    flat = np.mean(abs(sample - paper) < 6) > 0.8
    shaded = paper >= 180 and high - paper > 20
    dark_shade = paper <= 75 and paper - low > 20
    limit = 224 if flat and paper < 250 else 176 if shaded else 120
    low, high = int(sample.min()), int(sample.max())
    span = high - low

    def peaks(a):
        # A narrow stroke is lighter than both neighbors, or darker than both.
        c = a[18:78, 18:78] - max(5, span // 6)
        return (c > np.maximum(a[18:78, 17:77], a[18:78, 19:79])).sum() + (
            c > np.maximum(a[17:77, 18:78], a[19:79, 18:78])
        ).sum()

    def stretch(source, ink, bg):
        scale = 255 / int(bg - ink)
        offset = int(ink) * scale
        return source.point(lambda p: int(p * scale - offset))

    # A narrow slip can have more table than paper in the frame.
    edge = sample[0, 0]
    uniform = span >= 120 and np.all(abs(sample[[0, 48, 48, 95], [48, 0, 95, 48]] - edge) < 12)
    if uniform:
        center = sample[32:64, 32:64]
        if np.mean(abs(center - (255 if edge < 128 else 0)) < 6) > 0.8:
            ink, bg = np.percentile(center, [1, 50], method="inverted_cdf")
            if bg < edge:
                return ImageOps.invert(gray)
            return stretch(gray, ink, bg) if ink >= 136 and bg - ink >= 10 else gray

    faint = span < limit
    light, dark = (peaks(sample), peaks(-sample)) if faint or paper < 130 else (0, 0)
    inverse = light > 2 * dark + 5 or (
        ((flat and light >= dark) or (field and uniform)) and high - paper > 2 * (paper - low)
    )
    if inverse or faint or channel is not None:
        if inverse:
            gray = ImageOps.invert(gray)
            paper = 255 - paper
            if not flat and dark_shade:
                limit = 176
        elif channel is None and dark <= 2 * light + 5 and paper <= 155:
            return gray
        plane = np.array(gray)
        step = max(1, plane.size // 16384)
        while step > 1 and gray.width % step == 0:
            step += 1
        probe = plane.ravel()[::step]
        low, high = int(probe.min()), int(probe.max())
        if 10 <= high - low < limit:
            if flat or high - low <= 86 or paper <= 155:
                return stretch(gray, low, high)
            # Local paper levels under uneven light.
            for y, x in product(range(0, gray.height, 64), range(0, gray.width, 144)):
                tile = plane[y : y + 64, x : x + 144]
                ink, bg = np.percentile(tile[::4, ::4], [1, 50], method="inverted_cdf").astype(int)
                if bg - ink >= 12:
                    tile[:] = np.clip((tile.astype(np.float32) - ink) * (255 / (bg - ink - 2)), 0, 255)
            return Image.fromarray(plane)
    elif np.mean((sample <= 4) | (sample >= 251)) > 0.8:
        for i in range(0, 96, 6):
            tile = sample[i : i + 6]
            low, bg = np.percentile(tile, [1, 50], method="inverted_cdf")
            reverse = bg < 6 and dark <= 2 * light + 5
            if reverse or (bg >= 250 and low > 136 and bg - low >= 12 and low - tile.min() < 12):
                box = (0, i * gray.height // 96, gray.width, (i + 6) * gray.height // 96)
                patch = gray.crop(box)
                if patch.height and (reverse or patch.getextrema()[0] >= low - 14):
                    if gray is image:
                        gray = gray.copy()
                    gray.paste(ImageOps.invert(patch) if reverse else stretch(patch, low, bg), box)
    return gray


def _local_paper(image):
    sample = np.asarray(image.resize((96, 96), Image.Resampling.NEAREST))[16:80, 16:80]
    lo, paper = map(int, np.percentile(sample, [1, 50], method="inverted_cdf"))
    if not 6 <= paper - lo < 176 or paper >= 248:
        return image
    # A shadow changes more slowly than a stroke. Avoid amplifying blank paper.
    size = min(image.size)
    background = image.filter(ImageFilter.BoxBlur(round(size / 38)))
    depth = ImageChops.subtract(background, image).filter(ImageFilter.BoxBlur(round(size / 24)))
    boost = min(3, max(1, 80 / (paper - lo)))
    gain = np.clip(40 * boost / (6 + np.arange(256, dtype=np.float32)), 1.25, 4.5 * boost)
    pixels, bg, ink = np.array(image), np.asarray(background), np.asarray(depth)
    for y in range(0, len(pixels), 128):
        tile = slice(y, y + 128)
        delta = (pixels[tile].astype(np.float32) - bg[tile]) * gain[ink[tile]]
        pixels[tile] = (240 + np.trunc(delta)).clip(0, 255)
    return Image.fromarray(pixels)


def deskew(image, threads=4, *, field=False):
    pixels = np.asarray(image)
    inverse = None if field else _sheet(pixels, threads)
    if inverse is not None:
        upright = warp(pixels, inverse, image.size, border=255, cubic=True, threads=threads)
        return Image.fromarray(upright), inverse
    angle = _skew(pixels, threads, field)
    if not angle:
        return image, None
    inverse = invert(rotation(image.size, angle))
    return Image.fromarray(warp(pixels, inverse, image.size, border=255, cubic=True, threads=threads)), inverse


def corners(line):
    if isinstance(line, OrientedLine):
        return np.asarray(line.quad)
    x, y, r, b = line.box
    return np.array([[x, y], [r, y], [r, b], [x, b]], np.float32)


def inside_quad(points, q):
    # Accept either winding.
    edges = np.roll(q, -1, axis=0) - q
    dx, dy = np.moveaxis(points.reshape(-1, 1, 2) - q, 2, 0)
    cross = edges[:, 0] * dy - edges[:, 1] * dx
    return (cross >= 0).all(1) | (cross <= 0).all(1)


def _word(text, score):
    return score > 0.85 and sum(map(str.isalnum, text)) >= 3


def _outside_codes(lines, codes, inverse):
    if not codes or not lines:
        return lines
    centers = np.array([corners(line).mean(0) for line in lines])
    if inverse is not None:
        centers = project(centers, inverse)
    # Check punctuation against a 25% larger outline for stray guard bars.
    scale = np.array([1 if any(map(str.isalnum, line.text)) else 0.8 for line in lines])[:, None]
    keep = np.ones(len(lines), bool)
    for code in codes:
        q = np.asarray(code["quad"])
        mid = (q.min(0) + q.max(0)) / 2
        keep &= ~inside_quad(mid + (centers - mid) * scale, q)
    return [line for line, valid in zip(lines, keep, strict=True) if valid]


def original_box(box, inverse, size):
    left, top, right, bottom = box
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32)
    return bounds(project(corners, inverse), size)


def bounds(points, size):
    start = np.clip(np.floor(points.min(0)), 0, np.array(size) - 1).astype(int)
    end = np.clip(np.ceil(points.max(0)), start + 1, size).astype(int)
    return (*start.tolist(), *end.tolist())


def _mapped(lines, size, inverse, codes=()):
    for code in codes:
        quad = project(np.asarray(code["quad"], float), inverse)
        code.update(quad=quad.tolist(), box=bounds(quad, size))

    def restore(line):
        q = corners(line)
        if inverse is not None:
            q = project(q, inverse)
        return OrientedLine(
            line.text, bounds(q, size), line.role or "body", line.row, line.column, quad=tuple(map(tuple, q.tolist()))
        )

    return [restore(line) for line in lines]


def decode_boxes(probability, offsets, size, *, valid=None, receipt=False, clear=True):
    h, w = valid or probability.shape
    sx, sy = size[0] / w, size[1] / h
    # Transfer only the sparse center pixels that vote for a line.
    active = np.flatnonzero(probability >= -1.1).astype(np.int32)
    scores = probability.ravel()[active].astype(np.float32, copy=False)
    edges = np.asarray([plane.ravel()[active] for plane in offsets], np.float32)
    votes = native.regions(active, scores, edges, probability.shape[::-1], receipt)

    def decode(x, right, top, bottom):
        width, height = right - x, bottom - top
        if width < (0.18 if receipt else 0.4) * height:
            return None
        pad = height * 0.12
        dy = height * 0.08 if receipt and clear and height >= 0.025 * h and width < 5 * height else 0
        box = (
            max(0, round((x - pad) * sx)),
            max(0, round((top - dy) * sy)),
            min(size[0], round((right + pad) * sx)),
            min(size[1], round((bottom + dy) * sy)),
        )
        return box if box[2] > box[0] and box[3] > box[1] else None

    return [box for vote in votes if (box := decode(*vote)) is not None]


def _panel(gray, bg, limit):
    h, w = gray.shape
    active = np.abs(gray.astype(np.int16) - bg) > limit
    dividers = active.sum(0) * 3 >= 2 * h
    if dividers.sum() > max(3, w // 100):
        return []
    active[:, dividers] = False

    def spans(mask, gap):
        ids = np.flatnonzero(mask)
        if not len(ids):
            return []
        edges = np.flatnonzero(np.diff(ids) > gap)
        return list(zip(ids[np.r_[0, edges + 1]], ids[np.r_[edges, -1]] + 1, strict=True))

    columns = spans(active.any(0), max(14, min(w // 19, h // 6)))
    if len(columns) > 2:
        return []
    boxes = []
    for left, right in columns:
        rows = spans(active[:, left:right].any(1), max(2, h // 80) + 1)
        if not 2 <= len(rows) <= 12:
            return []
        for y, b in rows:
            xs = np.flatnonzero(active[y:b, left:right].any(0)) + left
            width = int(xs[-1] - xs[0] + 1)
            if b - y < 6 or not 3 * (b - y) <= width < 72 * (b - y):
                return []
            boxes.append((max(0, int(xs[0]) - 2), max(0, int(y) - 2), min(w, int(xs[-1]) + 3), min(h, int(b) + 2)))
    return boxes


def _fields(gray, box):
    x, y, r, b = box
    h, w = b - y, r - x
    if w >= 2 * h and h >= 5:
        crop = gray[y:b, x:r]
        ink = crop.min(0)
        low = int(ink.min())
        active = x + np.flatnonzero(ink < low + (int(crop.max()) - low) * 55 // 100)
        for i in np.flatnonzero(np.diff(active) > h):
            last, start = map(int, active[i : i + 2])
            if last - x > h // 4 and r - start > h // 4:
                yield x, y, last + 2, b
                x = start - 1
    yield x, y, r, b


def merge_fragments(gray, boxes):
    # A long dash can break a center strip in two. Rejoin adjacent fragments
    # only if the underlying pixels show no column-sized gap between them.
    if len(boxes) < 2:
        return boxes
    left, top, right, bottom = zip(*boxes, strict=True)
    height = [b - y for y, b in zip(top, bottom, strict=True)]
    # Search a narrow band of baselines instead of allocating page-sized pair matrices.
    rows = sorted(((y + b) / 2, i) for i, (x, y, r, b) in enumerate(boxes) if r - x > 2 * height[i])

    def neighbors(mid, h):
        lo = bisect_right(rows, (mid - 0.18 * h, len(boxes)))
        hi = bisect_left(rows, (mid + 0.18 * h,))
        return rows[lo:hi]

    pairs = [
        (i, j)
        for mid, j in rows
        for _, i in neighbors(mid, height[j])
        if -0.25 * height[j] <= left[j] - right[i] <= height[j] and abs(height[i] - height[j]) < 0.35 * height[j]
    ]
    merged = dict(enumerate(boxes))
    for i, j in sorted(pairs, key=lambda pair: (-left[pair[0]], *pair)):
        if j not in merged:
            continue
        x, pad = (right[i] + left[j]) // 2, round(0.77 * height[j])
        strip = gray[max(top[i], top[j]) : min(bottom[i], bottom[j]), x - pad : x + pad]
        if np.median(strip) < 127:
            strip = 255 - strip
        lo, hi = int(strip.min()), int(strip.max())
        active = (strip < (lo + hi) / 2).any(0)
        if np.diff(np.flatnonzero([True, *active, True])).max() <= np.ceil(0.4 * height[j]) + 1:
            x0, y0, _, y1 = merged[i]
            _, t, r, b = merged.pop(j)
            merged[i] = (x0, min(y0, t), r, max(y1, b))
    return list(merged.values())


def ink(image, *, scan=False):
    """Stretch foreground contrast, invert dark paper, and trim empty margins.

    Returns:
        uint8 coverage with black representing the paper
    """
    a = np.asarray(image)
    data, width = native.ink(a.tobytes(), a.shape[::-1], scan)
    return np.frombuffer(data, np.uint8).reshape(-1, width)


def sign_ink(a, field=False, minimum=0):
    # Estimate background polarity from the top and bottom edges.
    data = native.sign_ink(a.tobytes(), a.shape[::-1], field, minimum)
    return None if data is None else np.frombuffer(data, np.uint8).reshape(a.shape)


def fit(coverage, scale=1.0, occupancy=0.86, shift=0.0, slope=0.0, margin=4, minimum=4):
    h, w = coverage.shape
    sy = 32 * occupancy / h
    # Cap the expansion of a horizontal rule misidentified as a line.
    width = max(4, minimum, min(4096, round(sy * scale * w)))
    sx = width / w
    transform = np.float32([
        [sx, 0, margin + (sx - 1) / 2],
        [slope / w, sy, (32 - sy * h + sy - 1 - slope) / 2 + shift],
    ])
    padded = (width + 2 * margin + 3) // 4 * 4
    return warp(coverage, invert(transform), (padded, 32)), sx


def layout_inputs(boxes, texts, size):
    features = [
        [
            len(t) / 40,
            sum(map(str.isdigit, t)) / max(1, len(t)),
            sum(map(str.isupper, t)) / max(1, len(t)),
            min(10, t.count(" ")) * 0.2,
            t.endswith("-"),
            t[:1].islower(),
        ]
        for t in texts
    ]
    coords = np.asarray(boxes, np.float32) / np.array([*size, *size], np.float32)
    return np.hstack((coords, np.asarray(features, np.float32)))


def reading_order(scores):
    # At each step choose the line with the least evidence against going
    # first. Remove its contribution to the remaining pairwise comparisons.
    # A strong ordering constraint should outweigh several uncertain votes.
    cost = -np.square(np.minimum(scores, 0))
    remaining = cost.sum(1)
    order = []
    for _ in range(len(cost)):
        i = remaining.argmax()
        order.append(int(i))
        remaining -= cost[:, i]
        remaining[i] = -np.inf
    return order


@cache
def _runtime():
    import onnxruntime as ort  # noqa: PLC0415

    # The sessions run one at a time. Starting the shared arena at
    # 64 MiB avoids retaining several smaller blocks as page sizes change.
    cpu = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
    ort.create_and_register_allocator(cpu, ort.OrtArenaCfg(0, 0, 64 << 20, -1))
    return ort


class CompactOCR:
    """Read printed pages with ONNX Runtime and no training dependencies."""

    _thermal = True
    _thermal_ink = 255 - np.rint(255 * (np.arange(256) / 255) ** 0.82).astype(np.uint8)

    def __init__(self, directory, *, scan=False, threads=1, receipt=False, field=False):
        ort = _runtime()
        directory = Path(directory)
        self.metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if self.metadata.get("format") not in {2, 3, 4, 5, 6} or tuple(self.metadata.get("roles", ())) not in {
            ROLES,
            PRINT_ROLES,
        }:
            raise ValueError("expected a compact document bundle")
        if threads < 1:
            raise ValueError("threads must be positive")
        self.threads = threads
        self.scan = scan
        self.receipt = receipt
        self.field = field
        self.multiple = 4
        options = ort.SessionOptions()
        options.add_session_config_entry("session.use_env_allocators", "1")
        options.enable_mem_pattern = False
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        names = ["detector", "reader", "layout"]
        if self.metadata["format"] >= 3:
            names.append("direction")
        if self.metadata.get("router"):
            names.append("router")
        for name in names:
            model = ort.InferenceSession(
                str(directory / (name + ".onnx")), sess_options=options, providers=["CPUExecutionProvider"]
            )
            if name == "detector" and len(model.get_outputs()) != min(3, self.metadata["format"] - 1):
                raise ValueError("detector outputs do not match metadata.json")
            if name == "reader" and ("profile" in {i.name for i in model.get_inputs()}) != (
                self.metadata["format"] >= 5
            ):
                raise ValueError("reader inputs do not match metadata.json")
            setattr(self, name, model)

    def _run(self, name, *, skip_upright=False, **inputs):
        model = getattr(self, name)
        if skip_upright:
            return None, *model.run([o.name for o in model.get_outputs()[1:]], inputs)
        return model.run(None, inputs)

    def recognize(self, image, boxes, batch_size=16, *, quads=None, min_confidence=0):
        labels = self._recognize(image, boxes, batch_size, quads)
        return [t if score >= (min_confidence or 0) else "" for t, score in labels]

    def _recognize(self, image, boxes, batch_size=16, quads=None):
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        if isinstance(image, Image.Image):
            image = _contrast(image)
        gray = np.asarray(image)
        height, width = gray.shape
        printed = (
            self.metadata.get("fine_print")
            and not self.field
            and (self.receipt or (quads is None and width < height <= 1152 and len(boxes) >= 8))
        )

        def crop(i, box):
            if quads is not None:
                return rectified_strip(gray, quads[i])
            left, top, right, bottom = map(round, box)
            pad = round((bottom - top) * 0.06)
            pixels = gray[max(0, top) : max(0, bottom), max(0, left - pad) : max(0, right + pad)]
            if not pixels.size:
                raise ValueError("line box must overlap the image")
            h, w = pixels.shape
            if not printed or (span := int(np.ptp(pixels))) <= 24:
                return pixels
            paper = int(pixels.max())
            if h > 5 and w > 2 * h:
                # Discard form rules along either edge before fitting the ink.
                edge = max(2, h // 4)
                dark = pixels < paper - span // 3
                rules = np.flatnonzero(dark.sum(1) * 4 >= 3 * w)
                if len(rules):
                    pixels = pixels.copy()
                    pixels[: rules[rules < edge].max(initial=-1) + 1] = paper
                    pixels[rules[rules >= h - edge].min(initial=h) :] = paper
            if self.receipt and self._thermal:
                return self._thermal_ink[255 * (paper - pixels).astype(np.uint16) // span]
            return pixels

        crops = [
            fit(ink(crop(i, b), scan=self.scan), occupancy=0.81 if self.field else 0.86)[0] for i, b in enumerate(boxes)
        ]
        return self._read(crops, batch_size, printed=printed)

    def _read(self, crops, batch_size, *, plate=False, field=None, printed=False):
        alphabet = self.metadata["alphabet"]
        version = self.metadata["format"]
        level = self.field if field is None else field
        gain = (0.6 if self.receipt else 0.48) if printed else self.receipt
        profile = [gain, 0 if plate else level, plate] if version == 6 else [self.receipt]
        options = {"profile": np.float32(profile)} if version >= 5 else {}
        bonus = 0.8 if printed and self.receipt and self._thermal else 1.8 if field == 4 and not self.field else 0
        space = alphabet.index(" ") + 1 if bonus and " " in alphabet else 0
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1])
        texts = [("", 0.0)] * len(crops)
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            lengths = np.array([crops[i].shape[1] // 4 for i in ids], np.int64)
            width = int(lengths[-1]) * 4
            images = np.zeros((len(ids), 1, 32, width + (-width) % self.multiple), np.float32)
            for x, i in zip(images, ids, strict=True):
                x[0, :, : crops[i].shape[1]] = crops[i]
            images /= -127.5
            images += 1
            (logp,) = self._run("reader", images=images, lengths=lengths, **options)
            indices = logp.argmax(-1)
            if space:
                indices[logp[..., space] + bonus > logp.max(-1)] = space
            emitted = indices != 0
            emitted[1:] &= indices[1:] != indices[:-1]
            for j, (i, n) in enumerate(zip(ids, lengths, strict=True)):
                steps = np.flatnonzero(emitted[:n, j])
                seq = indices[steps, j]
                if len(seq):
                    texts[i] = "".join(alphabet[k - 1] for k in seq), float(np.exp(logp[steps, j, seq]).mean())
        return texts

    def _maps(self, gray, edge, skip_upright=False):
        size = tuple(max(1, round(dim * edge / max(gray.shape))) for dim in gray.shape[::-1])
        a = resize(gray, size, threads=self.threads)
        h, w = a.shape
        pixels = np.full((h + (-h % 8), w + (-w % 8)), 255, np.float32)
        pixels[:h, :w] = a
        pixels /= -255
        pixels += 1
        return a, self._run("detector", images=pixels[None, None], skip_upright=skip_upright)

    def _detect(self, gray, inverse, *, narrow=False, clear=False, textured=False):
        minimum = 640 if narrow and clear else 704
        edge = min(1152, max(minimum, 448 * max(gray.shape) // min(gray.shape))) if self.receipt else 1536
        size = gray.shape[::-1]
        aspect = size[0] / size[1]
        if self.field:
            edge = 768 if aspect < 2 else min(768, max(256, size[0])) if 3.7 <= aspect <= 5.5 else 400
            if textured and 1.1 < aspect < 2:
                edge = 320
        elif textured:
            edge = min(1200, max(960, *size))
        elif not self.receipt and aspect > 1 and self.metadata.get("signs"):
            edge = min(1536, max(768, size[0]))
        a, (prediction, *other) = self._maps(gray, edge, textured and not self.field)
        scenes = len(other) > 1 and other[1].shape[1] == 4
        if self.field and aspect < 2 and scenes and (other[1][0, 3] > 0).mean() > 0.125:
            a, (prediction, *other) = self._maps(gray, 400)
        h, w = a.shape
        normal = []
        if prediction is not None:
            # Mask the padded fringe so the three planes stay contiguous.
            out = prediction[0]
            out[0, h:] = out[0, :, w:] = -np.inf
            normal = decode_boxes(out[0], out[1:], size, valid=(h, w), receipt=narrow, clear=clear)
        if not other:
            return normal, None, [], None
        extra = other[0][0]
        extra[0, (h + 1) // 2 :] = extra[0, :, (w + 1) // 2 :] = -np.inf
        scale = np.array(size) / (w, h)
        codes = []
        if len(other) > 1:
            codes = locate_codes(other[1][0], a, size, inverse)
            # Upsampling small photos can blur wide bars. Keep the original text maps.
            if not self.field and not codes and max(gray.shape) <= 768:
                small, (_, _, symbols) = self._maps(gray, 320)
                codes = locate_codes(symbols[0], small, size, inverse)
        art = other[1][0, 2:] if scenes and not self.receipt else None
        return normal, (extra, scale), codes, art

    def _scene(self, lines, gray, art, scale, confidence):
        graphic, plate = art
        words = [_word(line.text, confidence[line.text, line.box]) for line in lines]
        dense = sum(words) >= 2
        if lines:
            boxes = np.asarray([line.box for line in lines], np.float32).reshape(-1, 2, 2)
            samples = np.mgrid[-1:2, -1:2].reshape(2, 9).T / 3
            coords = boxes.mean(1, keepdims=True) + samples * np.diff(boxes, axis=1)
            x, y = np.moveaxis((coords / scale).astype(int).clip(0, np.array(graphic.shape[::-1]) - 1), 2, 0)
            scores = graphic[y, x].max(1)
            threshold = -4 if self.field and self.metadata.get("signs") else -0.5
            lines = [
                line
                for line, score, word in zip(lines, scores, words, strict=True)
                if score <= (3.5 if dense else threshold)
                or (len(line.text) > 1 or line.text.isalnum() if dense else word)
            ]
        if dense or any(
            sum(map(str.islower, line.text)) >= (3 if confidence[line.text, line.box] >= 0.91 else 4) for line in lines
        ):
            return lines
        quads = list(_registration_boxes(plate, scale, gray.shape[::-1], self.field))

        def crop(q):
            a = rectified_strip(gray, q, (160, 32))
            lo, hi = float(a.min()), float(a.max())
            pixels = a - lo if 2 * np.median(a) < lo + hi else hi - a
            return np.rint(pixels * (255 / max(1, hi - lo))).astype(np.uint8)

        results = self._read([crop(q) for q in quads], 16, plate=True)
        for q, (text, score) in zip(quads, results, strict=True):
            valid = text.isascii() and text.isalnum() and text.isupper() and any(map(str.isdigit, text))
            if valid and 5 <= len(text) <= 9 and score >= 0.84:
                lines = _outside_codes(lines, [{"quad": q}], None)
                lines.append(
                    OrientedLine(text, bounds(q, gray.shape[::-1]), "plate", quad=tuple(map(tuple, q.tolist())))
                )
        return lines

    def _best(self, crops, counts, profile, threshold):
        readings = self._read([a for a, _ in crops], 16, field=profile)
        pairs = zip(readings, crops, strict=True)
        for size in counts:
            options = [
                (t, p, q) for (t, p), (_, q) in islice(pairs, size) if p >= threshold and sum(map(str.isalnum, t)) >= 3
            ]
            if options:
                votes = Counter(t for t, _, _ in options)
                text, _, box = max(options, key=lambda x: x[1] + 0.014 * votes[x[0]])
                yield text, box

    def _read_fields(self, bands, threshold):
        crops = [(fit(a, occupancy=k)[0], b) for a, b in bands for k in (0.81, 0.74, 0.69)]
        return self._best(crops, [3] * len(bands), 1, threshold)

    def _signs(self, gray, extra):
        h, w = gray.shape
        if self.field:
            q = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            quads = [q[[1, 2, 3, 0]], q[[3, 0, 1, 2]]] if h > w else [q]
        else:
            quads = regions(*extra, strong=3, signs=True)
        views = (
            [(0, 1, 1), (-0.12, 0.88, 1), (-0.26, 0.74, 1), (-0.32, 0.68, 1)]
            if self.field
            else [(0.09, 0.90, 1.05), (-0.05, 0.80, 0.95), (0.20, 0.97, 1.25)]
        )

        def words():
            for proposal in quads:
                # Limit how much FP32 rounding shifts the next crop.
                quad = proposal.round(2)
                _, _, w, h = axes(quad)
                if h >= 6 and 0.72 * h < w < 32 * h:
                    yield quad

        top = list(islice(words(), 64))
        if not top:
            return []
        if not self.field and self.metadata.get("rectify"):
            top = adjust(gray, top, lambda x: self._run("direction", images=x)[0])
        extra = min(20, 128 - 2 * len(top))
        counts = [len(views) if self.field or i < extra else 2 for i in range(len(top))]
        q = np.repeat(top, counts, axis=0)
        delta, size, stretch = np.array([view for n in counts for view in views[:n]]).T
        u, v, width, height = axes(q)
        x = u * ((1 + delta * height / width) / 2)[:, None]
        up = (delta > 0.15) & (u[:, 0] > 0.75 * width)
        v[up, 0] = 0
        v[up, 1] = height[up] * width[up] / u[up, 0]
        y = v * (size / 2)[:, None]
        insets = q.mean(1, keepdims=True) + np.stack((-x - y, x - y, x + y, y - x), 1)
        spans = 40 * stretch * np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)
        strips = rectified_strips(gray, insets, [(max(76, round(w)), 40) for w in spans])
        crops = [(sign_ink(a, self.field), q) for a, q in zip(strips, insets, strict=True)]
        if not self.field:
            crops = [(a, q) for a, q, _ in orient(crops, lambda x: self._run("direction", images=x)[0], views=counts)]
        inputs = [(fit(b)[0], q) for a, q in crops for b in ((a, 255 - a) if self.field else (a,))]
        # Both directions of a selected word compete for the same region.
        winners = self._best(inputs, [len(inputs)] if self.field else counts, 4, 0.62 if self.field else 0.76)
        return [OrientedLine(t, bounds(q, (w, h)), "body", quad=tuple(map(tuple, q.tolist()))) for t, q in winners]

    def _single(self, gray, art, *, textured=False):
        if gray.shape[1] <= gray.shape[0] or (art is not None and (art[0] > 0).mean() >= 0.1):
            return None
        data, box = native.ink_bounds(gray.tobytes(), gray.shape[::-1], True)
        w, h = box[2] - box[0], box[3] - box[1]
        central = box[0] <= gray.shape[1] / 4 and box[2] >= 0.75 * gray.shape[1]
        short = (
            self.metadata.get("signs")
            and not textured
            and 1.25 * h <= w < 4 * h
            and abs(box[0] + box[2] - gray.shape[1]) < h / 2
        )
        if (short or (central and w >= 4 * h)) and abs(box[1] + box[3] - gray.shape[0]) < h < 0.8 * gray.shape[0]:
            a = np.frombuffer(data, np.uint8).reshape(h, w)
            if (a[h // 4 : 3 * h // 4] > 85).any(1).all():
                result = next(self._read_fields([(a, tuple(box))], 0.85), None)
                if result and (short or len(result[0]) >= 4):
                    return result
        return None

    def _layout(self, features):
        # Bound intermediate feature maps on dense pages. Interleave the
        # groups so each sees lines across the page. Every pair is compared.
        n = len(features)
        if n <= 512:
            return self._run("layout", lines=features)
        groups = (n + 255) // 256
        roles = np.zeros((n, len(self.metadata["roles"])), np.float32)
        scores = np.zeros((n, n), np.float32)
        for i, j in combinations(range(groups), 2):
            ids = np.r_[i:n:groups, j:n:groups]
            logits, order = self._run("layout", lines=features[ids])
            roles[ids] += logits
            scores[np.ix_(ids, ids)] += order
        # Within-group pairs recur with each of the other groups.
        for i in range(groups):
            scores[i::groups, i::groups] /= groups - 1
        return roles / (groups - 1), scores

    def __call__(self, image):
        return self.read_with_codes(image)[0]

    def read_with_codes(self, image):
        """Locate text and code regions with the shared detector.

        Returns:
            Ordered OCR lines and a list of code regions in original image coordinates.
            Earlier checkpoints return an empty region list.
        """
        # Bound the working image before deskew exceeds the native warp limit.
        if max(image.size) > 65536 or image.width * image.height > 64 << 20:
            size = tuple(max(1, round(4096 * d / max(image.size))) for d in image.size)
            lines, codes = self.read_with_codes(image.resize(size, reducing_gap=2))
            scale = np.diag([image.width / size[0], image.height / size[1], 1])
            return _mapped(lines, image.size, scale, codes), codes
        if not self.metadata.get("router") or self.field or image.height < image.width:
            return self._read_page(image)
        page = image
        thumb = image.convert("L").resize((128, 128), Image.Resampling.LANCZOS)
        # A small receipt can be surrounded by scanner whitespace.
        left, top, right, bottom = thumb.point(lambda p: p < 238).getbbox() or (0, 0, 128, 128)
        if 21 <= right - left <= 89 and 21 <= bottom - top <= 109:
            w, h = image.size
            x, y = max(0, (left - 3) * w // 128), max(0, (top - 3) * h // 128)
            crop = image.crop((x, y, min(w, ((right + 3) * w + 127) // 128), min(h, ((bottom + 3) * h + 127) // 128)))
            if crop.height >= crop.width:
                page = crop
                thumb = page.convert("L").resize((128, 128), Image.Resampling.LANCZOS)
        gray = np.asarray(thumb, np.float32)
        paper = np.percentile(gray, 50, method="inverted_cdf")
        if not self.receipt:
            aspect = np.log(np.float32(page.height / page.width))
            score = self._run("router", images=gray[None, None] / 255, aspect=np.array([aspect]))[0][0]
            if not (
                score > 0
                or (aspect > 0.48 and score > -3)
                or (aspect > 0.25 and score > -1 and paper < 235 and (gray < paper - 10).mean() < 0.4)
            ):
                return self._read_page(image)
        reader = copy(self)  # Share weights but never leak the mode into the next call.
        reader.receipt = True
        reader._thermal = paper >= 240 or page.height >= 2 * page.width
        lines, codes = reader._read_page(page)
        if page is not image:
            lines = _mapped(lines, image.size, np.array([[1, 0, x], [0, 1, y]]), codes)
        return lines, codes

    def _read_page(self, image):
        textured = False
        if self.metadata["format"] == 6 and not self.receipt:
            sample = np.asarray(image.resize((64, 64), Image.Resampling.NEAREST).convert("L"), np.int16)
            lo, bg, hi = np.percentile(sample, [1, 50, 99])
            flat = (abs(sample - bg) < 10).sum()
            photo = (
                image.width * 4 > 5 * image.height
                and bg < 207
                and flat < 3000
                and hi - lo > 90
                and (abs(np.diff(sample.ravel())) >= 10).sum() >= 1200
            )
            dark = flat < 1740 and bg < 138 and 2 * bg < hi + lo + 24
            textured = self.metadata.get("signs") and hi - lo > 30 and (flat < 3240 if self.field else photo or dark)
            if hi - lo > 30 and flat > 3000 and 48 <= image.height <= 960 and 128 <= image.width <= 2048:
                gray = np.asarray(image.convert("L"))
                boxes = _panel(gray, bg, max(10, (hi - lo) / 4))
                if boxes:
                    bands = [(ink(gray[y:b, x:r], scan=True), (x, y, r, b)) for x, y, r, b in boxes]
                    readings = self._read_fields(bands, 0.7)
                    panel = [Line(t, b, "body") for t, b in readings]
                    if len(panel) == len(boxes):
                        return panel, []
        image = image.convert("L") if textured and not self.field else _contrast(image, field=self.field)
        source, inverse = (
            deskew(image, self.threads, field=self.field)
            if (self.scan and not textured) or self.field
            else (image, None)
        )
        narrow = self.receipt and bool(self.metadata.get("register"))
        image = _local_paper(source) if narrow or (self.receipt and self.metadata.get("router")) else source
        gray = np.asarray(image)
        boxes, extra, codes, art = self._detect(gray, inverse, narrow=narrow, clear=image is source, textured=textured)
        if self.field and not codes and (single := self._single(gray, art, textured=textured)):
            text, box = single
            return [Line(text, original_box(box, inverse, image.size) if inverse is not None else box, "body")], []
        if textured and (not self.field or (not codes and max(image.size) < 10 * min(image.size))):
            plates = self._scene([], gray, art, 8 * extra[1], {}) if (art[1] > 0).any() else []
            words = [] if self.field and plates else self._signs(gray, extra)
            if words or plates or not self.field:
                visible = _outside_codes(words, [{"quad": p.quad} for p in plates], None)
                lines = self._order([], visible + plates, image.size)
                visible = _outside_codes(lines, codes, inverse)
                return _mapped(visible, image.size, inverse) if inverse is not None else visible, codes
        slip = (
            self.receipt and image.height > image.width and sum(r - x > image.width / 12 for x, _, r, _ in boxes) >= 12
        )
        boxes = merge_fragments(gray, boxes)
        columns = None if self.receipt else _columns(boxes, image.height)
        split = [part for box in boxes for part in _fields(gray, box)] if narrow else columns
        if split and len(split) <= 1500:
            boxes = split
        # A receipt can be upside down even when the detector finds horizontal rows.
        inverted = False
        if self.receipt and extra is not None:
            wide = (b for b in boxes if b[2] - b[0] > 4 * (b[3] - b[1]))
            samples = [
                (ink(gray[y:d, x:r], scan=True), corners(Line("", (x, y, r, d), ""))) for x, y, r, d in islice(wide, 8)
            ]
            votes = orient(samples, lambda x: self._run("direction", images=x)[0])
            inverted = sum(s[:4].argmax() == 3 for _, _, s in votes) > max(1, len(votes) // 2)
            if inverted:
                w, h = image.size
                gray = gray[::-1, ::-1]
                boxes = [(w - r, h - d, w - x, h - y) for x, y, r, d in boxes]
                turn = np.array([[-1, 0, w], [0, -1, h], [0, 0, 1]])
                inverse = turn if inverse is None else inverse @ turn
        additions, scene = [], False
        if extra is not None and not (slip or inverted):
            boxes, additions, scene = select(
                gray,
                boxes,
                *extra,
                lambda x: self._run("direction", images=x)[0],
                lambda pixels: self._read([fit(a)[0] for a in pixels], 16),
                field=self.field,
                receipt=self.receipt,
                with_scores=True,
            )
        scored = [(Line(t, b, ""), p) for b, (t, p) in zip(boxes, self._recognize(gray, boxes), strict=True) if t]
        lines = [line for line, p in scored if p >= (0.92 if scene else 0.7)]
        tilted = [
            (OrientedLine(t, bounds(q, image.size), "body", quad=tuple(map(tuple, q.tolist()))), p)
            for (t, p), q in additions
        ]
        if codes and self.metadata["format"] == 6:
            reliable = [line for line, p in scored + tilted if _word(line.text, p)]
            codes = [c for c in codes if len(_outside_codes(reliable, [c], inverse)) == len(reliable)]
        lines = _outside_codes(lines, codes, inverse)
        rotated = _outside_codes([line for line, _ in tilted], codes, inverse)
        if scene:
            # Uncovered upright boxes also pick up isolated bars and punctuation.
            rotated.extend(line for line in lines if sum(map(str.isalnum, line.text)) >= 2)
            lines = []
        ordered = self._order(lines, rotated, image.size, columns=columns is not None and not rotated)
        if art is not None:
            confidence = {(line.text, line.box): p for line, p in scored + tilted}
            ordered = self._scene(ordered, gray, art, 8 * extra[1], confidence)
        if inverse is None and (art is not None or not rotated):
            return ordered, codes
        if not rotated and art is None and not inverted:
            return [replace(line, box=original_box(line.box, inverse, image.size)) for line in ordered], codes
        return _mapped(ordered, image.size, inverse), codes

    def _order(self, lines, rotated, size, *, columns=False):
        if not lines:
            weights = self.metadata.get("scene_order")
            if weights and 1 < len(rotated) <= 512:
                pairs = order_features([corners(line) for line in rotated], size)
                scores = pairs[..., : len(weights)] @ np.asarray(weights, np.float32)
                return [rotated[i] for i in reading_order(scores)]
            return rotated
        # Outer margin labels stay out of paragraph and table layout.
        margin = []
        if rotated:
            left = min(line.box[0] for line in lines)
            right = max(line.box[2] for line in lines)
            for line in rotated:
                q = corners(line)
                dx, dy = abs(q[1] - q[0])
                (lines if dx > dy or left < q[:, 0].mean() < right else margin).append(line)
        if self.receipt:
            # Keep each price beside its label without predicting document layout.
            return [
                replace(c, role="cell", row=i, column=j) if len(row) > 1 else replace(c, role="body")
                for i, row in enumerate(_rows(lines))
                for j, c in enumerate(row)
            ] + margin

        def features(items):
            # Anchor vertical headings at the bottom of their row.
            def box(line):
                x, y, r, b = line.box
                return (x, max(y, b - (r - x)), r, b) if isinstance(line, OrientedLine) else line.box

            return layout_inputs([box(line) for line in items], [line.text for line in items], size)

        names = self.metadata["roles"]
        if columns:
            n = len(lines)
            ids = [i for i in range(n) if i < 8 or i >= n - 8 or i % max(1, n // 24) == 0]
            roles, _ = self._layout(features([lines[i] for i in ids]))
            labels = [names[r] for r in roles.argmax(1)]
            if 2 * labels.count("cell") < len(ids):
                edges = {i: r for i, r in zip(ids, labels, strict=True) if r != "cell" and (i < 8 or i >= n - 8)}
                return [replace(line, role=edges.get(i, "body")) for i, line in enumerate(lines)]
        roles, scores = self._layout(features(lines))
        labeled = [replace(line, role=names[r]) for line, r in zip(lines, roles.argmax(1), strict=True)]
        return order_lines(labeled, scores) + margin


def _registration_boxes(plane, scale, size, field):
    if field and 3.7 <= size[0] / size[1] <= 5.5 and plane.max() > 0:
        yield np.array([[0, 0], [size[0], 0], size, [0, size[1]]])
        return
    active = np.flatnonzero(plane >= 0).astype(np.int32)
    for group in native.components(active, plane.shape[::-1]):
        if len(group) < 24:
            continue
        scores = plane.ravel()[group]
        close = field and len(group) * 6 > plane.size
        if scores.max() < (2 if field else 4) or scores.mean() < (1.15 if close else 2.1):
            continue
        points = np.column_stack(np.divmod(group, plane.shape[1])[::-1]) + 0.5
        center = points.mean(0)
        x, y = (points - center).T
        slope = (x @ y) / max(0.001, x @ x)
        w, h = np.sqrt(12 * np.array([x.var(), (y - slope * x).var()]) + 1)
        if 2.45 <= w / h <= 6.4 and abs(slope) < 0.4 and len(group) > 0.83 * w * h:
            center[1] -= 0.04 * h
            u, v = np.array([1, slope]) * (0.51 * w), np.array([0, 0.50 * h])
            yield (center + np.array([-u - v, u - v, u + v, v - u])) * scale


def _code_edges(gray, x, y, qr, side):
    # Double the gradient angle so opposite edges vote together, then
    # double it again to check the two perpendicular axes of a QR grid.
    h, w = gray.shape
    offset = np.mgrid[1:8:2, 1:8:2].reshape(2, 1, -1)
    i, j = 8 * np.stack((y, x))[:, :, None] + offset
    valid = (i + 1 < h) & (j + 1 < w)
    i, j = i[valid], j[valid]
    dx = gray[i, j + 1].astype(float) - gray[i, j - 1]
    dy = gray[i + 1, j].astype(float) - gray[i - 1, j]
    energy = dx * dx + dy * dy
    total = energy.sum()
    u, v = dx * dx - dy * dy, 2 * dx * dy
    axis = u.sum() + 1j * v.sum()
    aligned = abs(axis)
    if not qr:
        # The gradient across the bars must run along the longer edge.
        return aligned > 0.75 * total and (side is None or (axis * complex(*side).conjugate() ** 2).real > 0)
    if not total or aligned > 0.45 * total:
        return False
    grid = abs(((u + 1j * v) ** 2 / (energy + 1)).sum())
    if side is not None and len(x) < 0.6 * (side @ side):
        return grid > 0.3 * total + aligned
    # The module grid can be finer than the sampling step on small symbols.
    return len(x) < 36 or grid > 0.3 * total


def locate_codes(maps, gray, size, inverse=None):
    # Fit the tightest rectangle over quarter-turn-equivalent axes. Using
    # the long principal axis alone is unstable for square QR codes.
    angles = np.deg2rad(np.arange(0, 90, 5))
    axes = np.stack((np.cos(angles), np.sin(angles)))
    normals = np.stack((-axes[1], axes[0]))
    scale = 8 * np.array(size) / gray.shape[::-1]
    codes = []
    fine = len(maps) == 4 and max(size) > 768 and max(gray.shape) == 1536
    cells, peak = (8, 5.5) if fine else (12, 6.5)
    for kind, plane in zip(("barcode", "qr"), maps[:2], strict=True):
        qr = kind == "qr"
        active = np.flatnonzero(plane >= -1).astype(np.int32)
        for group in native.components(active, plane.shape[::-1]):
            if len(group) < cells:
                continue
            scores = plane.ravel()[group]
            # Weak cells bridge damage. Fit the outline to the stronger cells.
            ids = np.asarray(group)[scores >= 0]
            if len(ids) < cells or scores.max() < peak:
                continue
            y, x = np.divmod(ids, plane.shape[1])
            points = np.column_stack((x, y)) + 0.5
            u, v = points @ axes, points @ normals
            w, h = np.ptp(u, axis=0) + 1, np.ptp(v, axis=0) + 1
            i = (w * h).argmin()
            width, height = w[i], h[i]
            compact = fine and (not qr or len(group) <= 16) and len(ids) > 0.8 * width * height
            if scores.mean() < (4.5 if len(group) < 64 and not compact else 2.5 if qr else 3):
                continue
            if len(maps) == 4 and not qr and max(width, height) < 1.4 * min(width, height):
                continue
            if len(ids) < 0.5 * width * height or max(width, height) > (1.9 if qr else 10) * min(width, height):
                continue
            a, b = axes[:, i], normals[:, i]
            side = a * width if width > height else b * height
            if not _code_edges(gray, x, y, qr, side if len(maps) == 4 else None):
                continue
            center = a * (u[:, i].min() + u[:, i].max()) / 2 + b * (v[:, i].min() + v[:, i].max()) / 2
            # Include a border of paper around the QR modules.
            if qr:
                width *= 1.18
                height *= 1.18
            dx, dy = a * width / 2, b * height / 2
            quad = (center + np.array([-dx - dy, dx - dy, dx + dy, dy - dx])) * scale
            if inverse is not None:
                quad = project(quad, inverse)
            quad = quad.clip(0, size)
            codes.append({"kind": kind, "box": bounds(quad, size), "quad": quad.tolist()})
    return sorted(codes, key=lambda item: (item["box"][1], item["box"][0]))


def add_modes(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--field", action="store_true", help="read a selected label or short block at a smaller scale")
    mode.add_argument(
        "--receipt", action="store_true", help="use receipt scale and thermal print corrections when available"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scan", action="store_true", help="correct paper shading, mild tilt and page perspective")
    add_modes(parser)
    parser.add_argument(
        "--codes", action="store_true", help="require code localization and print JSON without --output"
    )
    parser.add_argument("--body-only", action="store_true", help="omit running headers and footers in Markdown")
    parser.add_argument("--output", type=Path, help="write JSON with boxes, roles, text and Markdown")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    options = {"scan": args.scan, "receipt": args.receipt, "field": args.field}
    if args.checkpoint.is_dir():
        if args.device != "cpu":
            parser.error("the ONNX bundle uses CPU inference")
        ocr = CompactOCR(args.checkpoint, threads=args.threads, **options)
    else:
        import torch  # noqa: PLC0415

        from references.recognition.ocr import DocumentOCR  # noqa: PLC0415

        torch.set_num_threads(args.threads)
        ocr = DocumentOCR(args.checkpoint, args.device, **options)
    if args.codes and ocr.metadata["format"] < 4:
        parser.error("--codes requires a checkpoint with a trained code head (format 4 or later)")
    with Image.open(args.image) as image:
        ImageOps.exif_transpose(image, in_place=True)
        lines, codes = ocr.read_with_codes(image)
    result = {
        "width": image.width,
        "height": image.height,
        "lines": [
            dict(asdict(line), angle=line.angle, mirrored=line.mirrored)
            if isinstance(line, OrientedLine)
            else asdict(line)
            for line in lines
        ],
        "text": "\n".join(line.text for line in lines),
        "markdown": markdown(lines, body_only=args.body_only),
    }
    if ocr.metadata["format"] >= 4:
        result["codes"] = codes
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False) if args.codes and not args.output else result["markdown"])


if __name__ == "__main__":
    main()
