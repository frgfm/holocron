# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Read page images with the synthetic document checkpoint."""

import argparse
import json
from dataclasses import asdict, replace
from functools import cache
from itertools import combinations, groupby
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageOps

from references.recognition.documents import ROLES, Line

UNIT = 8.0
PRINT_ROLES = (*ROLES, "header")


def table_cells(cells):
    # Cluster baselines before finding the columns.
    scale = median(c.box[3] - c.box[1] for c in cells)
    rows = []
    for cell in sorted(cells, key=lambda c: c.box[3]):
        if not rows or cell.box[3] - rows[-1][0].box[3] > scale * 0.65:
            rows.append([])
        rows[-1].append(cell)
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

    return [
        replace(cell, row=i, column=column(cell.box))
        for i, row in enumerate(rows)
        for cell in sorted(row, key=lambda c: c.box[0])
    ]


def order_lines(lines, scores):
    # Legacy checkpoints use the expected number of successors.
    order = (
        reading_order(scores)
        if isinstance(scores, np.ndarray)
        else scores.sigmoid().sum(-1).argsort(descending=True, stable=True).tolist()
    )
    ordered = [lines[i] for i in order]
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


def _skew(pixels):
    # Collapse the page to narrow strips before searching for the angle. A
    # vertical shear preserves row sums for small angles. Score each half of
    # the page separately so two columns need not share a baseline.
    h, w = pixels.shape
    scale = 1024 / max(h, w)
    sample = cv2.resize(pixels, (max(1, round(w * scale)), max(1, round(h * scale))))
    h, w = sample.shape
    sample = sample[h // 20 : h - h // 20, w // 20 : w - w // 20]
    h, w = sample.shape
    edges = cv2.morphologyEx(sample, cv2.MORPH_GRADIENT, np.ones((3, 1), np.uint8))
    strips = cv2.resize(edges, (48, h), interpolation=cv2.INTER_AREA)

    def score(angle):
        delta = np.deg2rad(angle) * w / 48
        warp = np.float32([[1, 0, 0], [-delta, 1, delta * 24]])
        projected = cv2.warpAffine(strips, warp, (48, h))
        rows = cv2.reduce(projected.reshape(2 * h, 24), 1, cv2.REDUCE_SUM, dtype=cv2.CV_32F).ravel()
        return rows @ rows

    center = max(range(-6, 7), key=lambda k: score(k / 2)) * 4
    best, angle = max((score(k / 8), k / 8) for k in range(max(-24, center - 4), min(24, center + 4) + 1))
    return angle if best > 1.015 * score(0) else 0


def _sheet(pixels):
    # Require four visible edges and a perspective distortion. A rectangular
    # border alone is common in tables and should not trigger a page crop.
    h, w = pixels.shape
    scale = 768 / max(w, h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(pixels, size)
    edges = cv2.Canny(cv2.GaussianBlur(small, (3, 3), 0.65), 25, 90)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    border = max(contours, key=cv2.contourArea, default=None)
    if border is None or cv2.contourArea(border) < 0.64 * small.size:
        return None
    quad = cv2.approxPolyDP(border, 0.015 * cv2.arcLength(border, True), True)
    if len(quad) != 4:
        return None
    corners = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    points = quad[:, 0] / size
    points = points[np.argmin(np.square(points[:, None] - corners).sum(-1), axis=0)]
    # The diagonals of an affine image of a rectangle share a midpoint.
    if np.max(abs(points - corners)) > 0.2 or np.max(abs(points[0] + points[2] - points[1] - points[3])) < 0.012:
        return None
    dims = np.float32([w, h])
    return cv2.getPerspectiveTransform((0.02 + 0.96 * corners) * dims, np.float32(points) * dims)


def deskew(image):
    pixels = np.asarray(image)
    inverse = _sheet(pixels)
    if inverse is not None:
        flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
        upright = cv2.warpPerspective(pixels, inverse, image.size, flags=flags, borderValue=255)
        return Image.fromarray(upright), inverse
    angle = _skew(pixels)
    if not angle:
        return image, None
    matrix = cv2.getRotationMatrix2D((image.width / 2, image.height / 2), angle, 1)
    rotated = cv2.warpAffine(pixels, matrix, image.size, flags=cv2.INTER_CUBIC, borderValue=255)
    return Image.fromarray(rotated), cv2.invertAffineTransform(matrix)


def original_box(box, inverse, size):
    left, top, right, bottom = box
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32)
    transform = cv2.perspectiveTransform if inverse.shape[0] == 3 else cv2.transform
    points = transform(corners[None], inverse)[0]
    start = np.clip(np.floor(points.min(0)), 0, np.array(size) - 1).astype(int)
    end = np.clip(np.ceil(points.max(0)), start + 1, size).astype(int)
    return (*start.tolist(), *end.tolist())


def decode_boxes(probability, offsets, size, threshold=0.5, *, compact=False):
    h, w = probability.shape
    sx, sy = size[0] / w, size[1] / h
    _, labels, stats, _ = cv2.connectedComponentsWithStats((probability >= threshold).astype(np.uint8))
    boxes = []
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if area < (9 if compact else 5):
            continue
        dy, dx = np.where(labels[y : y + height, x : x + width] == index)
        ys, xs = dy + y, dx + x
        # Each center pixel votes for both boundaries, even across spaces.
        upper, lower = offsets[:, ys, xs]
        if compact:
            if probability[ys, xs].max() < 2.2:
                continue
            upper, lower = UNIT * np.logaddexp(0, upper), UNIT * np.logaddexp(0, lower)
        top = np.median(ys + 0.5 - upper)
        bottom = np.median(ys + 0.5 + lower)
        if compact and width < 0.4 * (bottom - top):
            continue
        pad = (bottom - top) * 0.12
        box = (
            max(0, round((x - pad) * sx)),
            max(0, round(top * sy)),
            min(size[0], round((x + width + pad) * sx)),
            min(size[1], round(bottom * sy)),
        )
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append(box)
    return boxes


def merge_fragments(gray, boxes):
    # A long dash can break a center strip in two. Rejoin adjacent fragments
    # only if the underlying pixels show no column-sized gap between them.
    if len(boxes) < 2:
        return boxes
    left, top, right, bottom = np.asarray(boxes).T
    height = bottom - top
    mid = (top + bottom) * 0.5
    gap = left - right[:, None]
    wide = right - left > 2 * height
    adjacent = (gap >= -0.25 * height) & (gap <= height) & wide & wide[:, None]
    adjacent &= abs(mid[:, None] - mid) < 0.18 * height
    adjacent &= abs(height[:, None] - height) < 0.35 * height
    merged = dict(enumerate(boxes))
    for i, j in sorted(zip(*np.where(adjacent), strict=True), key=lambda pair: -left[pair[0]]):
        if j not in merged:
            continue
        x, pad = (right[i] + left[j]) // 2, round(0.77 * height[j])
        strip = gray[max(top[i], top[j]) : min(bottom[i], bottom[j]), x - pad : x + pad]
        if np.median(strip) < 127:
            strip = 255 - strip
        lo, hi = cv2.minMaxLoc(strip)[:2]
        active = (strip < (lo + hi) / 2).any(0)
        if np.diff(np.flatnonzero([True, *active, True])).max() <= np.ceil(0.4 * height[j]) + 1:
            x0, y0, _, y1 = merged[i]
            _, t, r, b = merged.pop(j)
            merged[i] = (x0, min(y0, t), r, max(y1, b))
    return list(merged.values())


def rectified_strip(image, quad, *, rng=None):
    points = np.array(quad, np.float32)
    sides = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    w = max(1, round(float((sides[1] + sides[3]) / 2)))
    h = max(1, round(float((sides[0] + sides[2]) / 2)))
    if rng is not None:
        # Simulate imperfect detector corners during training only.
        scale = min(h * 0.08, w * 0.06)
        points += np.array([[rng.uniform(-scale, scale), rng.uniform(-scale, scale)] for _ in range(4)], np.float32)
    x, y = np.floor(points.min(0)).astype(int)
    end, base = np.ceil(points.max(0)).astype(int)
    # Crop first so a batch of short strings never copies a full page per string.
    crop = np.asarray(image.crop((x - 2, y - 2, end + 2, base + 2)).convert("L"))
    points -= [x - 2, y - 2]
    target = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    transform = cv2.getPerspectiveTransform(points, target)
    return Image.fromarray(cv2.warpPerspective(crop, transform, (w, h), flags=cv2.INTER_CUBIC, borderValue=255))


def ink(image, *, scan=False):
    """Stretch foreground contrast, invert dark paper, and trim empty margins.

    Returns:
        uint8 coverage with black representing the paper
    """
    a = np.asarray(image)
    hist = cv2.calcHist([a], [0], None, [256], [0, 256]).ravel().cumsum()
    low, mid, high = np.searchsorted(hist, a.size * np.array([0.02, 0.5, 0.98])).tolist()
    if high - low < 6:
        low, high = 0, 255
    if high - mid > 2 * (mid - low):
        a = 255 - a
        low, mid, high = 255 - high, 255 - mid, 255 - low
    if scan and len(a) > 32:
        # Suppress paper shading before downsampling. Small glyphs need
        # the full range to preserve their faint strokes.
        high = min(high, mid + max(2, (mid - low) // 16))
    lut = (high - np.arange(256, dtype=np.float32)) * (255 / (high - low))
    a = cv2.LUT(a, lut.clip(0, 255).astype(np.uint8))
    x, y, w, h = cv2.boundingRect(cv2.threshold(a, 85, 255, cv2.THRESH_BINARY)[1])
    return a[y : y + h, x : x + w] if h else a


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
    return cv2.warpAffine(coverage, transform, (padded, 32)), sx


def layout_inputs(boxes, texts, size):
    features = [
        [
            len(t) / 40,
            sum(c.isdigit() for c in t) / max(1, len(t)),
            sum(c.isupper() for c in t) / max(1, len(t)),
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

    # The three sessions run one at a time. Starting the shared arena at
    # 64 MiB avoids retaining several smaller blocks as page sizes change.
    cpu = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
    ort.create_and_register_allocator(cpu, ort.OrtArenaCfg(0, 0, 64 << 20, -1))
    return ort


class CompactOCR:
    """Read printed pages with three ONNX sessions and no training dependencies."""

    def __init__(self, directory, *, scan=False, threads=1):
        ort = _runtime()
        directory = Path(directory)
        self.metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if self.metadata.get("format") != 2 or tuple(self.metadata.get("roles", ())) not in {ROLES, PRINT_ROLES}:
            raise ValueError("expected a compact document bundle")
        if threads < 1:
            raise ValueError("threads must be positive")
        self.scan = scan
        self.multiple = 4
        options = ort.SessionOptions()
        options.add_session_config_entry("session.use_env_allocators", "1")
        options.enable_mem_pattern = False
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        for name in ("detector", "reader", "layout"):
            model = ort.InferenceSession(
                str(directory / (name + ".onnx")), sess_options=options, providers=["CPUExecutionProvider"]
            )
            setattr(self, name, model)

    def _run(self, name, **inputs):
        return getattr(self, name).run(None, inputs)

    def recognize(self, image, boxes, batch_size=16, *, quads=None, min_confidence=0):
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        alphabet = self.metadata["alphabet"]
        crops = []
        if quads is None:
            gray = np.asarray(image.convert("L") if isinstance(image, Image.Image) and image.mode != "L" else image)
        for i, box in enumerate(boxes):
            if quads is not None:
                crop = rectified_strip(image, quads[i])
            else:
                left, top, right, bottom = map(round, box)
                pad = round((bottom - top) * 0.06)
                crop = gray[max(0, top) : max(0, bottom), max(0, left - pad) : max(0, right + pad)]
                if not crop.size:
                    raise ValueError("line box must overlap the image")
            crops.append(fit(ink(crop, scan=self.scan))[0])
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1])
        texts = [""] * len(crops)
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            lengths = np.array([crops[i].shape[1] // 4 for i in ids], np.int64)
            width = int(lengths[-1]) * 4
            images = np.zeros((len(ids), 1, 32, width + (-width) % self.multiple), np.float32)
            for x, i in zip(images, ids, strict=True):
                x[0, :, : crops[i].shape[1]] = crops[i]
            images /= -127.5
            images += 1
            (logp,) = self._run("reader", images=images, lengths=lengths)
            indices = logp.argmax(-1)
            emitted = indices != 0
            emitted[1:] &= indices[1:] != indices[:-1]
            for j, (i, n) in enumerate(zip(ids, lengths, strict=True)):
                steps = np.flatnonzero(emitted[:n, j])
                seq = indices[steps, j]
                if len(seq) and (not min_confidence or np.exp(logp[steps, j, seq]).mean() >= min_confidence):
                    texts[i] = "".join(alphabet[k - 1] for k in seq)
        return texts

    def _detect(self, gray):
        size = tuple(max(1, round(dim * 1536 / max(gray.shape))) for dim in gray.shape[::-1])
        a = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        h, w = a.shape
        padded = cv2.copyMakeBorder(a, 0, -h % 8, 0, -w % 8, cv2.BORDER_CONSTANT, value=255)
        pixels = padded.astype(np.float32)
        pixels /= -255
        pixels += 1
        (prediction,) = self._run("detector", images=pixels[None, None])
        out = prediction[0, :, :h, :w]
        return decode_boxes(out[0], out[1:], gray.shape[::-1], threshold=-1.1, compact=True)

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
        if image.mode != "L":
            image = image.convert("L")
        image, inverse = deskew(image) if self.scan else (image, None)
        gray = np.asarray(image)
        boxes = merge_fragments(gray, self._detect(gray))
        texts = self.recognize(gray, boxes, min_confidence=0.7)
        boxes = [box for box, text in zip(boxes, texts, strict=True) if text]
        if not boxes:
            return []
        texts = list(filter(None, texts))
        roles, scores = self._layout(layout_inputs(boxes, texts, image.size))
        names = self.metadata["roles"]
        lines = [Line(t, b, names[r]) for t, b, r in zip(texts, boxes, roles.argmax(1), strict=True)]
        ordered = order_lines(lines, scores)
        if inverse is not None:
            ordered = [replace(line, box=original_box(line.box, inverse, image.size)) for line in ordered]
        return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scan", action="store_true", help="correct paper shading, mild tilt and page perspective")
    parser.add_argument("--body-only", action="store_true", help="omit running headers and footers in Markdown")
    parser.add_argument("--output", type=Path, help="write JSON with boxes, roles, text and Markdown")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    cv2.setNumThreads(1)
    if args.checkpoint.is_dir():
        if args.device != "cpu":
            parser.error("the ONNX bundle uses CPU inference")
        ocr = CompactOCR(args.checkpoint, threads=args.threads, scan=args.scan)
    else:
        import torch  # noqa: PLC0415

        from references.recognition.ocr import DocumentOCR  # noqa: PLC0415

        torch.set_num_threads(args.threads)
        ocr = DocumentOCR(args.checkpoint, args.device, scan=args.scan)
    with Image.open(args.image) as source:
        ImageOps.exif_transpose(source, in_place=True)
        image = source.convert("L")
    lines = ocr(image)
    result = {
        "width": image.width,
        "height": image.height,
        "lines": [asdict(line) for line in lines],
        "text": "\n".join(line.text for line in lines),
        "markdown": markdown(lines, body_only=args.body_only),
    }
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["markdown"])


if __name__ == "__main__":
    main()
