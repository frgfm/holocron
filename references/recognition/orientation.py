# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Fit a line axis to each connected strip and recover its reading direction."""

import holocron_print as native
import numpy as np
from PIL import Image

from synthetic.imaging import inverse, perspective, warp

# Reversing the along/across axes moves both the pixels and their corners.
_CORNERS = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [3, 2, 1, 0], [2, 3, 0, 1]])


def rectified_strip(image, quad, output=None):
    # Keep array inputs as arrays so many crops can share the same page pixels.
    return next(rectified_strips(image, [quad], [output] if output else None))


def rectified_strips(image, quads, sizes=None):
    if not len(quads):
        return
    # Clip before cropping. Pillow fills out-of-page pixels with black.
    pil = isinstance(image, Image.Image)
    size = image.size if pil else image.shape[:2][::-1]
    points = np.asarray(quads, np.float32)
    if sizes is None:
        sides = np.linalg.norm(points - points[:, [1, 2, 3, 0]], axis=2)
        sizes = np.maximum(1, np.rint((sides[:, :2] + sides[:, 2:]) * 0.5)).astype(int)
    lo = np.clip(np.floor(points.min(1)).astype(int) - 2, 0, np.subtract(size, 1))
    hi = np.clip(np.ceil(points.max(1)).astype(int) + 2, lo + 1, size)
    target = np.float32(sizes)[:, None] * np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    # Quads describe pixel edges. The sampler maps integer pixel centers.
    # Without the half-pixel translation a reflection loses the last column.
    maps = perspective(target - 0.5, points - lo[:, None].astype(np.float32) - 0.5)

    for start, end, matrix, output in zip(lo, hi, maps, sizes, strict=True):
        crop = (
            np.asarray(image.crop((*start, *end)).convert("L")) if pil else image[start[1] : end[1], start[0] : end[0]]
        )
        if crop.ndim == 3:
            crop = np.asarray(Image.fromarray(crop).convert("L"))
        pixels = warp(crop, matrix, tuple(output), border=255, cubic=True)
        yield Image.fromarray(pixels) if pil else pixels


def thumbnail(coverage, rng=None):
    # Sample the central characters at a common height, keeping their proportions.
    h, w = coverage.shape
    scale = (rng.uniform(11, 16) if rng else 14) / h
    sx = scale * (rng.uniform(0.8, 1.15) if rng else 1)
    mid = rng.uniform(0.25, 0.75) * w if rng and w * sx > 96 else w * 0.5
    slope = rng.uniform(-1.6, 1.6) / w if rng else 0
    shift = rng.uniform(-0.6, 0.6) if rng else 0
    matrix = np.float32([[sx, 0, 47.5 - sx * (mid - 0.5)], [slope, scale, 7.5 - scale * (h - 1) * 0.5 + shift]])
    return warp(coverage, inverse(matrix), (96, 16))


def regions(out, scale, *, strong=2.1, signs=False):
    # The long axis of the center pixels is more precise than an average
    # angle, especially on long lines. The learned axis handles short labels.
    active = np.flatnonzero(out[0] >= (1.3 if signs else -1.05)).astype(np.int32)
    groups = [g for g in native.components(active, out.shape[:0:-1]) if len(g) >= 3]
    if not groups:
        return
    lengths = np.fromiter(map(len, groups), np.intp)
    start = lengths.cumsum() - lengths
    ids = np.repeat(np.arange(len(groups)), lengths)
    y, x = np.divmod(np.concatenate(groups), out.shape[2])
    score, z, a, b = out[:, y, x]
    peak = np.maximum.reduceat(score, start)
    keep = np.flatnonzero(peak >= strong)
    if signs:
        keep = keep[(-peak[keep]).argsort(kind="stable")]
    # The two middle elements coincide for odd groups.
    z = z[np.lexsort((z, ids))]
    mid = start + lengths // 2
    height = 16 * np.exp(((z[mid] + z[mid - 1 + lengths % 2]) * 0.5).astype(float).clip(-3, 3))

    def total(value):
        return np.add.reduceat(value, start)

    center = np.stack((2 * total(x) / lengths + 1, 2 * total(y) / lengths + 1), 1)
    dx, dy = np.stack((x, y)) * 2 + 1 - center[ids].T
    xx, xy, yy = total(dx * dx), total(dx * dy), total(dy * dy)
    short = np.maximum(xx, yy) < 0.22 * lengths * height**2
    theta = np.where(short, np.arctan2(total(b) / lengths, total(a) / lengths), np.arctan2(2 * xy, xx - yy)) / 2
    theta[theta < -np.pi / 4] += np.pi
    snap = np.rint(theta / (np.pi / 2)) * (np.pi / 2)
    theta = np.where(abs(theta - snap) < np.deg2rad(2 if signs else 4), snap, theta)
    axis = np.stack((np.cos(theta), np.sin(theta)), 1)
    offsets = dx * axis[ids, 0] + dy * axis[ids, 1]
    left = axis * (np.minimum.reduceat(offsets, start) - 1 - 0.24 * height)[:, None]
    right = axis * (np.maximum.reduceat(offsets, start) + 1 + 0.24 * height)[:, None]
    v = axis[:, ::-1] * [-0.66, 0.66] * height[:, None]
    corners = np.stack((left - v, right - v, right + v, left + v), 1)
    yield from (center[:, None] + corners)[keep] * scale


def strip(image, quad, *, extend=False):
    raw = np.asarray(rectified_strip(image, quad))
    pixels, (x, y, r, b) = native.ink_bounds(raw.tobytes(), raw.shape[::-1], True)
    a, c, _, d = quad
    # A clipped accent or descender can change a letter. Extra paper is
    # helpful only at the ink boundary. Avoid pulling in a frame or another row.
    if extend and min(y, raw.shape[0] - b) <= 1 and min(raw.shape) >= 7:
        pad = (d - a) * 0.2
        wider = strip(image, quad + np.array([-pad, -pad, pad, pad]))
        if wider[0].shape[0] <= 1.25 * raw.shape[0]:
            return wider
    u, v = (c - a) / raw.shape[1], (d - a) / raw.shape[0]
    points = np.array([a + i * u + j * v for i, j in ((x, y), (r, y), (r, b), (x, b))])
    return np.frombuffer(pixels, np.uint8).reshape(b - y, r - x), points


def _flip(a, cls):
    return a[:: -1 if cls & 2 else 1, :: -1 if cls & 1 else 1]


def orient(candidates, model, *, views=None):
    if not candidates:
        return []
    # All views of a sign share one direction vote.
    crops = candidates
    if views is not None:
        candidates = [crops[i] for i in np.cumsum(views) - views]
    x = np.stack([thumbnail(a) for a, _ in candidates]).astype(np.float32)
    scores = model(x[:, None] / 255)[:, :5]
    if len(candidates) > 1:
        # A nearby parallel line can disambiguate a short number. Borrow
        # bounded evidence only from the closest line in the same column.
        q = np.stack([quad for _, quad in candidates])
        center = q.mean(1)
        axis = q[:, 1] - q[:, 0]
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        height = np.linalg.norm(q[:, 3] - q[:, 0], axis=1)
        votes = (scores[:, :4] - scores.max(1, keepdims=True)).clip(-5, 0)
        for i, u in enumerate(axis):
            delta = center - center[i]
            along = abs(delta @ u)
            across = abs(delta @ [-u[1], u[0]])
            h = np.maximum(height[i], height)
            near = (along < 0.82 * h) & (across > 0.72 * height[i]) & (across < 3.1 * h) & (abs(axis @ u) > 0.985)
            if near.any():
                j = np.where(near, along + across, np.inf).argmin()
                if votes[j].max() == 0:
                    row = scores[i, :4]
                    peak = row.max()
                    row += votes[j] if axis[j] @ u > 0 else votes[j, ::-1]
                    row += peak - row.max()
    valid = scores[:, 4] <= scores[:, :4].max(1) + 2.5
    for (a, quad), logits in zip(candidates, scores, strict=True):
        # A few symmetric digits can have two valid readings. Prefer a
        # conventional upright line if the pixels provide little evidence.
        direction = quad[1] - quad[0]
        if abs(direction[1]) < abs(direction[0]) * 0.12:
            logits[0] += 3 if a.shape[1] < a.shape[0] * 3 else 1.5
    poses = scores[:, :4].argmax(1)
    if views is not None:
        # Borrow the dominant flip only for uncertain parallel signs.
        gaps = np.diff(np.sort(scores[:, :4], axis=1)[:, -2:], axis=1).ravel()
        vertical = np.array([abs(q[1, 0] - q[0, 0]) < np.linalg.norm(q[1] - q[0]) * 0.65 for _, q in candidates])
        for side in (False, True):
            votes = np.bincount(poses[(vertical == side) & (gaps > 1)], minlength=4)
            votes[0] += 0 if side else 2
            poses[(vertical == side) & (gaps <= 10)] = votes.argmax()
        return [(_flip(a, cls), q[_CORNERS[cls]], None) for (a, q), cls in zip(crops, poses.repeat(views), strict=True)]
    return [
        (_flip(a, cls), quad[_CORNERS[cls]], logits)
        for (a, quad), logits, cls, keep in zip(candidates, scores, poses.tolist(), valid, strict=True)
        if keep
    ]


def _connected(image, point, axis, normal, width, height, gap):
    # A dotted leader can span several character widths. A blank column
    # gutter of the same size must not join two unrelated lines.
    start = point + axis * (width / 2)
    end = start + gap * axis
    shift = normal * (0.43 * height)
    gray = np.asarray(rectified_strip(image, [start - shift, end - shift, end + shift, start + shift]))
    hi = int(gray.max())
    contrast = hi - int(gray.min())
    occupied = gray.min(0) < hi - 0.33 * contrast
    return contrast >= 72 and np.diff(np.flatnonzero([True, *occupied, True])).max() <= 1.07 * height


def join(image, quads):
    # Gaps inside a wide reference number can break its center strip.
    # Join only fragments of similar height on a common local baseline.
    if len(quads) < 2:
        return quads
    q = np.asarray(quads)
    points = q.mean(1)
    axis = q[:, 1] - q[:, 0]
    width = np.linalg.norm(axis, axis=1)
    height = np.linalg.norm(q[:, 3] - q[:, 0], axis=1)
    u = axis / width[:, None]
    normal = np.column_stack((-u[:, 1], u[:, 0]))
    groups = np.arange(len(q))
    for i, center in enumerate(points):
        delta = points - center
        gap = delta @ u[i] - (width + width[i]) / 2
        ok = (gap > -0.62 * height[i]) & (gap < 4.2 * height[i]) & (abs(delta @ normal[i]) < 0.26 * height[i])
        single = (width < 1.4 * height) & (width[i] > 2.5 * height[i])
        ok &= (abs(height - height[i]) < 0.46 * height[i]) & ((u @ u[i] > 0.955) | single)
        for j in np.flatnonzero(ok & (groups != groups[i])):
            if gap[j] <= 1.1 * height[i] or _connected(image, center, u[i], normal[i], width[i], height[i], gap[j]):
                groups[groups == groups[j]] = groups[i]

    def combine(idx):
        if len(idx) == 1:
            return q[idx[0]]
        k = idx[width[idx].argmax()]
        axes = np.array([u[k], normal[k]])
        z = q[idx].reshape(-1, 2) @ axes.T
        a, b = z.min(0)
        c, d = z.max(0)
        return np.array([[a, b], [c, b], [c, d], [a, d]]) @ axes

    order = groups.argsort(kind="stable")
    cuts = np.flatnonzero(np.diff(groups[order])) + 1
    return [combine(idx) for idx in np.split(order, cuts)]


def _reconcile(quads, boxes):
    if len(quads) < 2:
        return quads
    q = np.array(quads)
    cx, cy = q.mean(1).T
    w, h = np.linalg.norm(q[:, [1, 3]] - q[:, :1], axis=2).T
    tilt = abs(q[:, 1, 1] - q[:, 0, 1]) / w
    keep = np.ones(len(q), bool)
    # A wider upright box can reconnect fragments of a single baseline.
    for x, y, r, b in boxes:
        height = b - y
        if r - x <= 3 * height:
            continue
        ids = np.flatnonzero((x < cx) & (cx < r) & (abs(cy - (y + b) / 2) < height * 0.24))
        if ids.size < 2:
            continue
        k = ids[w[ids].argmax()]
        aligned = (tilt[ids] < 0.12) | (w[ids] < 1.5 * height)
        good = keep[ids] & aligned & (h[ids] > 0.6 * height) & (h[ids] < 1.5 * height)
        if tilt[k] < 0.07 and w[k] < (r - x) * 0.85 and good.all():
            q[k] = [[x, y], [r, y], [r, b], [x, b]]
            keep[ids] = False
            keep[k] = True
    # Short digits inherit the axis of the other labels in their column.
    for i in np.flatnonzero(keep & (tilt > 0.97) & (w < 1.45 * h)):
        dy = abs(cy - cy[i])
        column = keep & (tilt < 0.12) & (abs(cx - cx[i]) < 0.52 * h[i])
        same = column & (dy > h[i]) & (dy < 9 * h[i]) & (abs(h - w[i]) < 0.5 * h[i])
        if same.sum() >= 2:
            q[i] = q[i, [3, 0, 1, 2]]
    return q[keep]


def select(image, boxes, out, scale, model, read, *, field=False, receipt=False, with_scores=False):
    quads = _reconcile(join(image, list(regions(out, scale))), boxes)
    lines = orient([strip(image, q, extend=True) for q in quads], model)
    # Vertical rules and paper folds can look like text. Ask the reader to
    # corroborate an isolated change of direction before replacing any lines.
    possible = []
    count = max(len(lines), sum(r - x > 2.5 * (b - y) for x, y, r, b in boxes))
    small = count <= 6
    for i, (a, q, scores) in enumerate(lines):
        dx, dy = q[1] - q[0]
        sideways = abs(dy) > (0.07 if small else 0.28) * abs(dx)
        if not sideways and scores[1:4].max() <= scores[0] + (0 if small else 3):
            continue
        best, second = np.sort(scores[:4])[-1:-3:-1]
        long_side = abs(dy) > 4 * a.shape[0]
        if small or long_side or (a.shape[1] > 1.8 * a.shape[0] and best - second > 1):
            possible.append(i)
    if not possible:
        return boxes, [], False
    # In a mostly upright document only the likely exceptions need reading.
    quorum = max(2, count / 15)
    multiple = len(possible) >= quorum or small
    ids = range(len(lines)) if multiple else possible
    readings = dict(zip(ids, read([lines[i][0] for i in ids]), strict=True))
    support = []
    side, uncertain = [], []
    for i in possible:
        a, q, scores = lines[i]
        text, confidence = readings[i]
        n = sum(map(str.isalnum, text))
        # A page number alone cannot settle orientation (e.g. 68 vs 89).
        if confidence < 0.7 or n < 3:
            continue
        if small or (n >= max(3, 0.72 * a.shape[1] / a.shape[0]) and len(set(text.replace(" ", ""))) >= 3):
            support.append(q)
            if abs(q[1, 1] - q[0, 1]) > max(0.6 * a.shape[1], 2.5 * a.shape[0]):
                side.append((readings[i], q))
            elif n >= 5 and confidence > 0.92 and scores[:4].argmax():
                uncertain.append(i)
    # One row of slanted tick labels should not change how the document's
    # paragraphs and tables are ordered. Check for a common horizontal band.
    if not support:
        return boxes, [], False
    spans = np.asarray(support)[:, :, 1]
    distributed = spans.min(1).max() > spans.max(1).min()
    scene = small or (len(support) >= quorum and (len(support) * 3 >= count or (len(side) >= 2 and distributed)))
    if scene:
        # Check weak flips against the upright reading before discarding it.
        unsure = {
            i: int(s[:4].argmax())
            for i, (_, _, s) in enumerate(lines)
            if s[:4].argmax() and (field or (readings[i][1] < 0.92 and 0 < s[:4].max() - s[0] < 1))
        }
        direct = read([_flip(lines[i][0], f) for i, f in unsure.items()]) if unsure else []
        for (i, f), (text, score) in zip(unsure.items(), direct, strict=True):
            if len(text) > 1 and score > readings[i][1] + (0 if field else 0.08):
                readings[i] = text, score
                lines[i] = lines[i][0], lines[i][1][_CORNERS[f]], lines[i][2]
        alternate = [(r, lines[i][1]) for i, r in readings.items() if r[1] >= 0.7]
    elif receipt:
        # A column of separate amounts can resemble sideways glyphs.
        alternate = []
    else:
        alternate = [
            (r, q) for r, q in side if sum(map(str.isalnum, r[0])) >= 5 and any(len(w) >= 3 for w in r[0].split())
        ]
    if not scene and uncertain:
        # Reject faint mirrored ink showing through from the back of a page.
        contrast = np.ptp(np.percentile(np.asarray(image)[::8, ::8], [1, 99]))
        original = [_flip(lines[i][0], int(lines[i][2][:4].argmax())) for i in uncertain]
        alternate.extend(
            (readings[i], lines[i][1])
            for i, (_, score) in zip(uncertain, read(original), strict=True)
            if readings[i][1] > score + 0.08
            and np.ptp(np.percentile(rectified_strip(image, lines[i][1]), [10, 90])) >= 0.5 * contrast
        )
    # Remove horizontal fragments whose center falls inside the new polygon.
    centers = np.asarray(boxes).reshape(-1, 2, 2).mean(1)
    keep = np.ones(len(boxes), bool)
    for _, q in alternate:
        axes = q[[1, 3]] - q[0]
        uv = (centers - q.mean(0)) @ axes.T / (axes * axes).sum(1)
        keep &= (abs(uv) > 0.62).any(1)
    if not with_scores:
        alternate = [(t, q) for (t, _), q in alternate]
    return [b for b, k in zip(boxes, keep, strict=True) if k], alternate, scene


def order_features(quads, size):
    # Positive differences favor reading i before j. Compare separate blocks
    # in page coordinates, but adjacent lines along their local down axis.
    q = np.asarray(quads, dtype=float)
    u, v = q[:, 1] - q[:, 0], q[:, 3] - q[:, 0]
    h = np.linalg.norm(v, axis=1).clip(1)
    w = np.linalg.norm(u, axis=1).clip(1)
    u /= w[:, None]
    v /= h[:, None]
    x, y = (q.mean(1) / size).T

    def diff(a):
        return a - a[:, None]

    dx, dy = diff(x), diff(y)
    sx, sy = np.tanh(dx * 15), np.tanh(dy * 15)
    across = dx * (v[:, 0] + v[:, 0, None]) + dy * (v[:, 1] + v[:, 1, None])
    near = np.exp(-126 * (dx**2 + dy**2))
    local = near * np.tanh(50 * across)
    tall = diff(abs(u[:, 1]))
    dw, dh = diff(np.log(w)), diff(np.log(h))
    row = np.exp(-((dy * 6) ** 2))
    return np.stack(
        (
            sx,
            sy,
            dx,
            dy,
            np.tanh(dx * 4),
            np.tanh(dy * 4),
            sx * near,
            sy * near,
            local,
            local * np.maximum(0, u @ u.T),
            tall,
            tall * np.exp(-((dy * 4) ** 2)),
            dw,
            dh,
            dw * row,
            dh * row,
            sx * row,
        ),
        axis=-1,
    ).astype(np.float32)


def axes(q):
    u, v = q[..., 1, :] - q[..., 0, :], q[..., 3, :] - q[..., 0, :]
    return u, v, np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)


def sensors(image, q):
    # Allow for clipped letters at both ends.
    u, v, w, h = axes(q)
    x = u * (0.6 * h / w)[:, None]
    y = v * 0.2
    wide = q + np.stack((-x - y, x - y, x + y, y - x), 1)
    pictures = np.stack(tuple(rectified_strips(image, wide, [(96, 16)] * len(wide))))
    lo, mid, hi = np.percentile(pictures, [6, 50, 94], axis=(1, 2), keepdims=True)
    flip = mid + 3 * pictures[:, [0, -1], 12:-12].mean((1, 2), keepdims=True) < 2 * (lo + hi)
    pixels = (pictures - lo) / np.maximum(8, hi - lo)
    return np.uint8(np.clip(np.where(flip, pixels, 1 - pixels) * 255, 0, 255))


def adjust(image, words, direction):
    q = np.asarray(words)
    u, v, w, h = axes(q)
    sensor = sensors(image, q)
    z = direction(sensor[:, None].astype(np.float32) / 255)[:, 5:]
    left, r, a, b, d, s = np.clip(
        z / [3, 3, 7, 7, 3, 3], [-0.4, -0.4, -0.16, -0.16, -0.68, -0.58], [0.4, 0.4, 0.16, 0.16, 0.15, 0.58]
    ).T
    center = q.mean(1) + 0.375 * ((h * (left + r) / w)[:, None] * u + (a + b)[:, None] * v)
    theta = np.arctan2(u[:, 1], u[:, 0]) + 0.75 * np.arctan2((b - a) * h, np.maximum(1, w + (r - left) * h))
    x = np.stack((np.cos(theta), np.sin(theta)), 1)
    y = x[:, ::-1] * [-1, 1] + s[:, None] * x
    x *= (0.5 * w + 0.375 * h * (r - left + 0.08 * np.exp(d)))[:, None]
    y *= (h * (0.125 + 0.52125 * np.exp(d)))[:, None]
    width, height = 2 * np.linalg.norm(x, axis=1), 2 * np.linalg.norm(y, axis=1)
    boxes = center[:, None] + np.stack((-x - y, x - y, x + y, y - x), 1)
    valid = (height >= 6) & (width > 0.72 * height) & (width < 32 * height)
    return np.where(valid[:, None, None], boxes, q)
