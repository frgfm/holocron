# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Train mixed directions, symbols and scene text from a compact OCR checkpoint."""

import argparse
import json
import math
import random
import string
from copy import deepcopy
from functools import partial
from importlib.util import find_spec
from itertools import chain, count, islice
from pathlib import Path

import holocron_print as native
import numpy as np
import torch
import torch.nn.functional as F

from holocron.models.recognition import ConvCTCRecognizer
from holocron.trainer import resolve_device
from holocron.utils import CTCCodec
from references.classification._fonts import _sha256
from references.recognition._training import add_options, blend, calibration, ctc_loss, merge_fonts, optimize, prefetch
from references.recognition.data import collate_lines
from references.recognition.ocr import ReceiptReader
from references.recognition.orientation import adjust, order_features, regions, sensors, strip, thumbnail
from references.recognition.page_detection import CropDirection, MixedDetector, code_head, direction_classifier
from references.recognition.synth_ocr import indexed_rows
from synthetic.documents import lines
from synthetic.documents.codes import code_batches
from synthetic.documents.corpus import Corpus
from synthetic.documents.layout import SCENES
from synthetic.imaging import inverse, project, resize, warp


def oriented_targets(points, side, signs=False):
    # Double angles encode the undirected axis across the 180 degree boundary.
    end, band, margin = (0.18, 0.27, 0.15) if signs else (0.12, 0.21, 0.1)
    target = np.zeros((4, side, side), np.float32)
    lo = np.floor(points.min(1) / 2).astype(int).clip(0, side)
    hi = np.ceil(points.max(1) / 2).astype(int).clip(0, side)
    for i in np.flatnonzero((lo < hi).all(1)):
        a, b, c, d = points[i]
        center = (a + b + c + d) / 4
        axis = (b + c - a - d) / 2
        w = max(0.01, np.linalg.norm(axis))
        x, y = axis / w
        vx, vy = (c + d - a - b) / 2
        h = max(0.25, abs(vy * x - vx * y))
        left, top = lo[i]
        right, bottom = hi[i]
        xs = np.arange(left, right, dtype=np.float32) * 2 + 1 - center[0]
        ys = np.arange(top, bottom, dtype=np.float32)[:, None] * 2 + 1 - center[1]
        # A receding sign need not have perpendicular sides. Project onto
        # the baseline along the sides so adjacent words stay separate.
        span = w / 2 - min(margin * w, end * h)
        inside = (abs(vy * xs - vx * ys) < span * h) & (abs(ys * x - xs * y) < band * h)
        target[:, top:bottom, left:right][:, inside] = np.float32([1, math.log(h / 16), x * x - y * y, 2 * x * y])[
            :, None
        ]
    return target


def _sample(page, rng, ratio=1.0):
    edges = (720, 896, 944, 1040, 1152, 1200, 1280) if page.layout == "signs" else (1088, 1280, 1408, 1536, 1536, 1664)
    scale = ratio * rng.choice(edges) / max(page.image.size)
    size = tuple(max(1, round(dim * scale)) for dim in page.image.size)
    pixels = resize(np.asarray(page.image), size, threads=1)
    points = np.asarray(page.quads, np.float32).reshape(-1, 4, 2) * scale
    regions = [np.mean(r["quad"], axis=0) * scale for r in page.regions or ()]
    return pixels, points, points.mean(1), regions


def _patch(sample, rng, side=176, *, signs=False):
    pixels, points, centers, regions = sample
    h, w = pixels.shape
    if regions and rng.random() < 0.32:
        pivot = rng.choice(regions)
    elif len(centers) and rng.random() < 0.89:
        pivot = rng.choice(centers)
    else:
        pivot = (rng.uniform(0, w), rng.uniform(0, h))
    pivot = np.add(pivot, [rng.uniform(-0.35, 0.35) * side, rng.uniform(-0.35, 0.35) * side])
    if signs and min(w, h) >= side and rng.random() < 0.89:
        # Keep the native stroke edges on most signs. A second warp blurs
        # the small letters that survive a single camera exposure.
        x, y = np.clip(np.rint(pivot - side / 2).astype(int), 0, [w - side, h - side])
        crop = pixels[y : y + side, x : x + side]
        if rng.random() < 0.5:
            crop = 255 - crop
        if rng.random() < 0.6:
            # Glass, backlighting, and clipped exposure.
            levels = np.arange(256)
            lut = (levels - 128) * rng.uniform(0.67, 1.45) + rng.randrange(48, 208)
            crop = lut.clip(0, 255).astype(np.uint8)[crop]
        return crop, oriented_targets(points - [x, y], side // 2, True)
    angle = rng.randrange(4) * math.pi / 2
    if rng.random() < 0.36:
        angle += rng.uniform(-math.pi / 4, math.pi / 4)
    c, s = math.cos(angle), math.sin(angle)
    flip = rng.choice((-1, 1))
    axes = np.float32([[flip * c, -s], [flip * s, c]])
    matrix = np.column_stack((axes, side / 2 - axes @ pivot))
    labels = oriented_targets(project(points, matrix), side // 2, signs)
    # Pass only the source pixels needed for this patch across the Rust boundary.
    matrix[:, 2] += (axes.sum(1) - 1) / 2
    window = inverse(matrix)
    left, top = np.floor(pivot - side * 0.72 - 2).astype(int).clip(0, [w - 1, h - 1])
    window[:, 2] -= [left, top]
    span = 3 * side // 2 + 8
    crop = pixels[top : top + span, left : left + span]
    return warp(crop, window, (side, side), border=255), labels


def _geometry_batches(pages, scenes, rng, steps, *, progressive=True):
    signs = "signs" in scenes.recipe["configuration"]["layouts"]
    normal, mixed = pages.windows(rng, 10), scenes.windows(rng, 12)
    previous = None
    for step in range(steps):
        scale = lines.resolution(step, steps) if progressive else 1.0
        # Stagger the two page decodes so the worker can stay ahead of the GPU.
        if previous != scale or step % 44 == 0:
            samples = [_sample(page, rng, scale) for page in next(normal)]
        if previous != scale or step % 44 == 22:
            others = [_sample(page, rng, scale) for page in next(mixed)]
        previous = scale
        side = 8 * round(176 * scale / 8)
        ordinary = 2 if signs else 3
        batch = [_patch(rng.choice(samples), rng, side) for _ in range(ordinary)]
        batch += [_patch(rng.choice(others), rng, side, signs=signs) for _ in range(6 if signs else 3)]
        pixels, targets = zip(*batch, strict=True)
        yield (
            torch.from_numpy(1 - np.stack(pixels)[:, None].astype(np.float32) / 255),
            torch.from_numpy(np.stack(targets)),
        )


def _geometry_loss(out, target):
    out = out.float()
    label = target[:, 0]
    prob = out[:, 0].sigmoid()
    dice = 1 - (2 * (prob * label).sum() + 1) / (prob.sum() + label.sum() + 1)
    delta = F.smooth_l1_loss(out[:, 1:], target[:, 1:], reduction="none", beta=0.18)
    error = delta[:, 0] + delta[:, 1:].sum(1) / 3
    return (
        F.binary_cross_entropy_with_logits(out[:, 0], label) + dice + (error * label).sum() / label.sum().clamp(min=1)
    )


def _sign_loss(net, prior, pixels, target):
    # Preserve the masks and angles of the two document patches.
    net.oriented.train()
    out = net.orientation(pixels)[1].float()
    ref = prior.orientation(pixels[:2])[1].float()
    prob = ref[:, :1].sigmoid()
    replay = F.binary_cross_entropy_with_logits(out[:2, :1], prob)
    delta = F.smooth_l1_loss(out[:2, 1:], ref[:, 1:], reduction="none", beta=0.18)
    error = (delta * prob).sum() / prob.sum().clamp_min(1)
    # Penalize breaks inside a word and leaks into the gaps. A one-cell
    # border absorbs uncertainty from blur and subpixel alignment.
    label = target[2:, :1]
    score = out[2:, :1].sigmoid()
    center = -F.max_pool2d(-label, 3, 1, 1)
    outside = 1 - F.max_pool2d(label, 3, 1, 1)
    gap = ((1 - score).square() * center).sum() + (score.square() * outside).sum()
    return _geometry_loss(out, target) + 0.65 * gap / (label.sum() + 1) + 2.0 * replay + 0.48 * error


def _localize(net, prior, pixels, target, *, steps):
    # Keep normalization fixed. Average the previous detector's estimates
    # across camera scales and pixel offsets, away from the wrapped edges.
    out = net.orientation(pixels)[1].float()
    ref = prior.orientation(pixels)[1].float()
    step = next(steps)
    if step % 4 != 3:
        signs = pixels[2:]
        side = (136, 224, 176)[step % 4]
        dx, dy = torch.randint(-3, 4, (2,)).tolist()
        view = (1 - signs if step % 7 < 3 else signs).roll((2 * dy, 2 * dx), (2, 3))
        view = F.interpolate(view, side, mode="bilinear", align_corners=False)
        other = F.interpolate(prior.orientation(view)[1].float(), ref.shape[-2:], mode="bilinear", align_corners=False)
        other[:, 1] -= math.log(side / signs.shape[-1])
        other = other.roll((-dy, -dx), (2, 3))
        ref[2:, :, 8:-8, 8:-8].lerp_(other[:, :, 8:-8, 8:-8], 0.48)
    prob = ref[:, :1].sigmoid()
    delta = F.smooth_l1_loss(out[:, 1:], ref[:, 1:], reduction="none", beta=0.18)
    error = (delta * prob).sum((1, 2, 3)) / prob.sum((1, 2, 3)).clamp_min(1)
    mask = F.binary_cross_entropy_with_logits(out[:, :1], prob, reduction="none").mean((1, 2, 3))
    # Rehearse print from the frozen detector. Only signs get new labels.
    return (
        _geometry_loss(out[2:], target[2:])
        + 0.95 * error[:2].mean()
        + 3.8 * mask[:2].mean()
        + 0.28 * error[2:].mean()
        + 1.3 * mask[2:].mean()
    )


def _train(model, batches, loss, steps, stage, device="cpu", groups=None, *, amp=True):
    model.to(device)
    cuda = torch.device(device).type == "cuda"
    if cuda:
        model.to(memory_format=torch.channels_last)
    prior = deepcopy(model).eval().requires_grad_(False) if stage in {"signs", "joint"} else None
    depth = {"signs": 32, "joint": 12}.get(stage, 1) if cuda else 1
    batches = prefetch(batches, min(steps, depth))

    def step(net):
        batch = next(batches, None)
        if stage == "joint":
            return loss(batch, prior)
        x, y = batch
        if isinstance(x, tuple):
            image, lengths, profile = x
            return loss(net(image.to(device, non_blocking=True), lengths, profile), lengths, y)
        if prior is not None:
            return loss(net, prior, x.to(device, non_blocking=True), y.to(device, non_blocking=True))
        return loss(net(x.to(device, non_blocking=True)), y.to(device, non_blocking=True))

    lr = {"fields": 0.002, "signs": 0.00125, "joint": 0.0002}.get(stage, 0.003)
    update = stage not in {"fields", "signs", "joint"}
    return optimize(model, step, lr, steps, stage, warmup=True, update_stats=update, groups=groups, amp=amp)


@torch.inference_mode()
def _negatives(net, scenes, rng, limit):
    # Keep proposals inside known graphics and clear of all annotated text.
    if "dispatch" not in scenes.recipe["configuration"]["layouts"]:
        return []
    negatives = []
    count = 0
    net.eval()
    for entry in rng.sample(scenes.offsets, len(scenes.offsets)):
        page = scenes._read(entry)
        if not page.regions:
            continue
        figures = [np.asarray(r["quad"]) for r in page.regions if r["kind"] != "plate"]
        labels = np.asarray(page.quads).reshape(-1, 4, 2)
        gray = np.asarray(page.image)
        h, w = gray.shape
        data = np.pad(gray, ((0, -h % 8), (0, -w % 8)), constant_values=255)
        x = torch.from_numpy(data[None, None]).float().div_(-255).add_(1)
        out = net.orientation(x)[1][0].numpy()
        for quad in regions(out, 1, strong=0.8):
            center = quad.mean(0)
            if not any((center > f.min(0)).all() and (center < f.max(0)).all() for f in figures):
                continue
            overlap = np.minimum(quad.max(0), labels.max(1)) - np.maximum(quad.min(0), labels.min(1))
            if not (overlap > 0).all(1).any():
                negatives.append(strip(page.image, quad)[0])
        count += 1
        if count == limit:
            break
    return negatives


def _directions(scenes, fonts, negatives, rng, steps):
    windows = scenes.windows(rng, 10)
    capitals = string.ascii_uppercase + string.digits
    for step in range(steps):
        if step % 72 == 0:
            groups, _ = lines._crops(next(windows))
            crops = list(chain.from_iterable(groups))
        samples = [thumbnail(a, rng) for a, _ in rng.choices(crops, k=8)] if crops else []
        # Balance codes and prose. The four flips of the same pixels prevent the
        # model from learning shortcuts based on font, contrast or JPEG phase.
        chars = rng.choice((capitals, capitals, string.digits, string.ascii_letters))
        for texts in (
            ["".join(rng.choices(chars, k=rng.randint(3, 14))) for _ in range(8)],
            [lines._text(rng, rng.randint(5, 36), []) for _ in range(8)],
        ):
            batch = native.strips(
                rng.choice(fonts), rng.randint(11, 56), rng.randint(320, 800), rng.choice((0, 0, 0.4, 1.0)), texts
            )
            for size, raw, _ in batch:
                data = native.blur(raw, size, rng.uniform(0.35, 1.1), 2, 1) if rng.random() < 0.3 else raw
                samples.append(thumbnail(np.frombuffer(data, np.uint8).reshape(size[::-1]), rng))
        n = len(samples)
        if negatives:
            samples.extend(thumbnail(a, rng) for a in rng.choices(negatives, k=4))
        a = np.stack(samples)
        images = np.concatenate((a, a[:, :, ::-1], a[:, ::-1, :], a[:, ::-1, ::-1]))
        labels = torch.arange(4).repeat_interleave(len(a)).view(4, -1)
        labels[:, n:] = 4
        yield torch.from_numpy(images[:, None]).float().div_(255), labels.flatten()


def train_order(scenes):
    # Fit a small pairwise ranker only on the synthetic scene annotations.
    # Limit the in-memory sample, regardless of the total corpus size.
    features, targets = [], []
    rng = np.random.default_rng(128)
    for _, row in islice(indexed_rows(scenes.path), 768):
        if row["document_type"] not in {"labels", "dispatch"}:
            continue
        quads = np.asarray([item["quad"] for item in row["lines"]])
        noisy = quads + rng.normal(0, 1.2, quads.shape)
        pairs = order_features(noisy, (row["width"], row["height"]))
        features.append(pairs.reshape(-1, pairs.shape[-1]))
        index = np.arange(len(quads))
        targets.append((index - index[:, None]).ravel())
    if not features:
        return []
    x = torch.from_numpy(np.concatenate(features))
    gaps = torch.from_numpy(np.concatenate(targets)).float()
    weights = (1 + gaps.abs()).reciprocal()
    coef = torch.zeros(x.shape[1], requires_grad=True)
    optimizer = torch.optim.LBFGS([coef], max_iter=120, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ coef, (gaps > 0).float(), weight=weights, reduction="sum")
        loss = loss / weights.sum() + 1e-6 * coef.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return coef.detach().tolist()


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser, resize=True)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--scenes", required=True, type=Path)
    parser.add_argument("--font-dir", type=Path, help="fonts for orientation and field training")
    parser.add_argument("--synth-ocr", type=Path)
    parser.add_argument("--reserve", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--detector-steps", type=int, default=18000)
    parser.add_argument("--refine-steps", type=int, default=0, help="learn sign crop offsets on a sign checkpoint")
    parser.add_argument("--direction-steps", type=int, default=22000)
    parser.add_argument("--code-steps", type=int, default=0, help="also fit a barcode and QR localization head")
    parser.add_argument("--field-steps", type=int, default=0, help="train fields and plates or scene words")
    parser.add_argument(
        "--joint-weight", type=float, default=1.0, help="fraction of a joint update to keep on a sign checkpoint"
    )
    parser.add_argument("--key-steps", type=int, default=0, help="adapt isolated keys and reject symbols on format 6")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=783)
    return parser


def _train_orientation(args, base, pages, scenes, fonts):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)  # noqa: S311
    device = resolve_device(args.device)
    detector = MixedDetector()
    detector.base.load_state_dict(base["detector"])
    detector.to(memory_format=torch.channels_last)
    direction = direction_classifier().to(memory_format=torch.channels_last)
    order = train_order(scenes)
    torch.set_num_threads(args.threads)
    sizes = dict(base["parameters"], order=len(order))
    sizes["detector"] = sum(p.numel() for p in detector.parameters())
    sizes["direction"] = sum(p.numel() for p in direction.parameters())
    if sum(sizes.values()) >= 320000:
        raise ValueError("mixed OCR parameter budget exceeded")
    print(
        f"{sum(sizes.values()):,} parameters, {len(pages.offsets)} documents, {len(scenes.offsets)} scenes", flush=True
    )
    batches = _geometry_batches(pages, scenes, rng, args.detector_steps, progressive=args.progressive)
    # Backpropagate only through the new branch.
    branch = torch.nn.Sequential(detector.base[0], detector.base[1].encoder[0], detector.oriented)
    geometry = _train(branch, batches, _geometry_loss, args.detector_steps, "geometry", device, amp=args.amp)
    detector.cpu()
    rng.seed(args.seed + 1)
    negatives = _negatives(detector, scenes, rng, min(160, args.detector_steps))
    print(f"{len(negatives)} non-text proposals", flush=True)
    torch.set_num_threads(1)
    batches = _directions(scenes, fonts, negatives, rng, args.direction_steps)
    directions = _train(direction, batches, F.cross_entropy, args.direction_steps, "direction", device, amp=args.amp)
    base.update(
        format=3,
        detector=detector.state_dict(),
        direction=direction.cpu().state_dict(),
        scene_order=order,
        parameters=sizes,
        history=geometry + directions,
        negatives=len(negatives),
    )


def _code_loss(out, target):
    prob = out.float().sigmoid()
    # Average masks separately so small codes count as much as full-page crops.
    dims = (2, 3)
    area = target.sum(dims)
    dice = (2 * (prob * target).sum(dims) + 1) / (prob.sum(dims) + area + 1)
    overlap = (dice * (area > 0)).sum() / (area > 0).sum().clamp(min=1)
    return 2 * F.binary_cross_entropy_with_logits(out, target) + 1 - overlap


def _train_codes(args, base, pages, scenes, fonts):
    # Share the encoder, keeping the previous text and orientation branches frozen.
    fields = bool(args.field_steps)
    detector = MixedDetector(codes=fields)
    detector.load_state_dict(base["detector"])
    torch.manual_seed(args.seed + 2)
    detector.codes = code_head(fields)
    branch = torch.nn.Sequential(detector.base[0], *detector.base[1].encoder, detector.codes)
    branch.to(memory_format=torch.channels_last)
    sizes = dict(base["parameters"], detector=sum(p.numel() for p in detector.parameters()))
    device = resolve_device(args.device)
    faces = lines.field_fonts(scenes, fonts) if fields else None
    if fields:
        reader = ReceiptReader(ConvCTCRecognizer(len(lines.ALPHABET)), scenes=True)
        reader.load_state_dict(reader.state_dict() | base["reader"])
        reader.requires_grad_(False)
        for layer in reader.adjust:
            layer.plate.requires_grad_(True)
            layer.field.requires_grad_(True)
        sizes["reader"] = sum(p.numel() for p in reader.parameters())
    if sum(sizes.values()) >= 350000:
        raise ValueError("code localization parameter budget exceeded")
    print(f"{sum(sizes.values()):,} parameters, {args.code_steps} code steps", flush=True)
    rng = random.Random(args.seed + 2)  # noqa: S311
    batches = code_batches(pages, scenes, rng, args.code_steps, fonts=faces[0] if faces else None)
    history = _train(branch, batches, _code_loss, args.code_steps, "codes", device, amp=args.amp)
    base.update(format=6 if fields else 4, detector=detector.cpu().state_dict(), parameters=sizes)
    if fields:
        loss = partial(ctc_loss, codec=CTCCodec(lines.ALPHABET))
        rng.seed(args.seed + 3)
        stream = lines.field_batches(faces, rng, args.field_steps)

        history += _train(reader, stream, loss, args.field_steps, "fields", device, amp=args.amp)
        base["reader"] = reader.cpu().state_dict()
    base["history"].extend(history)


def crop_targets(center, x, y, quads):
    # Match each proposal in its own frame. Reject mixed words and severe truncation.
    a, b, c, d = np.asarray(quads).transpose(1, 0, 2)
    mid, u, v = (a + b + c + d) / 4, (b + c - a - d) / 2, (c + d - a - b) / 2
    w, h = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    x, y = x / w[:, None], y / h[:, None]
    delta = mid[None] - center[:, None]
    dx, dy = (abs((delta * axis[:, None]).sum(2)) for axis in (x, y))
    cost = (
        dx
        + 1.5 * dy
        + 0.5 * abs(abs(x @ u.T) - w[:, None])
        + 0.5 * abs(abs(y @ v.T) - 0.82 * h[:, None])
        + 0.4 * abs(y @ u.T)
    )
    match = cost.argmin(1)
    diff, u, v = mid[match] - center, u[match], v[match]

    def dot(i, j):
        return (i * j).sum(1)

    u *= np.sign(dot(u, x))[:, None]
    v *= np.sign(dot(v, y))[:, None]
    left, right = diff - u / 2, diff + u / 2
    height = dot(v, y).clip(0.01)
    width = np.linalg.norm(u, axis=1).clip(0.01)
    target = np.column_stack((
        (dot(left, x) + w / 2) / h,
        (dot(right, x) - w / 2) / h,
        dot(left, y) / h,
        dot(right, y) / h,
        np.log(height / h),
        dot(u, v) / width / height,
    ))
    valid = (abs(target) < [0.56, 0.56, 0.27, 0.27, 0.79, 0.78]).all(1)
    valid &= (height > np.maximum(5, 0.48 * h)) & (width > 0.55 * w) & (h < w) & (w < 14 * h)
    return target.astype(np.float32), valid


def _calibration(pages, scenes, propose):
    def pairs():
        for page in map(scenes._read, scenes.offsets[:2048]):
            gray = np.asarray(page.image)
            boxes = np.asarray(propose(gray))
            if len(boxes) and len(page.quads):
                target, ok = crop_targets(
                    boxes.mean(1), boxes[:, 1] - boxes[:, 0], boxes[:, 3] - boxes[:, 0], page.quads
                )
                if ok.any():
                    yield sensors(gray, boxes[ok]), target[ok]

    groups, _ = lines._crops(map(pages._read, pages.offsets[:64]))
    replay = [thumbnail(a) for a, _ in chain.from_iterable(groups)]
    samples = list(pairs())
    if not samples or not replay:
        raise ValueError("crop refinement needs matched sign words and document lines")
    x, y = zip(*samples, strict=True)
    return np.concatenate(x), np.concatenate(y), np.stack(replay)


def _refine(base, images, targets, replay, device, steps, seed, *, amp=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    direction = direction_classifier()
    net = CropDirection(direction)
    (net if base.get("rectify") else direction).load_state_dict(base["direction"])
    net.to(device)
    prior = deepcopy(net).eval().requires_grad_(False)
    base["parameters"]["direction"] = sum(p.numel() for p in net.parameters())
    if sum(base["parameters"].values()) >= 350000:
        raise ValueError("crop refinement parameter budget exceeded")
    data = torch.from_numpy(images[:, None])
    targets = torch.from_numpy(targets) * torch.tensor([3, 3, 7, 7, 3, 3])
    replay = torch.from_numpy(replay[:, None])

    def step(model):
        ids = rng.choice(len(data), 80)
        x = data[ids].to(device).float() / 255
        y = targets[ids].to(device)
        flip = rng.integers(4)
        if flip & 1:
            x = x.flip(-1)
            y = y[:, [1, 0, 3, 2, 4, 5]] * x.new_tensor([-1, -1, 1, 1, 1, -1])
        if flip & 2:
            x = x.flip(-2)
            y *= x.new_tensor([1, 1, -1, -1, 1, -1])
        # Preserve the old reading direction on print and narrower words.
        noisy = x + torch.randn_like(x) * 0.027
        guard = replay[rng.choice(len(replay), 32)].to(device).float() / 255
        small = F.pad(F.interpolate(x[:16], (16, 54), mode="bilinear"), (21, 21))
        keep = torch.cat((guard.flip([2, 3][: int(rng.integers(3))]), small))
        ref = prior(keep)[:, :5].contiguous()
        out = model(torch.cat((noisy, keep)))
        pose = out[80:, :5].contiguous()
        kl = F.kl_div((pose / 1.8).log_softmax(1), (ref / 1.8).softmax(1), reduction="batchmean")
        return F.smooth_l1_loss(out[:80, 5:].contiguous(), y, beta=0.27) + 0.105 * (
            kl + 0.12 * F.smooth_l1_loss(pose, ref, beta=0.9)
        )

    rates = ((net.bank, 0.0003), (net.fit, 0.009), (net.head, 0.0006))
    groups = [{"params": m.parameters(), "lr": lr} for m, lr in rates]
    base["history"] += optimize(
        net, step, 0.0003, steps, "rectify", warmup=True, update_stats=False, groups=groups, amp=amp
    )
    base.pop("scored", None)  # Refitting direction changes the calibrated logit mean.
    base.update(rectify=True, direction=net.cpu().state_dict())


def _train_signs(args, base, pages, scenes, fonts):
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    detector = MixedDetector(scenes=True, signs=True)
    if not base.get("signs"):
        key = "oriented.encoder.0.0.weight"
        base["detector"][key] = F.pad(base["detector"][key], (0, 0, 0, 0, 0, 4))
    detector.load_state_dict(base["detector"])
    if args.detector_steps:
        base.pop("detector_scenes_sha256", None)
    localize = not (args.field_steps or args.refine_steps)
    if (
        not localize
        and args.detector_steps
        and {"labels", "dispatch"}.issubset(pages.recipe["configuration"]["layouts"])
    ):
        base["scene_order"] = train_order(pages) or base["scene_order"]
    base["parameters"].update(detector=sum(p.numel() for p in detector.parameters()), order=len(base["scene_order"]))
    if sum(base["parameters"].values()) >= 350000:
        raise ValueError("scene text parameter budget exceeded")
    rng = random.Random(args.seed)  # noqa: S311
    batches = _geometry_batches(pages, scenes, rng, args.detector_steps, progressive=args.progressive)
    detector.requires_grad_(False)
    detector.oriented.requires_grad_(bool(args.detector_steps))
    word_rng = random.Random(args.seed + 1)  # noqa: S311

    direction = CropDirection().eval() if args.field_steps and base.get("rectify") else None
    if direction:
        direction.load_state_dict(base["direction"])

    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)
    def propose(image):
        h, w = image.shape
        scale = (word_rng.choice((896, 1056, 1200)) if args.field_steps else 1152) / max(h, w)
        size = tuple(max(8, 8 * round(d * scale / 8)) for d in (w, h))
        pixels = torch.from_numpy(resize(image, size, threads=1).copy()).float().div_(-255).add_(1)
        detector.oriented.eval()
        out = detector.orientation(pixels[None, None].to(device))[1][0].cpu().numpy()
        boxes = list(islice(regions(out, np.array([w, h]) / size, strong=3, signs=True), 64))
        if not (direction and boxes):
            return boxes
        return adjust(image, boxes, lambda x: direction(torch.from_numpy(x)).numpy())

    if not args.field_steps:
        if args.detector_steps:
            loss = partial(_localize, steps=count(1)) if localize else _sign_loss
            groups = [{"params": detector.oriented.parameters(), "lr": 0.00032}] if localize else None
            base["history"] += _train(
                detector, batches, loss, args.detector_steps, "signs", device, groups, amp=args.amp
            )
            base["detector"] = detector.cpu().state_dict()
        if args.refine_steps:
            detector.eval().to(device)
            _refine(base, *_calibration(pages, scenes, propose), device, args.refine_steps, args.seed, amp=args.amp)
        return
    reader = ReceiptReader(ConvCTCRecognizer(len(lines.ALPHABET)), scenes=True)
    reader.load_state_dict(base["reader"])
    reader_only = not args.detector_steps
    reader.requires_grad_(not reader_only)
    if reader_only:
        # One field offset per encoder channel. Keep the shared filters and character head fixed.
        for layer in reader.adjust[: len(reader.base.encoder) // 3]:
            layer.field.requires_grad_(True)
        print_fonts = None
    else:
        records = pages.recipe["fonts"]
        print_fonts = fonts if records == scenes.recipe["fonts"] else lines.font_data(args.font_dir, records)
    codec = CTCCodec(lines.ALPHABET)
    stream = lines.sign_batches(
        pages,
        scenes,
        fonts,
        word_rng,
        codec,
        args.field_steps,
        print_fonts,
        propose,
        prepare=prefetch if device.type == "cuda" else iter,
        progressive=args.progressive,
    )
    pair = torch.nn.ModuleList([detector, reader])
    groups = [
        {"params": detector.oriented.parameters(), "lr": 0.00056},
        {"params": reader.base.parameters()},
        {"params": reader.adjust.parameters(), "lr": 0.00045},
    ]

    def step(batch, prior):
        sample = next(stream, None)
        loss = 0
        if batch:
            pixels, target = batch
            loss = _sign_loss(
                detector, prior[0], pixels.to(device, non_blocking=True), target.to(device, non_blocking=True)
            )
        if sample:
            (x, lengths, profile), labels = sample
            x = x.to(device, non_blocking=True)
            ticks = lengths.to(device, non_blocking=True)
            out = reader(x, ticks, profile)
            if labels:
                loss += ctc_loss(out, lengths, labels, codec).to(device)
            if profile != (0, 4, 0):
                ref = prior[1](x, ticks, profile)
                weight = 0.22 if labels else 1.35
                loss += weight * F.kl_div(out, ref, reduction="sum", log_target=True) / len(x)
        return loss

    steps = max(args.detector_steps, args.field_steps)
    base["history"] += _train(pair, batches, step, steps, "joint", device, groups, amp=args.amp)
    # Use four full-size windows for the averaged detector, limited to 5% extra batches.
    refresh = 4 * 44
    if args.detector_steps >= 20 * refresh:
        rng = random.Random(args.seed + 2)  # noqa: S311
        with calibration(detector.oriented.train()):
            for x, _ in _geometry_batches(pages, scenes, rng, refresh, progressive=False):
                detector.orientation(x.to(device, non_blocking=True))
    tuned = {"detector": detector.cpu().state_dict(), "reader": reader.cpu().state_dict()}
    if args.joint_weight < 1:
        for key, state in tuned.items():
            blend(base[key], state, args.joint_weight)
    elif not reader_only:
        # A full replacement also resets the key profile and optical calibration.
        for key in ("keys", "scored", "sign_votes", "glyph_scores"):
            base.pop(key, None)
        base["parameters"].pop("sign_votes", None)
    base.update(tuned, signs=True)


def _train_keys(args, base, pages, scenes):
    device = resolve_device(args.device)
    rng = random.Random(args.seed)  # noqa: S311
    reader = ReceiptReader(ConvCTCRecognizer(len(base["alphabet"])), scenes=True)
    reader.load_state_dict(base["reader"])
    reader.eval().requires_grad_(False).to(device)
    prior = deepcopy(reader)
    # A negative gain selects short labels. Rehearse +1 to preserve the plate reader.
    for layer in reader.adjust:
        layer.plate.requires_grad_(True)
    groups = ([], [])
    for mask, text in islice(lines.key_crops(scenes, rng), 100000):
        groups[bool(text)].append((mask, text))
    rehearsal, _ = lines._crops(map(pages._read, pages.offsets[:256]))
    if not all(groups) or not rehearsal:
        raise ValueError("key training needs text, icons and rehearsal lines")
    codec = CTCCodec(base["alphabet"])

    def batch(samples):
        x, lengths, labels = collate_lines([
            (lines.strip_tensor(a, rng if rng.randrange(3) == 0 else None, text=t)[0], t) for a, t in samples
        ])
        return x.to(device), lengths, labels

    def step(net):
        x, n, texts = batch(rng.choices(groups[0], k=24) + rng.choices(groups[1], k=56))
        loss = ctc_loss(net(x, n, (0, 0, -0.62)), n, texts, codec).to(device)
        x, n, _ = batch(rng.choices(rng.choice(rehearsal), k=16))
        mode = (0, 0, 1)
        return loss + 2 * F.kl_div(net(x, n, mode), prior(x, n, mode), log_target=True, reduction="sum") / len(x)

    base["history"] += optimize(
        reader, step, 0.0007, args.key_steps, "keys", warmup=True, update_stats=False, amp=args.amp
    )
    base.update(reader=reader.cpu().state_dict(), keys=True)


def main(args):
    scene_steps = args.detector_steps or args.refine_steps or args.field_steps
    if min(args.direction_steps, args.threads) < 1 or not (scene_steps or args.key_steps):
        raise ValueError("steps and threads must be positive")
    if args.reserve and not args.synth_ocr:
        raise ValueError("--reserve requires --synth-ocr")
    base = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    version = base.get("format")
    if args.field_steps and not args.detector_steps and not (version == 6 and base.get("signs")):
        raise ValueError("reader-only fine-tuning requires a sign checkpoint")
    if args.joint_weight != 1 and not (
        0 < args.joint_weight < 1 and version == 6 and base.get("signs") and args.field_steps
    ):
        raise ValueError("a partial --joint-weight requires a sign checkpoint, --field-steps and a weight in (0, 1)")
    if args.refine_steps and (version != 6 or args.field_steps):
        raise ValueError("--refine-steps requires format 6 without --field-steps")
    if min(args.detector_steps, args.field_steps, args.code_steps, args.refine_steps, args.key_steps) < 0:
        raise ValueError("training steps must be nonnegative")
    if args.key_steps and (version != 6 or args.field_steps or args.refine_steps):
        raise ValueError("key training requires a sign checkpoint without field or refinement steps")
    if args.code_steps and find_spec("zxingcpp") is None:
        raise ImportError("training codes requires uv sync --group ocr --group ocr-symbols")
    if args.field_steps and not args.font_dir:
        raise ValueError("--field-steps requires --font-dir")
    if version == 6:
        if args.code_steps or not (args.field_steps or base.get("signs")):
            raise ValueError("use a sign checkpoint or --field-steps, without --code-steps")
    elif args.field_steps:
        if version != 5 or not args.code_steps:
            raise ValueError("field training requires format 5, --code-steps and --font-dir")
    elif version == 2:
        if not args.font_dir:
            raise ValueError("orientation training requires --font-dir")
    elif version != 3 or not args.code_steps:
        raise ValueError("expected a format 2 checkpoint or format 3 with --code-steps")
    pages, scenes = Corpus(args.documents), Corpus(args.scenes)
    layouts = set(scenes.recipe["configuration"]["layouts"])
    if version == 6 and scene_steps and "signs" not in layouts:
        raise ValueError("scene training needs --layouts signs")
    if not layouts.intersection(SCENES):
        raise ValueError("generate a mixed orientation corpus for --scenes")
    held = merge_fonts(base, pages, scenes)
    if args.synth_ocr:
        pages.include(args.synth_ocr, args.reserve or [], held_out=held)
    fonts = lines.font_data(args.font_dir, scenes.recipe["fonts"]) if version == 2 or args.field_steps else []
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if version == 2:
        _train_orientation(args, base, pages, scenes, fonts)
    if version == 6 or args.code_steps:
        torch.set_num_threads(args.threads)
        train = _train_signs if version == 6 else _train_codes
        if scene_steps or args.code_steps:
            train(args, base, pages, scenes, fonts)
        if args.key_steps:
            _train_keys(args, base, pages, scenes)
    base.update(
        external_groups=sorted(set(base["external_groups"]) | pages.sources | scenes.sources),
        base_sha256=_sha256(args.checkpoint),
        documents_sha256=pages.recipe["pages_sha256"],
        scenes_sha256=scenes.recipe["pages_sha256"],
        configuration=json.loads(json.dumps(vars(args), default=str)),
        device=str(resolve_device(args.device)),
        torch=str(torch.__version__),
    )
    torch.save(base, args.output_dir / "ocr.pth")
    (args.output_dir / "history.json").write_text(json.dumps(base["history"], indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(get_parser().parse_args())
