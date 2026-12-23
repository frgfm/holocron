# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Train mixed directions and code localization from a frozen compact OCR checkpoint."""

import argparse
import json
import math
import random
import string
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.util import find_spec
from itertools import chain, islice
from pathlib import Path

import holocron_print as native
import numpy as np
import torch
import torch.nn.functional as F

from holocron.models.recognition import ConvCTCRecognizer
from holocron.trainer import resolve_device
from holocron.utils import CTCCodec
from references.classification._fonts import _sha256
from references.recognition.ocr import ReceiptReader
from references.recognition.orientation import order_features, regions, strip, thumbnail
from references.recognition.page_detection import MixedDetector, code_head, direction_classifier
from references.recognition.synth_ocr import indexed_rows
from references.recognition.train import ctc_loss
from references.recognition.train_document import optimize
from synthetic.documents import lines
from synthetic.documents.codes import code_batches
from synthetic.documents.corpus import Corpus
from synthetic.documents.layout import SCENES
from synthetic.imaging import inverse, project, resize, warp


def oriented_targets(points, side):
    # Score the central 40% of each strip at half resolution. Double angles
    # encode the undirected axis continuously across the 180 degree boundary.
    target = np.zeros((4, side, side), np.float32)
    lo = np.floor(points.min(1) / 2).astype(int).clip(0, side)
    hi = np.ceil(points.max(1) / 2).astype(int).clip(0, side)
    for i in np.flatnonzero((lo < hi).all(1)):
        a, b, c, d = points[i]
        center = (a + b + c + d) / 4
        axis = (b + c - a - d) / 2
        w = max(0.01, np.linalg.norm(axis))
        x, y = axis / w
        h = max(0.25, np.linalg.norm((c + d - a - b) / 2))
        left, top = lo[i]
        right, bottom = hi[i]
        xs = np.arange(left, right, dtype=np.float32) * 2 + 1 - center[0]
        ys = np.arange(top, bottom, dtype=np.float32)[:, None] * 2 + 1 - center[1]
        inside = (abs(xs * x + ys * y) < w / 2 - min(0.1 * w, 0.12 * h)) & (abs(ys * x - xs * y) < 0.21 * h)
        target[:, top:bottom, left:right][:, inside] = np.float32([1, math.log(h / 16), x * x - y * y, 2 * x * y])[
            :, None
        ]
    return target


def _sample(page, rng):
    scale = rng.choice((1088, 1280, 1408, 1536, 1536, 1664)) / max(page.image.size)
    size = tuple(max(1, round(dim * scale)) for dim in page.image.size)
    pixels = resize(np.asarray(page.image), size, threads=1)
    points = np.asarray(page.quads, np.float32).reshape(-1, 4, 2) * scale
    regions = [np.mean(r["quad"], axis=0) * scale for r in page.regions or ()]
    return pixels, points, points.mean(1), regions


def _patch(sample, rng, side=160):
    pixels, points, centers, regions = sample
    h, w = pixels.shape
    if regions and rng.random() < 0.32:
        pivot = rng.choice(regions)
    elif len(centers) and rng.random() < 0.74:
        pivot = rng.choice(centers)
    else:
        pivot = (rng.uniform(0, w), rng.uniform(0, h))
    pivot = np.add(pivot, [rng.uniform(-0.4, 0.4) * side, rng.uniform(-0.4, 0.4) * side])
    angle = rng.randrange(4) * math.pi / 2
    if rng.random() < 0.36:
        angle += rng.uniform(-math.pi / 4, math.pi / 4)
    c, s = math.cos(angle), math.sin(angle)
    flip = rng.choice((-1, 1))
    axes = np.float32([[flip * c, -s], [flip * s, c]])
    matrix = np.column_stack((axes, side / 2 - axes @ pivot))
    labels = oriented_targets(project(points, matrix), side // 2)
    # Pass only the source pixels needed for this patch across the Rust boundary.
    matrix[:, 2] += (axes.sum(1) - 1) / 2
    window = inverse(matrix)
    left, top = np.floor(pivot - side * 0.72 - 2).astype(int).clip(0, [w - 1, h - 1])
    window[:, 2] -= [left, top]
    span = 3 * side // 2 + 8
    crop = pixels[top : top + span, left : left + span]
    return warp(crop, window, (side, side), border=255), labels


def _geometry_batches(pages, scenes, rng, steps):
    normal, mixed = pages.windows(rng, 10), scenes.windows(rng, 8)
    for step in range(steps):
        if step % 96 == 0:
            samples = [_sample(page, rng) for page in next(normal)]
            others = [_sample(page, rng) for page in next(mixed)]
        batch = [_patch(rng.choice(samples if i < 3 else others), rng) for i in range(6)]
        pixels, targets = zip(*batch, strict=True)
        yield (
            torch.from_numpy(np.stack(pixels)[:, None]).float().div_(-255).add_(1),
            torch.from_numpy(np.stack(targets)),
        )


def _geometry_loss(out, target):
    label = target[:, 0]
    prob = out[:, 0].sigmoid()
    dice = 1 - (2 * (prob * label).sum() + 1) / (prob.sum() + label.sum() + 1)
    delta = F.smooth_l1_loss(out[:, 1:], target[:, 1:], reduction="none", beta=0.18)
    error = delta[:, 0] + delta[:, 1:].sum(1) / 3
    return (
        F.binary_cross_entropy_with_logits(out[:, 0], label) + dice + (error * label).sum() / label.sum().clamp(min=1)
    )


def _train(model, batches, loss, steps, stage, device="cpu"):
    model.to(device)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(next, batches)

        def step(net):
            nonlocal pending
            x, y = pending.result()
            pending = pool.submit(next, batches, None)
            if isinstance(x, tuple):
                image, lengths, profile = x
                return loss(net(image.to(device), lengths, profile), lengths, y)
            return loss(net(x.to(device)), y.to(device))

        fields = stage == "fields"
        return optimize(model, step, 0.002 if fields else 0.003, steps, stage, warmup=True, update_stats=not fields)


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
        out = net.oriented(net.features(x))[0].numpy()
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
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--scenes", required=True, type=Path)
    parser.add_argument("--font-dir", type=Path, help="fonts for orientation and field training")
    parser.add_argument("--synth-ocr", type=Path)
    parser.add_argument("--reserve", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--detector-steps", type=int, default=18000)
    parser.add_argument("--direction-steps", type=int, default=22000)
    parser.add_argument("--code-steps", type=int, default=0, help="also fit a barcode and QR localization head")
    parser.add_argument("--field-steps", type=int, default=0, help="adapt format 5 to short text and plates")
    parser.add_argument("--device", default="cpu", help="device for code and field training")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=783)
    return parser


def _train_orientation(args, base, pages, scenes, fonts):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)  # noqa: S311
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
    batches = _geometry_batches(pages, scenes, rng, args.detector_steps)
    # Backpropagate only through the new branch.
    branch = torch.nn.Sequential(detector.base[0], detector.base[1].encoder[0], detector.oriented)
    geometry = _train(branch, batches, _geometry_loss, args.detector_steps, "geometry")
    rng.seed(args.seed + 1)
    negatives = _negatives(detector, scenes, rng, min(160, args.detector_steps))
    print(f"{len(negatives)} non-text proposals", flush=True)
    torch.set_num_threads(1)
    batches = _directions(scenes, fonts, negatives, rng, args.direction_steps)
    directions = _train(direction, batches, F.cross_entropy, args.direction_steps, "direction")
    base.update(
        format=3,
        detector=detector.state_dict(),
        direction=direction.state_dict(),
        scene_order=order,
        parameters=sizes,
        history=geometry + directions,
        negatives=len(negatives),
    )


def _code_loss(out, target):
    prob = out.sigmoid()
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
    history = _train(branch, batches, _code_loss, args.code_steps, "codes", device)
    base.update(format=6 if fields else 4, detector=detector.cpu().state_dict(), parameters=sizes)
    if fields:
        loss = partial(ctc_loss, codec=CTCCodec(lines.ALPHABET))
        rng.seed(args.seed + 3)
        stream = lines.field_batches(faces, rng, args.field_steps)

        history += _train(reader, stream, loss, args.field_steps, "fields", device)
        base["reader"] = reader.cpu().state_dict()
    base["history"].extend(history)


def main(args):
    if min(args.detector_steps, args.direction_steps, args.threads) < 1:
        raise ValueError("steps and threads must be positive")
    if args.reserve and not args.synth_ocr:
        raise ValueError("--reserve requires --synth-ocr")
    base = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    version = base.get("format")
    if min(args.field_steps, args.code_steps) < 0:
        raise ValueError("training steps must be nonnegative")
    if args.code_steps and find_spec("zxingcpp") is None:
        raise ImportError("training codes requires uv sync --group ocr --group ocr-symbols")
    if args.field_steps:
        if version != 5 or not args.code_steps or not args.font_dir:
            raise ValueError("field training requires format 5, --code-steps and --font-dir")
    elif version == 2:
        if not args.font_dir:
            raise ValueError("orientation training requires --font-dir")
    elif version != 3 or not args.code_steps:
        raise ValueError("expected a format 2 checkpoint or format 3 with --code-steps")
    pages, scenes = Corpus(args.documents), Corpus(args.scenes)
    if not set(scenes.recipe["configuration"]["layouts"]).intersection(SCENES):
        raise ValueError("generate a mixed orientation corpus for --scenes")
    held = set(base["held_out"]).union(*(c.recipe["configuration"]["held_out"] for c in (pages, scenes)))
    if any(f["family"] in held for group in (base, pages.recipe, scenes.recipe) for f in group["fonts"]):
        raise ValueError("a training font belongs to the held-out split")
    if args.synth_ocr:
        pages.include(args.synth_ocr, args.reserve or [], held_out=held)
    fonts = lines.font_data(args.font_dir, scenes.recipe["fonts"]) if version == 2 or args.field_steps else []
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if version == 2:
        _train_orientation(args, base, pages, scenes, fonts)
    if args.code_steps:
        torch.set_num_threads(args.threads)
        _train_codes(args, base, pages, scenes, fonts)
    base.update(
        external_groups=sorted(set(base["external_groups"]) | pages.sources | scenes.sources),
        held_out=sorted(held),
        base_sha256=_sha256(args.checkpoint),
        documents_sha256=pages.recipe["pages_sha256"],
        scenes_sha256=scenes.recipe["pages_sha256"],
        configuration=json.loads(json.dumps(vars(args), default=str)),
        device=str(resolve_device(args.device)) if args.code_steps else "cpu",
        torch=str(torch.__version__),
    )
    torch.save(base, args.output_dir / "ocr.pth")
    (args.output_dir / "history.json").write_text(json.dumps(base["history"], indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(get_parser().parse_args())
