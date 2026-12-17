# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Train page detection, layout and line recognition on synthetic English and French documents."""

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import repeat
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from holocron.models.recognition import ConvCTCRecognizer, LineLayout, PairwiseLayout
from holocron.trainer import resolve_device
from holocron.utils import CTCCodec
from references.classification._fonts import _sha256, resolve_font_records
from references.recognition.data import collate_lines, ensure_alignment, image_tensor, inspect_fonts, split_fonts
from references.recognition.documents import DOCUMENT_ALPHABET, ROLES, crop_line, render_document
from references.recognition.page_detection import (
    detector_loss,
    detector_sample,
    line_detector,
    patch,
    relative_boxes,
    upright,
)
from references.recognition.runtime import PRINT_ROLES, layout_inputs
from references.recognition.synth_ocr import training_pages
from references.recognition.synthetic import lines
from references.recognition.synthetic.corpus import Corpus, rectified_strip
from references.recognition.train import ctc_loss


def optimize(model, loss_fn, lr, steps, stage, *, warmup=False):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    if warmup:

        def rate(step):
            progress = max(0, (step / steps - 0.16) / 0.84)
            return min(1.0, 0.04 + step / 250) * (0.53 + 0.47 * math.cos(math.pi * progress))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    else:
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=lr * 0.1)
    model.train()
    started = time.monotonic()
    history = []
    losses = []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite {stage} loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
        if step % 200 == 0 or step == steps:
            summary = {
                "stage": stage,
                "step": step,
                "loss": sum(losses) / len(losses),
                "seconds": time.monotonic() - started,
            }
            print(json.dumps(summary), flush=True)
            history.append(summary)
            losses.clear()
    return history


def _windows(pages, rng, prepare, updates):
    if isinstance(pages, Corpus):
        for batch in pages.windows(rng):
            yield from repeat(prepare(batch), updates)
    else:
        yield from repeat(prepare(pages))


def train_detector(pages, rng, device, steps, *, compact=False):
    def prepare(batch):
        sides = (1024, 1152, 1280, 1408, 1536, 1664) if compact else (1024, 1280, 1536)
        return [detector_sample(page, rng.choice(sides), compact=compact) for page in batch]

    windows = _windows(pages, rng, prepare, 96 if compact else 64)
    model = line_detector(compact=compact).to(device)
    if compact and device.type == "cpu":
        model.to(memory_format=torch.channels_last)

    def loss_fn(net):
        data = next(windows)
        batch = torch.from_numpy(np.stack([patch(rng.choice(data), rng) for _ in range(6)])).to(device)
        return detector_loss(net(batch[:, :1]), batch[:, 1:])

    return model, optimize(model, loss_fn, 0.003, steps, "detector")


def _geometry(pages):
    return [
        (
            relative_boxes([line.box for line in page.lines], page.image.size),
            torch.tensor([ROLES.index(line.role) for line in page.lines]),
        )
        for page in pages
    ]


def _layout_features(corpus, rng):
    # Keep only the small graph for each page after decoding its window.
    graphs = []
    for batch in corpus.windows(rng):
        for page in batch:
            _, boxes = upright(page.image.size, page.quads)
            features = layout_inputs(boxes, [line.text for line in page.lines], page.image.size)
            labels = torch.tensor([PRINT_ROLES.index(line.role) for line in page.lines])
            graphs.append((torch.from_numpy(features), labels))
        if len(graphs) == len(corpus.offsets):
            break
    return graphs


def train_layout(pages, rng, steps, *, compact=False):
    # Use CPU for these small variable-size page graphs, including on Apple Silicon.
    model = PairwiseLayout(len(PRINT_ROLES)) if compact else LineLayout(len(ROLES))
    windows = repeat(_layout_features(pages, rng)) if compact else _windows(pages, rng, _geometry, 64)

    def loss_fn(net):
        boxes, labels = rng.choice(next(windows))
        # Discard random detections and perturb the remaining coordinates to
        # model imperfect crops. Never present lines in reference order.
        limit = min(180, len(labels)) if compact else len(labels)
        index = torch.randperm(len(labels))[: rng.randint(max(2, limit * 3 // 4), limit)]
        x = boxes[index]
        n = len(index)
        x[:, :4] += torch.randn(n, 4) * 0.001
        if compact:
            x[:, :4] += torch.tensor([rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)] * 2)
            x[:, 4:] += torch.randn(n, 6) * 0.05
            x[torch.rand(n) < 0.1, 4:] = 0
            # Unlabelled false positives affect context but contribute no targets.
            if rng.random() < 0.5:
                noise = torch.rand(rng.randint(1, 1 + n // 7), 10) * 0.25
                noise[:, :2] *= 3.6
                noise[:, 2:4] = noise[:, :2] + noise[:, 2:4] * torch.tensor([0.32, 0.16])
                x = torch.cat((x, noise))
        roles, order = net(x)
        before = (index[:, None] < index[None, :]).float()
        # A local inversion can scramble a whole paragraph. Give nearby pairs
        # more weight than the many easy comparisons across the page.
        distance = (index[:, None] - index).abs().clamp(min=1)
        weight = 1 + 0.5 * n / distance.square() if compact else None
        role_loss = F.cross_entropy(roles[:n], labels[index])
        return role_loss * (0.25 if compact else 1) + F.binary_cross_entropy_with_logits(
            order[:n, :n], before, weight=weight
        )

    return model, optimize(model, loss_fn, 0.002 if compact else 0.001, steps, "layout")


def _buckets(pages):
    # Bucket by estimated normalized width, keeping both short fields and long prose.
    buckets = {}
    supported = set(DOCUMENT_ALPHABET)
    for page in pages:
        for index, line in enumerate(page.lines):
            left, top, right, bottom = line.box
            if not line.text.strip() or set(line.text) - supported or bottom - top < 5 or right - left < 5:
                continue
            quad = page.quads[index] if page.quads is not None else None
            aspect = (right - left) / (bottom - top)
            if quad is not None:
                a, b, _, d = np.array(quad)
                aspect = np.linalg.norm(b - a) / np.linalg.norm(d - a)
            buckets.setdefault(round(aspect / 12), []).append((page, line, quad))
    groups = list(buckets.values())
    return groups, [len(g) for g in groups]


def train_reader(pages, rng, device, steps, initial):
    codec = CTCCodec(DOCUMENT_ALPHABET)
    model = ConvCTCRecognizer(len(codec.alphabet))
    if initial:
        model.load_state_dict(initial["model"])
    model.to(device)
    windows = _windows(pages, rng, _buckets, 80)

    def loss_fn(net):
        groups, weights = next(windows)
        group = rng.choices(groups, weights=weights)[0]
        samples = []
        for page, line, quad in rng.choices(group, k=12):
            if quad is None:
                box = tuple(edge + rng.randint(-2, 2) for edge in line.box)
                crop = crop_line(page.image, box)
            else:
                crop = rectified_strip(page.image, quad, rng=rng)
            samples.append((ensure_alignment(image_tensor(crop), line.text), line.text))
        images, lengths, texts = collate_lines(samples, multiple=256)
        return ctc_loss(net(images.to(device), lengths), lengths, texts, codec)

    return model, optimize(model, loss_fn, 0.0004 if initial else 0.002, steps, "reader")


def train_compact_reader(pages, fonts, rng, device, steps, initial=None):
    codec = CTCCodec(lines.ALPHABET)
    model = deepcopy(initial) if initial is not None else ConvCTCRecognizer(len(codec.alphabet), compact=True)
    model.to(device)
    batches = lines.batches(pages, fonts, rng, codec, steps, worn=initial is not None)

    def loss_fn(net):
        nonlocal pending
        images, lengths, labels, centers = pending.result()
        pending = worker.submit(next, batches, None)
        logp = net(images.to(device), lengths)
        if logp.device.type == "mps":
            logp = logp.cpu()
        loss = ctc_loss(logp, lengths, labels, codec)
        if centers is not None:
            # Only live renders have advance labels. Use the same logits as CTC.
            loss += 0.1 * F.nll_loss(logp.permute(1, 2, 0), centers.to(logp.device))
        return loss

    # Keep one batch in flight while the accelerator processes the previous one.
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(next, batches)
        if initial is None:
            return model, optimize(model, loss_fn, 0.0016, steps, "reader", warmup=True)
        history = optimize(model, loss_fn, 0.00023, steps, "refine")
    # Average the reader before and after the worn-print pass. This keeps
    # clean-text accuracy and still exports just one reader.
    tuned = model.cpu().state_dict()
    for key, tensor in initial.cpu().state_dict().items():
        if tensor.is_floating_point():
            tensor.lerp_(tuned[key], 0.5)
    return initial, history


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--font-dir", type=Path)
    source.add_argument("--corpus", type=Path, help="generated training pages.jsonl with its recipe.json")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--held-out", nargs="+", default=["Noto Serif", "Ubuntu"])
    parser.add_argument("--reader", type=Path, help="synthetic convolutional line checkpoint for refinement")
    parser.add_argument(
        "--compact",
        type=Path,
        metavar="FONT_DIR",
        help="train the compact pipeline from scratch with the fonts in the corpus recipe",
    )
    parser.add_argument("--synth-ocr", type=Path, help="additional SYNTH-OCR training manifest")
    parser.add_argument("--reserve", type=Path, nargs="+", help="exclude source groups in these evaluation manifests")
    parser.add_argument("--pages", type=int, default=256, help="legacy generated pages, inferred for --corpus")
    parser.add_argument("--detector-steps", type=int, help="defaults to 14000 for compact, 2400 otherwise")
    parser.add_argument("--layout-steps", type=int, help="defaults to 80000 for compact, 3000 otherwise")
    parser.add_argument("--reader-steps", type=int, help="defaults to 62500 for compact, 1600 otherwise")
    parser.add_argument("--refine-steps", type=int, default=0, help="extra compact reader updates on worn print")
    parser.add_argument("--seed", type=int, help="defaults to 610 for compact, 1234 otherwise")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--detector-device", help="override --device for the independent detection stage")
    parser.add_argument("--detector-threads", type=int, help="override --threads during detector training")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(args):
    defaults = (14000, 80000, 62500, 610) if args.compact else (2400, 3000, 1600, 1234)
    for key, default in zip(("detector_steps", "layout_steps", "reader_steps", "seed"), defaults, strict=True):
        if getattr(args, key) is None:
            setattr(args, key, default)
    if args.detector_threads is None:
        args.detector_threads = args.threads
    if (
        min(args.threads, args.detector_threads, args.pages, args.detector_steps, args.layout_steps, args.reader_steps)
        <= 0
    ):
        raise ValueError("pages, steps and threads must be positive")
    if args.reserve and not args.synth_ocr:
        raise ValueError("--reserve requires --synth-ocr")
    if args.compact and (not args.corpus or args.reader):
        raise ValueError("--compact requires --corpus and trains without --reader")
    if args.refine_steps < 0 or (args.refine_steps and not args.compact):
        raise ValueError("--refine-steps requires --compact and a nonnegative count")
    cv2.setNumThreads(1)
    torch.set_num_threads(args.detector_threads)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    detector_device = resolve_device(args.detector_device) if args.detector_device else device
    rng = random.Random(args.seed)  # noqa: S311
    if args.corpus:
        if args.manifest:
            raise ValueError("--corpus reads a prepared data source with its own fonts")
        pages = Corpus(args.corpus)
        args.pages = len(pages.offsets)
        fonts_used = pages.recipe["fonts"]
        args.held_out = held_out = pages.recipe["configuration"]["held_out"]
        if args.compact:
            fonts = lines.font_data(args.compact, fonts_used)
        print(f"Reading {len(pages.offsets)} generated training pages", flush=True)
    else:
        records, _ = resolve_font_records(DOCUMENT_ALPHABET.replace(" ", ""), args.font_dir, args.manifest)
        fonts, held = split_fonts(inspect_fonts(records, DOCUMENT_ALPHABET), args.held_out)
        fonts_used = [{"family": r.family, "sha256": _sha256(r.path)} for r in fonts]
        held_out = [r.family for r in held]
    initial = None
    if args.reader:
        initial = torch.load(args.reader, map_location="cpu", weights_only=True)
        if initial["alphabet"] != DOCUMENT_ALPHABET or initial["configuration"].get("architecture") != "conv":
            raise ValueError("reader requires the document alphabet and convolutional architecture")
        if {item["family"] for item in initial["fonts"]} - {record["family"] for record in fonts_used}:
            raise ValueError("initial reader used a font outside the training split")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.corpus:
        print(f"Rendering {args.pages} synthetic pages on {len(fonts)} training fonts", flush=True)
        pages = [render_document(fonts, args.seed + i, degrade=i % 4 != 0) for i in range(args.pages)]
    groups = []
    extra_lines = 0
    if args.synth_ocr and args.compact:
        extra_lines = pages.include(args.synth_ocr, args.reserve or [])
        print(f"Added {len(pages.offsets) - args.pages} eligible SYNTH-OCR pages", flush=True)
    elif args.synth_ocr:
        supplement = pages.supplement if args.corpus else pages
        for group, page in training_pages(args.synth_ocr, args.reserve or [], held_out):
            supplement.append(page)
            groups.append(group)
        if not groups:
            raise ValueError("no eligible SYNTH-OCR pages")
        print(f"Added {len(groups)} synthetic pages from SYNTH-OCR", flush=True)
    metadata = {
        "format": 2 if args.compact else 1,
        "alphabet": lines.ALPHABET if args.compact else DOCUMENT_ALPHABET,
        "roles": PRINT_ROLES if args.compact else ROLES,
        "fonts": fonts_used,
        "held_out": held_out,
        "corpus_sha256": pages.recipe["pages_sha256"] if args.corpus else None,
        "external_groups": sorted(pages.sources) + groups if args.corpus else groups,
        "external_sha256": _sha256(args.synth_ocr) if args.synth_ocr else None,
        "reader_sha256": _sha256(args.reader) if args.reader else None,
        "configuration": json.loads(json.dumps(vars(args), default=str)),
        "device": str(device),
        "torch": str(torch.__version__),
        "lines": pages.recipe["counts"]["lines"] + extra_lines + sum(len(p.lines) for p in pages.supplement)
        if args.corpus
        else sum(len(page.lines) for page in pages),
    }
    detector, det_history = train_detector(pages, rng, detector_device, args.detector_steps, compact=bool(args.compact))
    torch.set_num_threads(args.threads)
    if args.compact:
        # Keep each stage reproducible when the other stages' budgets change.
        torch.manual_seed(args.seed)
        rng.seed(args.seed)
        torch.set_num_threads(1)
        layout, layout_history = train_layout(pages, rng, args.layout_steps, compact=True)
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        rng.seed(args.seed)
        reader, reader_history = train_compact_reader(pages, fonts, rng, device, args.reader_steps)
        if args.refine_steps:
            rng.seed(args.seed + 1)
            reader, extra = train_compact_reader(pages, fonts, rng, device, args.refine_steps, reader)
            reader_history.extend(extra)
    else:
        layout, layout_history = train_layout(pages, rng, args.layout_steps)
        reader, reader_history = train_reader(pages, rng, device, args.reader_steps, initial)
    models = {"detector": detector, "layout": layout, "reader": reader}
    metadata["parameters"] = {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}
    metadata["history"] = det_history + layout_history + reader_history
    torch.save(
        {**metadata, **{name: model.cpu().state_dict() for name, model in models.items()}}, args.output_dir / "ocr.pth"
    )
    (args.output_dir / "history.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(get_parser().parse_args())
