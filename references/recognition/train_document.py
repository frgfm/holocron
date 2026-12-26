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
from itertools import chain, islice, repeat
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from holocron.models.recognition import ConvCTCRecognizer, PairwiseLayout
from holocron.trainer import resolve_device
from holocron.utils import CTCCodec
from references.classification._fonts import _sha256
from references.recognition.ocr import ReceiptReader
from references.recognition.page_detection import (
    MixedDetector,
    detector_loss,
    detector_sample,
    line_detector,
    patch,
    upright,
)
from references.recognition.runtime import PRINT_ROLES, layout_inputs
from references.recognition.train import ctc_loss
from synthetic.documents import lines
from synthetic.documents.corpus import Corpus


def optimize(model, loss_fn, lr, steps, stage, *, warmup=False, update_stats=True, groups=None):
    optimizer = torch.optim.AdamW(groups or model.parameters(), lr=lr)
    if warmup:

        def rate(step):
            progress = max(0, (step / steps - 0.16) / 0.84)
            return min(1.0, 0.04 + step / 250) * (0.53 + 0.47 * math.cos(math.pi * progress))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    else:
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=lr * 0.1)
    model.train(update_stats)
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


def train_detector(pages, rng, device, steps, initial=None, slips=None, *, weight=0.2):
    def windows():
        sides = (960, 1088, 1280, 1408, 1536, 1664) if slips else (1024, 1152, 1280, 1408, 1536, 1664)
        till = slips.windows(rng, 6) if slips else None
        for batch in pages.windows(rng, 12 if slips else 16):
            samples = [detector_sample(page, rng.choice(sides)) for page in batch]
            if till:
                # Narrow receipts run at a lower resolution on the phone.
                samples.extend(detector_sample(p, rng.choice((608, 704, 768, 864, 960, 1104))) for p in next(till))
            yield from repeat(samples, 64 if slips else 96)

    samples = windows()
    if initial is None:
        model = line_detector()
    else:
        # Direction and code detection share the encoder. Only update the upright decoder.
        detector = MixedDetector(codes=True)
        detector.load_state_dict(initial)
        model = detector.base.requires_grad_(True)
        model[1].encoder.requires_grad_(False)
    model.to(device)
    if device.type == "cpu":
        model.to(memory_format=torch.channels_last)

    def loss_fn(net):
        data = next(samples)
        batch = torch.from_numpy(np.stack([patch(rng.choice(data), rng) for _ in range(6)])).to(device)
        return detector_loss(net(batch[:, :1]), batch[:, 1:])

    if initial is None:
        return model, optimize(model, loss_fn, 0.003, steps, "detector")
    history = optimize(model, loss_fn, 0.00022, steps, "lines", update_stats=False)
    for key, tensor in detector.cpu().state_dict().items():
        if tensor.is_floating_point():
            torch.lerp(initial[key], tensor, weight, out=tensor)
    return detector, history


def _layout_features(corpus, rng):
    def graph(page):
        _, boxes = upright(page.image.size, page.quads)
        features = layout_inputs(boxes, [line.text for line in page.lines], page.image.size)
        labels = torch.tensor([PRINT_ROLES.index(line.role) for line in page.lines])
        return torch.from_numpy(features), labels

    # Take one pass over the repeating stream without retaining decoded pages.
    pages = chain.from_iterable(corpus.windows(rng))
    return [graph(page) for page in islice(pages, len(corpus.offsets)) if len(page.lines) >= 2]


def train_layout(pages, rng, steps):
    # Use CPU for these small variable-size page graphs, including on Apple Silicon.
    model = PairwiseLayout(len(PRINT_ROLES))
    graphs = _layout_features(pages, rng)
    if not graphs:
        raise ValueError("layout training needs at least one page with two lines")

    def loss_fn(net):
        boxes, labels = rng.choice(graphs)
        # Discard random detections and perturb the remaining coordinates to
        # model imperfect crops. Never present lines in reference order.
        limit = min(180, len(labels))
        index = torch.randperm(len(labels))[: rng.randint(max(2, limit * 3 // 4), limit)]
        x = boxes[index]
        n = len(index)
        x[:, :4] += torch.randn(n, 4) * 0.001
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
        weight = 1 + 0.5 * n / distance.square()
        role_loss = F.cross_entropy(roles[:n], labels[index])
        return role_loss * 0.25 + F.binary_cross_entropy_with_logits(order[:n, :n], before, weight=weight)

    return model, optimize(model, loss_fn, 0.002, steps, "layout")


def train_reader(pages, fonts, rng, device, steps, initial=None, *, stage="reader"):
    receipts, fine = stage in {"receipts", "register"}, stage == "print_tuning"
    codec = CTCCodec(lines.ALPHABET)
    if initial is None:
        model = ConvCTCRecognizer(len(codec.alphabet))
    else:
        model = ReceiptReader(initial) if stage == "receipts" else deepcopy(initial)
    model.to(device)
    batches = lines.batches(pages, fonts, rng, codec, steps, stage=stage)

    def loss_fn(net):
        nonlocal pending
        images, lengths, labels, centers = pending.result()
        pending = worker.submit(next, batches, None)
        if receipts:
            end = lengths + torch.randint(4, lengths.shape)
            support = torch.arange(images.shape[-1] // 4) < end[:, None]
            logp = net(images.to(device), lengths, support=support.to(device))
        else:
            logp = net(images.to(device), lengths)
        if logp.device.type == "mps":
            logp = logp.cpu()
        loss = ctc_loss(logp, lengths, labels, codec)
        if centers is not None:
            # Only live renders have advance labels. Use the same logits as CTC.
            loss += (0.07 if fine else 0.1) * F.nll_loss(logp.permute(1, 2, 0), centers.to(logp.device))
        return loss

    # Keep one batch in flight while the accelerator processes the previous one.
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(next, batches)
        if stage == "receipts":
            return model, optimize(model, loss_fn, 0.0015, steps, "receipts", update_stats=False)
        if initial is None:
            return model, optimize(model, loss_fn, 0.0016, steps, "reader", warmup=True)
        if receipts:
            history = optimize(model, loss_fn, 0.00044, steps, stage, update_stats=False)
        else:
            history = optimize(model, loss_fn, 0.000115 if fine else 0.00023, steps, "refine", update_stats=not fine)
    # Average the weights before and after refinement, keeping one reader at inference.
    tuned = model.cpu().state_dict()
    for key, tensor in initial.cpu().state_dict().items():
        if tensor.is_floating_point():
            tensor.lerp_(tuned[key], 0.72 if fine else 0.5)
    return initial, history


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path, help="generated pages.jsonl with its recipe.json")
    parser.add_argument("--font-dir", "--compact", required=True, type=Path, help="fonts used by the corpus recipe")
    parser.add_argument("--synth-ocr", type=Path, help="additional SYNTH-OCR training manifest")
    parser.add_argument("--reserve", type=Path, nargs="+", help="exclude source groups in these evaluation manifests")
    parser.add_argument("--detector-steps", type=int, default=14000)
    parser.add_argument("--layout-steps", type=int, default=80000)
    parser.add_argument("--reader-steps", type=int, default=62500)
    tune = parser.add_mutually_exclusive_group()
    tune.add_argument(
        "--tune-lines", type=Path, nargs=2, metavar=("MODEL", "RECEIPTS"), help="refine upright detection"
    )
    parser.add_argument("--line-weight", type=float, default=0.2, help="fraction of tuned decoder weights to keep")
    tune.add_argument("--tune-print", type=Path, help="refine a format 4 reader on small and typewritten print")
    tune.add_argument("--tune-receipts", type=Path, help="adapt only the reader in this checkpoint to thermal print")
    parser.add_argument("--refine-steps", type=int, default=0, help="extra reader updates on worn print")
    parser.add_argument("--seed", type=int, default=610)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--detector-device", help="override --device for the independent detection stage")
    parser.add_argument("--detector-threads", type=int, help="override --threads during detector training")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(args):
    if args.detector_threads is None:
        args.detector_threads = args.threads
    if min(args.threads, args.detector_threads, args.detector_steps, args.layout_steps, args.reader_steps) <= 0:
        raise ValueError("steps and threads must be positive")
    if args.reserve and not args.synth_ocr:
        raise ValueError("--reserve requires --synth-ocr")
    if not 0 < args.line_weight <= 1:
        raise ValueError("--line-weight must be in (0, 1]")
    if args.refine_steps < 0:
        raise ValueError("--refine-steps must be nonnegative")
    torch.set_num_threads(args.detector_threads)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    detector_device = resolve_device(args.detector_device) if args.detector_device else device
    rng = random.Random(args.seed)  # noqa: S311
    pages = Corpus(args.corpus)
    model, receipt_corpus = args.tune_lines or (None, None)
    fonts = None if receipt_corpus else lines.font_data(args.font_dir, pages.recipe["fonts"])
    if checkpoint := args.tune_receipts or args.tune_print or model:
        if args.refine_steps:
            raise ValueError("checkpoint tuning cannot use --refine-steps")
        base = torch.load(checkpoint, map_location="cpu", weights_only=True)
        versions = (4,) if args.tune_print else (4, 5)
        if base.get("format") not in versions or base["alphabet"] != lines.ALPHABET:
            raise ValueError(f"tuning expects a checkpoint in {versions} with the print alphabet")
        slips = Corpus(receipt_corpus) if receipt_corpus else None
        recipes = [pages.recipe, slips.recipe] if slips else [pages.recipe]
        held = set(base["held_out"]).union(*(r["configuration"]["held_out"] for r in recipes))
        for recipe in recipes:
            base["fonts"].extend(f for f in recipe["fonts"] if f not in base["fonts"])
        if any(f["family"] in held for f in base["fonts"]):
            raise ValueError("a training font belongs to the held-out split")
        if args.synth_ocr:
            pages.include(args.synth_ocr, args.reserve or [], held_out=held)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        if slips:
            stage, steps, device = "line_tuning", args.detector_steps, detector_device
            detector, history = train_detector(
                pages, rng, device, steps, base["detector"], slips, weight=args.line_weight
            )
            base["detector"] = detector.state_dict()
            pages.sources.update(slips.sources)
        else:
            torch.set_num_threads(args.threads)
            stage, steps = ("receipts" if args.tune_receipts else "print_tuning"), args.reader_steps
            reader = ConvCTCRecognizer(len(lines.ALPHABET))
            if base["format"] == 5:
                stage = "register"
                reader = ReceiptReader(reader)
            reader.load_state_dict(base["reader"])
            tuned, history = train_reader(pages, fonts, rng, device, steps, reader, stage=stage)
            base["format"] = 5 if args.tune_receipts else 4
            base["parameters"]["reader"] = sum(p.numel() for p in tuned.parameters())
            base["reader"] = tuned.cpu().state_dict()
            base.pop("reader_sha256", None)
        base["history"].extend(history)
        base["external_groups"] = sorted(set(base["external_groups"]) | pages.sources)
        base["held_out"] = sorted(held)
        base[stage] = {
            "base_sha256": _sha256(checkpoint),
            "corpus_sha256": pages.recipe["pages_sha256"],
            **({"receipts_sha256": slips.recipe["pages_sha256"], "line_weight": args.line_weight} if slips else {}),
            "seed": args.seed,
            "steps": steps,
            "device": str(device),
            "torch": str(torch.__version__),
        }
        torch.save(base, args.output_dir / "ocr.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        return
    extra_lines = pages.include(args.synth_ocr, args.reserve or []) if args.synth_ocr else 0
    print(f"Reading {len(pages.offsets)} synthetic training pages", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": 2,
        "alphabet": lines.ALPHABET,
        "roles": PRINT_ROLES,
        "fonts": pages.recipe["fonts"],
        "held_out": pages.recipe["configuration"]["held_out"],
        "corpus_sha256": pages.recipe["pages_sha256"],
        "external_groups": sorted(pages.sources),
        "external_sha256": _sha256(args.synth_ocr) if args.synth_ocr else None,
        "configuration": json.loads(json.dumps(vars(args), default=str)),
        "device": str(device),
        "torch": str(torch.__version__),
        "lines": pages.recipe["counts"]["lines"] + extra_lines,
    }
    detector, det_history = train_detector(pages, rng, detector_device, args.detector_steps)
    # Keep each stage reproducible when the other stages' budgets change.
    torch.manual_seed(args.seed)
    rng.seed(args.seed)
    torch.set_num_threads(1)
    layout, layout_history = train_layout(pages, rng, args.layout_steps)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng.seed(args.seed)
    reader, reader_history = train_reader(pages, fonts, rng, device, args.reader_steps)
    if args.refine_steps:
        rng.seed(args.seed + 1)
        reader, extra = train_reader(pages, fonts, rng, device, args.refine_steps, reader, stage="refine")
        reader_history.extend(extra)
    models = {"detector": detector, "layout": layout, "reader": reader}
    metadata["parameters"] = {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}
    metadata["history"] = det_history + layout_history + reader_history
    torch.save(
        {**metadata, **{name: model.cpu().state_dict() for name, model in models.items()}}, args.output_dir / "ocr.pth"
    )
    (args.output_dir / "history.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(get_parser().parse_args())
