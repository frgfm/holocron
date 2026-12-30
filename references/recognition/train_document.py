# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Train page detection, layout and line recognition on synthetic English and French documents."""

import argparse
import json
import random
from copy import deepcopy
from itertools import chain, islice
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from holocron.models.recognition import ConvCTCRecognizer, PairwiseLayout
from holocron.trainer import resolve_device
from holocron.utils import CTCCodec
from references.classification._fonts import _sha256
from references.recognition._training import add_options, blend, calibration, ctc_loss, merge_fonts, optimize, prefetch
from references.recognition.data import collate_lines
from references.recognition.ocr import ReceiptReader
from references.recognition.page_detection import (
    MixedDetector,
    detector_loss,
    detector_sample,
    line_detector,
    patch,
    upright,
)
from references.recognition.runtime import PRINT_ROLES, decode_boxes, layout_inputs
from synthetic.documents import lines
from synthetic.documents.corpus import Corpus
from synthetic.imaging import resize


def _mixed(base):
    detector = MixedDetector(codes=True, scenes=base.get("format") == 6, signs=base.get("signs", False))
    detector.load_state_dict(base["detector"])
    return detector


def train_detector(pages, rng, device, steps, initial=None, slips=None, *, weight=0.2, amp=True, progressive=True):
    def patches():
        sides = (960, 1088, 1280, 1408, 1536, 1664) if slips else (1024, 1152, 1280, 1408, 1536, 1664)
        till = slips.windows(rng, 6) if slips else None
        normal = pages.windows(rng, 12 if slips else 16)
        previous = None
        for i in range(steps):
            scale = lines.resolution(i, steps) if progressive else 1.0
            if previous != scale or i % (64 if slips else 96) == 0:
                previous = scale
                data = [detector_sample(p, round(scale * rng.choice(sides))) for p in next(normal)]
                if till:
                    # Narrow receipts run at a lower resolution on the phone.
                    widths = (608, 704, 768, 864, 960, 1104)
                    data.extend(detector_sample(p, round(scale * rng.choice(widths))) for p in next(till))
            side = 8 * round(160 * scale / 8)
            yield torch.from_numpy(np.stack([patch(rng.choice(data), rng, side) for _ in range(6)]))

    samples = prefetch(patches()) if device.type == "cuda" else patches()
    if initial is None:
        model = line_detector()
    else:
        # Direction and code detection share the encoder. Only update the upright decoder.
        detector = _mixed(initial)
        model = detector.base.requires_grad_(True)
        model[1].encoder.requires_grad_(False)
    model.to(device)
    if device.type in {"cpu", "cuda"}:
        model.to(memory_format=torch.channels_last)

    def loss_fn(net):
        batch = next(samples).to(device, non_blocking=True)
        return detector_loss(net(batch[:, :1]), batch[:, 1:])

    if initial is None:
        return model, optimize(model, loss_fn, 0.003, steps, "detector", amp=amp, warmup=True)
    history = optimize(model, loss_fn, 0.00022, steps, "lines", update_stats=False, amp=amp)
    blend(initial["detector"], detector.cpu().state_dict(), weight)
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


def _calibrate(reader, pages, rng, device, batches):
    # Match the narrow padding of inference batches on unaugmented training crops.
    groups, _ = lines._crops(next(pages.windows(rng)))
    crops = sorted(chain.from_iterable(groups), key=lambda p: p[0].shape[1] / len(p[0]))
    if len(crops) < 32:
        return
    # Fifteen updates at 0.02 move the running statistics about a quarter of the way.
    with calibration(reader, 0.02):
        for start in rng.choices(range(0, len(crops) - 31, 32), k=batches):
            samples = [(lines.strip_tensor(a, text=t)[0], t) for a, t in crops[start : start + 32]]
            x, lengths, _ = collate_lines(samples, multiple=16)
            reader(x.to(device, non_blocking=True), lengths)


def _proposals(base, device):
    model = _mixed(base).base.eval().to(device)

    @torch.inference_mode()
    def propose(gray, receipt):
        size = gray.shape[::-1]
        edge = min(1152, max(640, 448 * max(size) // min(size))) if receipt else 1152
        shape = tuple(max(8, 8 * round(d * edge / max(size) / 8)) for d in size)
        x = torch.from_numpy(resize(gray, shape, threads=1).copy()).to(device)
        out = model(1 - x[None, None] / 255)[0].cpu().numpy()
        return decode_boxes(out[0], out[1:], size, receipt=receipt)

    return propose


def train_reader(
    pages, fonts, rng, device, steps, initial=None, *, stage="reader", amp=True, progressive=True, propose=None
):
    receipts, fine = stage in {"receipts", "register"}, stage in {"print_tuning", "fine_print"}
    codec = CTCCodec(lines.ALPHABET)
    if initial is None:
        model = ConvCTCRecognizer(len(codec.alphabet))
        crop_rng = deepcopy(rng)
    else:
        model = ReceiptReader(initial) if stage == "receipts" else deepcopy(initial)
        if stage == "fine_print":
            # Only the printer corrections participate. Keep even AdamW decay
            # off the field, key and plate weights when their gain is zero.
            for layer in model.adjust:
                layer.plate.requires_grad_(False)
                layer.field.requires_grad_(False)
    model.to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    batches = prefetch(
        lines.batches(pages, fonts, rng, codec, steps, stage=stage, progressive=progressive, propose=propose)
    )

    def loss_fn(net):
        images, lengths, labels, centers = next(batches)
        images = images.to(device, non_blocking=True)
        if stage == "fine_print":
            logp = net(images, lengths, profile=0.7)
        elif receipts:
            end = lengths + torch.randint(4, lengths.shape)
            support = torch.arange(images.shape[-1] // 4) < end[:, None]
            logp = net(images, lengths, support=support.to(device, non_blocking=True))
        else:
            logp = net(images, lengths)
        if logp.device.type == "mps":
            logp = logp.cpu()
        loss = ctc_loss(logp, lengths, labels, codec)
        if centers is not None:
            # Only live renders have advance labels. Use the same logits as CTC.
            loss += (0.07 if fine else 0.1) * F.nll_loss(
                logp.permute(1, 2, 0), centers.to(logp.device, non_blocking=True)
            )
        return loss

    rates = {
        "reader": 0.0024,
        "receipts": 0.0015,
        "register": 0.00044,
        "print_tuning": 0.000115,
        "refine": 0.00023,
        "fine_print": 0.0012,
    }
    history = optimize(
        model, loss_fn, rates[stage], steps, stage, warmup=initial is None, update_stats=not (receipts or fine), amp=amp
    )
    if initial is None and steps >= 100:
        _calibrate(model, pages, crop_rng, device, min(15, steps // 100))
    if initial is not None and stage not in {"receipts", "fine_print"}:
        blend(initial.cpu().state_dict(), model.cpu().state_dict(), 0.72 if fine else 0.5)
    return model, history


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser, resize=True)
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
    tune.add_argument("--tune-print", type=Path, help="refine small print in a format 4 or 6 checkpoint")
    tune.add_argument("--tune-receipts", type=Path, help="adapt only the reader in this checkpoint to thermal print")
    parser.add_argument("--refine-steps", type=int, default=0, help="extra reader updates on worn print")
    parser.add_argument("--seed", type=int, default=610)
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
    training = {"amp": args.amp, "progressive": args.progressive}
    model, receipt_corpus = args.tune_lines or (None, None)
    fonts = None if receipt_corpus else lines.font_data(args.font_dir, pages.recipe["fonts"])
    if checkpoint := args.tune_receipts or args.tune_print or model:
        if args.refine_steps:
            raise ValueError("checkpoint tuning cannot use --refine-steps")
        base = torch.load(checkpoint, map_location="cpu", weights_only=True)
        versions = (4, 6) if args.tune_print else (4, 5) if args.tune_receipts else (4, 5, 6)
        if base.get("format") not in versions or base["alphabet"] != lines.ALPHABET:
            raise ValueError(f"tuning expects a checkpoint in {versions} with the print alphabet")
        scenes = base["format"] == 6
        slips = Corpus(receipt_corpus) if receipt_corpus else None
        held = merge_fonts(base, pages, slips)
        if args.synth_ocr:
            pages.include(args.synth_ocr, args.reserve or [], held_out=held)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        if slips:
            stage, steps, device = "line_tuning", args.detector_steps, detector_device
            detector, history = train_detector(
                pages, rng, device, steps, base, slips, weight=args.line_weight, **training
            )
            base["detector"] = detector.state_dict()
            pages.sources.update(slips.sources)
        else:
            torch.set_num_threads(args.threads)
            stage, steps = ("receipts" if args.tune_receipts else "print_tuning"), args.reader_steps
            reader = ConvCTCRecognizer(len(lines.ALPHABET))
            if base["format"] >= 5:
                stage = "fine_print" if scenes else "register"
                reader = ReceiptReader(reader, scenes=scenes)
            reader.load_state_dict(base["reader"])
            propose = _proposals(base, device) if scenes else None
            tuned, history = train_reader(
                pages, fonts, rng, device, steps, reader, stage=stage, propose=propose, **training
            )
            if args.tune_receipts:
                base["format"] = 5
            base["parameters"]["reader"] = sum(p.numel() for p in tuned.parameters())
            base["reader"] = tuned.cpu().state_dict()
            base.pop("reader_sha256", None)
        base["history"].extend(history)
        base["external_groups"] = sorted(set(base["external_groups"]) | pages.sources)
        base[stage] = {
            "base_sha256": _sha256(checkpoint),
            "corpus_sha256": pages.recipe["pages_sha256"],
            **({"receipts_sha256": slips.recipe["pages_sha256"], "line_weight": args.line_weight} if slips else {}),
            "seed": args.seed,
            "steps": steps,
            "device": str(device),
            "torch": str(torch.__version__),
            **training,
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
    detector, det_history = train_detector(pages, rng, detector_device, args.detector_steps, **training)
    # Keep each stage reproducible when the other stages' budgets change.
    torch.manual_seed(args.seed)
    rng.seed(args.seed)
    torch.set_num_threads(1)
    layout, layout_history = train_layout(pages, rng, args.layout_steps)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng.seed(args.seed)
    reader, reader_history = train_reader(pages, fonts, rng, device, args.reader_steps, **training)
    if args.refine_steps:
        rng.seed(args.seed + 1)
        reader, extra = train_reader(pages, fonts, rng, device, args.refine_steps, reader, stage="refine", **training)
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
