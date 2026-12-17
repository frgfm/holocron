# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Measure synthetic page transcription, localization and recognition on annotated crops."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from torchvision.ops import box_iou

from references.classification._fonts import _sha256, resolve_font_records
from references.recognition.data import inspect_fonts, split_fonts
from references.recognition.documents import LAYOUTS, Document, Line, render_document
from references.recognition.ocr import DocumentOCR, markdown
from references.recognition.runtime import CompactOCR
from references.recognition.synth_ocr import read_page, source_group
from references.recognition.synthetic.corpus import document


def match_lines(reference, predicted):
    if not reference or not predicted:
        return []
    iou = box_iou(torch.tensor([line.box for line in reference]), torch.tensor([line.box for line in predicted]))
    candidates = [(float(iou[i, j]), i, j) for i, j in (iou >= 0.5).nonzero().tolist()]
    matches = []
    used_ref, used_pred = set(), set()
    for _, i, j in sorted(candidates, reverse=True):
        if i not in used_ref and j not in used_pred:
            matches.append((i, j))
            used_ref.add(i)
            used_pred.add(j)
    return sorted(matches)


def measure(page, predicted, oracle_texts):
    refs = page.lines
    matches = match_lines(refs, predicted)
    text = "\n".join(line.text for line in refs)
    pred = "\n".join(line.text for line in predicted)
    pairs = [(refs[i], predicted[j]) for i, j in matches]
    labelled = [(a, b) for a, b in pairs if a.role]
    return Counter({
        "pages": 1,
        "lines": len(refs),
        "predictions": len(predicted),
        "matches": len(matches),
        "characters": len(text),
        "errors": Levenshtein.distance(text, pred),
        "oracle_characters": sum(len(line.text) for line in refs),
        "oracle_errors": sum(Levenshtein.distance(line.text, p) for line, p in zip(refs, oracle_texts, strict=True)),
        "exact_pages": int(text == pred),
        "role_matches": sum(a.role == b.role for a, b in labelled),
        "role_labels": len(labelled),
        "cells": sum(a.role == "cell" for a in refs),
        "correct_cells": sum(
            a.role == b.role == "cell" and (a.row, a.column, a.text) == (b.row, b.column, b.text) for a, b in pairs
        ),
        "ordered": sum(i < j for (_, i), (_, j) in combinations(matches, 2)),
        "pairs": len(matches) * (len(matches) - 1) // 2,
    })


def summary(counts):
    def ratio(value, total):
        return value / total if total else None

    return {
        "counts": dict(counts),
        "precision": ratio(counts["matches"], counts["predictions"]),
        "recall": ratio(counts["matches"], counts["lines"]),
        "f1": ratio(2 * counts["matches"], counts["lines"] + counts["predictions"]),
        "page_cer": ratio(counts["errors"], counts["characters"]),
        "oracle_cer": ratio(counts["oracle_errors"], counts["oracle_characters"]),
        "rectified_cer": ratio(counts["rectified_errors"], counts["rectified_characters"]),
        "small_print_cer": ratio(counts["small_errors"], counts["small_characters"]),
        "role_accuracy": ratio(counts["role_matches"], counts["role_labels"]),
        "pair_order_accuracy": ratio(counts["ordered"], counts["pairs"]),
        "cell_recall": ratio(counts["correct_cells"], counts["cells"]),
    }


def synthetic_pages(args, engine):
    records, _ = resolve_font_records(engine.codec.alphabet.replace(" ", ""), args.font_dir, args.manifest)
    seen, held = split_fonts(inspect_fonts(records, engine.codec.alphabet), engine.metadata["held_out"])
    trained = {(r["family"], r["sha256"]) for r in engine.metadata["fonts"]}
    if {(r.family, _sha256(r.path)) for r in seen} != trained:
        raise ValueError("training fonts do not match the checkpoint")
    config = engine.metadata["configuration"]
    if args.seed < config["seed"] + config["pages"] and args.seed + args.pages > config["seed"]:
        raise ValueError("evaluation page seeds overlap training")
    for index in range(args.pages):
        layout = LAYOUTS[index % len(LAYOUTS)]
        language = ("fr", "en")[index // len(LAYOUTS) % 2]
        seed = args.seed + index
        for degraded in (False, True):
            page = render_document(
                seen if args.seen else held, seed, layout=layout, language=language, degrade=degraded
            )
            yield f"{seed}-{'scan' if degraded else 'clean'}", page, ("degraded" if degraded else "clean")


def external_pages(path, trained=()):
    # One record per synthetic page. Preserve unsupported characters in the
    # references so that lack of alphabet coverage counts as an error.
    with path.open(encoding="utf-8") as file:
        for index, record in enumerate(file):
            row = json.loads(record)
            if trained and source_group(row) in trained:
                raise ValueError("source group was used for training")
            image, annotations = read_page(path, row)
            if "source_id" in row:
                yield str(index), document(image, row), row["capture"]
                continue
            lines = [Line(line["text"], tuple(round(v) for v in line["bbox"]), "") for line in annotations]
            quads = [line["quad"] for line in annotations] if all("quad" in line for line in annotations) else None
            yield str(index), Document(image, lines, row["language"], row["document_type"], quads), "external"


def evaluate(engine, pages, examples=None):
    groups = defaultdict(Counter)
    if examples:
        examples.mkdir(parents=True, exist_ok=True)
    for name, page, condition in pages:
        predicted = engine(page.image)
        oracle = engine.recognize(page.image, [line.box for line in page.lines])
        counts = measure(page, predicted, oracle)
        keys = ["all", condition, "layout/" + page.layout, "language/" + page.language]
        if page.quads:
            straight = engine.recognize(page.image, [line.box for line in page.lines], quads=page.quads)
            for ref, pred, quad in zip(page.lines, straight, page.quads, strict=True):
                errors = Levenshtein.distance(ref.text, pred)
                counts["rectified_errors"] += errors
                a, b, c, d = np.asarray(quad, np.float32)
                if round(float(np.linalg.norm(d - a) + np.linalg.norm(c - b)) / 2) <= 18:
                    counts["small_errors"] += errors
                    counts["small_characters"] += len(ref.text)
            counts["rectified_characters"] = counts["oracle_characters"]
            if page.renderer:
                keys.extend(["renderer/" + page.renderer, page.renderer + "/" + condition])
        for key in keys:
            groups[key].update(counts)
        if examples:
            page.image.save(examples / f"{name}.png")
            data = {
                "language": page.language,
                "layout": page.layout,
                "condition": condition,
                "reference": [asdict(line) for line in page.lines],
                "predicted": [asdict(line) for line in predicted],
                "oracle": oracle,
                "markdown": markdown(predicted),
                "metrics": summary(counts),
            }
            (examples / f"{name}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    if not groups:
        raise ValueError("expected at least one evaluation page")
    return {key: summary(counts) for key, counts in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--font-dir", type=Path)
    inputs.add_argument("--jsonl", type=Path, help="independent synthetic pages with SYNTH-OCR line annotations")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scan", action="store_true", help="normalize and deskew before page detection")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=700000)
    parser.add_argument("--pages", type=int, default=16, help="number of clean/degraded pairs")
    parser.add_argument("--seen", action="store_true", help="use training fonts for development")
    parser.add_argument("--examples", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    if args.checkpoint.is_dir():
        if not args.jsonl or args.device != "cpu":
            parser.error("evaluate ONNX bundles on CPU with --jsonl")
        engine = CompactOCR(args.checkpoint, threads=args.threads, scan=args.scan)
        hashes = {p.name: _sha256(p) for p in args.checkpoint.glob("*.onnx")}
    else:
        engine = DocumentOCR(args.checkpoint, args.device, scan=args.scan)
        hashes = None
    if args.jsonl:
        source = {"jsonl_sha256": _sha256(args.jsonl)}
        pages = external_pages(args.jsonl, engine.metadata.get("external_groups", ()))
    else:
        source = {"seed": args.seed, "pairs": args.pages, "split": "seen" if args.seen else "held_out"}
        pages = synthetic_pages(args, engine)
    results = evaluate(engine, pages, args.examples)
    report = {
        "checkpoint_sha256": engine.metadata["checkpoint_sha256"] if hashes else _sha256(args.checkpoint),
        "onnx_sha256": hashes,
        "parameters": engine.metadata["parameters"],
        "source": source,
        "scan": args.scan,
        "results": results,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["all"], indent=2))


if __name__ == "__main__":
    main()
