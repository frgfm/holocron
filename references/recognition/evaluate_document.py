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

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from torchvision.ops import box_iou

from references.classification._fonts import _sha256
from references.recognition.documents import Document, Line
from references.recognition.ocr import DocumentOCR
from references.recognition.runtime import CompactOCR, corners, inside_quad, markdown
from references.recognition.synth_ocr import read_page, source_group
from synthetic.documents.corpus import document


def quad_iou(a, b):
    # Clip against the four edges of the second polygon. Its center is
    # inside every edge even if a reflection reversed the winding.
    def area(p):
        return abs(sum(x * b - y * a for (x, y), (a, b) in zip(p, p[1:] + p[:1], strict=True))) / 2

    p, q = a.tolist(), b.tolist()
    total = area(p) + area(q)
    cx, cy = b.mean(0)
    for (x, y), (r, d) in zip(q, q[1:] + q[:1], strict=True):
        dx, dy = r - x, d - y
        sign = 1 if dx * (cy - y) > dy * (cx - x) else -1
        distance = [sign * (dx * (v - y) - dy * (u - x)) for u, v in p]
        result = []
        for i, point in enumerate(p):
            if (distance[i] >= 0) != (distance[i - 1] >= 0):
                t = distance[i - 1] / (distance[i - 1] - distance[i])
                result.append([u + t * (v - u) for u, v in zip(p[i - 1], point, strict=True)])
            if distance[i] >= 0:
                result.append(point)
        p = result
    overlap = area(p)
    return overlap / max(1e-8, total - overlap)


def match_lines(reference, predicted, quads=None):
    if not reference or not predicted:
        return []
    iou = box_iou(torch.tensor([line.box for line in reference]), torch.tensor([line.box for line in predicted]))
    if quads is None:
        candidates = [(float(iou[i, j]), i, j) for i, j in (iou >= 0.5).nonzero().tolist()]
    else:
        candidates = [
            (quad_iou(np.asarray(quads[i]), corners(predicted[j])), i, j) for i, j in (iou > 0).nonzero().tolist()
        ]
    return _matches(candidates)


def _matches(candidates):
    matches = []
    used_ref, used_pred = set(), set()
    for overlap, i, j in sorted(candidates, reverse=True):
        if overlap < 0.5:
            break
        if i not in used_ref and j not in used_pred:
            matches.append((i, j))
            used_ref.add(i)
            used_pred.add(j)
    return sorted(matches)


def _region_text(lines, q):
    centers = np.array([corners(line).mean(0) for line in lines])
    return [line.text for line, keep in zip(lines, inside_quad(centers, q), strict=True) if keep]


def measure(page, predicted, oracle_texts, groups=None, codes=None):
    refs = page.lines
    matches = match_lines(refs, predicted, page.quads if page.kinds else None)
    text = "\n".join(line.text for line in refs)
    pred = "\n".join(line.text for line in predicted)
    pairs = [(refs[i], predicted[j]) for i, j in matches]
    labelled = [(a, b) for a, b in pairs if a.role]
    counts = Counter({
        "pages": 1,
        "lines": len(refs),
        "predictions": len(predicted),
        "matches": len(matches),
        "exact_lines": sum(a.text == b.text for a, b in pairs),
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
    if groups is not None and codes is not None:
        for kind in ("barcode", "qr"):
            truth = [np.asarray(c["quad"]) for c in page.regions or () if c["kind"] == kind]
            found = [np.asarray(c["quad"]) for c in codes if c["kind"] == kind]
            hits = _matches((quad_iou(a, b), i, j) for i, a in enumerate(truth) for j, b in enumerate(found))
            groups["code/" + kind].update(symbols=len(truth), predictions=len(found), matches=len(hits))
    if groups is not None and page.kinds:
        lookup = dict(matches)
        for i, (kind, quad) in enumerate(zip(page.kinds, page.quads, strict=True)):
            u, v = np.asarray(quad)[[1, 3]] - quad[0]
            angle = np.degrees(np.arctan2(u[1], u[0]))
            reflected = np.linalg.det([u, v]) < 0
            sector = round((angle - 180 * reflected) / 90)
            name = str(sector % 4 * 90) if abs(angle - 180 * reflected - sector * 90) <= 7 else "oblique"
            found = i in lookup
            exact = correct = False
            if found:
                line = predicted[lookup[i]]
                p = corners(line)
                a, b = p[[1, 3]] - p[0]
                same_side = (np.linalg.det([a, b]) < 0) == reflected
                correct = same_side and a @ u > np.cos(np.pi / 12) * np.linalg.norm(a) * np.linalg.norm(u)
                exact = line.text == refs[i].text
            for key in ("kind/" + kind, "direction/" + ("mirror-" if reflected else "") + name):
                groups[key].update(lines=1, matches=int(found), exact_lines=int(exact), aligned=int(correct))
            counts["aligned"] += int(correct)
        counts["direction_matches"] = len(matches)
        for region in page.regions or ():
            # Captions and axes have their own annotations. Here we score
            # stray text inside the graphic itself, including on tilted pages.
            q = np.asarray(region["quad"])
            correct = _region_text(predicted, q) == _region_text(refs, q)
            groups["region/" + region["kind"]].update(regions=1, correct_regions=int(correct))
    return counts


def summary(counts):
    def ratio(value, total):
        return value / total if total else None

    if "symbols" in counts:
        return {
            "counts": dict(counts),
            "precision": ratio(counts["matches"], counts["predictions"]),
            "recall": ratio(counts["matches"], counts["symbols"]),
        }
    if "regions" in counts:
        return {"counts": dict(counts), "exact_region_rate": ratio(counts["correct_regions"], counts["regions"])}
    line_scores = {
        "counts": dict(counts),
        "recall": ratio(counts["matches"], counts["lines"]),
        "exact_line_recall": ratio(counts["exact_lines"], counts["lines"]),
        "direction_accuracy": ratio(counts["aligned"], counts.get("direction_matches", counts["matches"]))
        if "aligned" in counts
        else None,
    }
    if "predictions" not in counts:
        return line_scores
    return {
        **line_scores,
        "precision": ratio(counts["matches"], counts["predictions"]),
        "f1": ratio(2 * counts["matches"], counts["lines"] + counts["predictions"]),
        "page_cer": ratio(counts["errors"], counts["characters"]),
        "oracle_cer": ratio(counts["oracle_errors"], counts["oracle_characters"]),
        "rectified_cer": ratio(counts["rectified_errors"], counts["rectified_characters"]),
        "small_print_cer": ratio(counts["small_errors"], counts["small_characters"]),
        "role_accuracy": ratio(counts["role_matches"], counts["role_labels"]),
        "pair_order_accuracy": ratio(counts["ordered"], counts["pairs"]),
        "cell_recall": ratio(counts["correct_cells"], counts["cells"]),
    }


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
        predicted, codes = engine.read_with_codes(page.image)
        oracle = engine.recognize(page.image, [line.box for line in page.lines])
        counts = measure(page, predicted, oracle, groups, codes if engine.metadata["format"] >= 4 else None)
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
                "codes": codes,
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
    parser.add_argument("--jsonl", required=True, type=Path, help="held-out generated or SYNTH-OCR pages")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scan", action="store_true", help="normalize and deskew before page detection")
    parser.add_argument("--receipt", action="store_true", help="use the receipt profile")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--examples", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.checkpoint.is_dir():
        if args.device != "cpu":
            parser.error("evaluate ONNX bundles on CPU with --jsonl")
        engine = CompactOCR(args.checkpoint, threads=args.threads, scan=args.scan, receipt=args.receipt)
        hashes = {p.name: _sha256(p) for p in args.checkpoint.glob("*.onnx")}
    else:
        engine = DocumentOCR(args.checkpoint, args.device, scan=args.scan, receipt=args.receipt)
        hashes = None
    pages = external_pages(args.jsonl, engine.metadata.get("external_groups", ()))
    results = evaluate(engine, pages, args.examples)
    report = {
        "checkpoint_sha256": engine.metadata["checkpoint_sha256"] if hashes else _sha256(args.checkpoint),
        "onnx_sha256": hashes,
        "parameters": engine.metadata["parameters"],
        "source": {"jsonl_sha256": _sha256(args.jsonl)},
        "scan": args.scan,
        "receipt": args.receipt,
        "results": results,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["all"], indent=2))


if __name__ == "__main__":
    main()
