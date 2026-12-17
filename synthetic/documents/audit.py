# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Check exported geometry and supervision independently of OCR predictions."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from references.classification._fonts import _sha256
from references.recognition.documents import DOCUMENT_ALPHABET
from references.recognition.runtime import rectified_strip
from references.recognition.synth_ocr import read_page

from .corpus import document


def check_geometry(row):
    lines = row["lines"]
    source = np.array([item["source_box"] for item in lines])
    # Lines in separate columns may share a baseline but must never share ink.
    overlap = np.minimum(source[:, None, 2:], source[None, :, 2:]) - np.maximum(
        source[:, None, :2], source[None, :, :2]
    )
    if np.triu((overlap > 0).all(2), 1).any():
        raise ValueError("overlapping source lines")
    quads = np.asarray([item["quad"] for item in lines])
    inverse = np.linalg.inv(row["transform"])
    original = cv2.perspectiveTransform(quads, inverse)
    wanted = source[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    if not np.allclose(original, wanted, atol=0.01, rtol=0):
        raise ValueError("line corners disagree with page transform")
    if np.any(quads < 0) or np.any(quads > [row["width"], row["height"]]):
        raise ValueError("line outside captured image")
    boxes = np.array([item["bbox"] for item in lines])
    if not np.allclose(boxes, np.hstack([quads.min(1), quads.max(1)]), rtol=0, atol=0.01):
        raise ValueError("line boxes disagree with projected corners")


def check_text(row, detail):
    if row["text"] != "\n".join(line["text"] for line in row["lines"]):
        raise ValueError("incorrect reading-order transcription")
    if set(row["text"]) - set(DOCUMENT_ALPHABET + "\n"):
        raise ValueError("unexpected character")
    cells = set()
    for line in row["lines"]:
        if line["role"] == "cell":
            for col in range(line["column"], line["column"] + line["colspan"]):
                cell = line["row"], col
                if cell in cells:
                    raise ValueError("overlapping table coordinates")
                cells.add(cell)
        if detail == "line":
            continue
        words = line["words"]
        text = line["text"]
        if [word["text"] for word in words] != text.split() or any(
            text[word["start"] : word["end"]] != word["text"] for word in words
        ):
            raise ValueError("word spans disagree with line text")
        if detail == "character":
            edges = np.asarray(line["char_edges"])
            if edges.shape != (len(text) + 1, 2, 2) or not np.all(np.diff(edges[:, :, 0], axis=0) > 0):
                raise ValueError("invalid character advances")
            starts = [word["start"] for word in words]
            ends = [word["end"] for word in words]
            quads = np.stack((edges[starts, 0], edges[ends, 0], edges[ends, 1], edges[starts, 1]), axis=1)
            if not np.allclose(quads, [word["quad"] for word in words], atol=0.01):
                raise ValueError("character geometry disagrees with word boxes")


def audit(path):
    recipe = json.loads(path.with_name("recipe.json").read_text(encoding="utf-8"))
    if recipe["pages_sha256"] != _sha256(path):
        raise ValueError("manifest checksum mismatch")
    stats = Counter()
    sources = {}
    ids = set()
    fonts = set()
    weak = []
    with path.open(encoding="utf-8") as file:
        for record in file:
            row = json.loads(record)
            raw, lines = read_page(path, row)
            page = document(raw, row)
            if row["page_id"] in ids:
                raise ValueError("duplicate page ID")
            ids.add(row["page_id"])
            digest = hashlib.sha256(row["text"].encode()).hexdigest()
            if sources.setdefault(row["source_id"], digest) != digest:
                raise ValueError("a paired rendering changed the text")
            check_geometry(row)
            check_text(row, recipe["configuration"]["detail"])
            stats["pages"] += 1
            for line, quad in zip(lines, page.quads, strict=True):
                fonts.add(line["font"])
                strip = rectified_strip(page.image, quad)
                # Thin strokes can fill the entire strip. Include surrounding
                # paper when checking for erased characters.
                left, top, right, bottom = page.lines[line["order"]].box
                lo, hi = raw.crop((
                    max(0, left - 2),
                    max(0, top - 2),
                    min(raw.width, right + 2),
                    min(raw.height, bottom + 2),
                )).getextrema()
                if hi - lo < 24:
                    stats["low_contrast"] += 1
                    if len(weak) < 12:
                        weak.append((row["page_id"], line["order"]))
                stats["lines"] += 1
                stats["characters"] += len(line["text"])
                stats["cells"] += int(line["role"] == "cell")
                stats["small_print"] += int(strip.height <= 18)
                stats["words"] += len(line["text"].split())
    if any(stats[name] != value for name, value in recipe["counts"].items()):
        raise ValueError("corpus totals disagree with recipe")
    return {
        **stats,
        "sources": len(sources),
        "families": len(fonts),
        "low_contrast": stats["low_contrast"],
        "examples": weak,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    cv2.setNumThreads(1)
    print(json.dumps(audit(parser.parse_args().manifest), indent=2))
