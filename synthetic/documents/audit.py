# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Check exported geometry and supervision independently of OCR predictions."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from references.classification._fonts import _sha256
from references.recognition.documents import DOCUMENT_ALPHABET
from references.recognition.synth_ocr import read_page

from .capture import project_capture
from .corpus import document


def check_geometry(row):
    lines = row["lines"]
    if bool(lines) == (row["document_type"] == "graphics"):
        raise ValueError("expected text on all layouts except graphics")
    source = np.array([item["source_box"] for item in lines]).reshape(-1, 4)
    # Lines in separate columns may share a baseline but must never share ink.
    x, y, r, b = source.T
    if np.any((r <= x) | (b <= y)):
        raise ValueError("empty source box")
    overlap = (x[:, None] < r) & (y[:, None] < b)
    wanted = source[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2).astype(float)
    for i, line in enumerate(lines):
        if "source_quad" in line:
            wanted[i] = line["source_quad"]
        if line.get("perspective"):
            edges = np.roll(wanted[i], -1, axis=0) - wanted[i]
            if np.any(np.linalg.det(np.stack((edges, np.roll(edges, -1, axis=0)), axis=1)) <= 0):
                raise ValueError("invalid projective text surface")
        elif "source_quad" in line:
            u, v = wanted[i, [1, 3]] - wanted[i, 0]
            angle = np.deg2rad(line["angle"])
            direction = np.array([np.cos(angle), np.sin(angle)]) * (-1 if line["mirrored"] else 1)
            if not np.allclose(u, direction * np.linalg.norm(u)) or not np.allclose(
                v, np.array([-np.sin(angle), np.cos(angle)]) * np.linalg.norm(v)
            ):
                raise ValueError("orientation disagrees with source corners")
        if "region" in line and not 0 <= line["region"] < len(row.get("regions", ())):
            raise ValueError("unknown parent region")
        if row["document_type"] == "vehicle" and (
            "region" not in line or row["regions"][line["region"]]["kind"] != "plate"
        ):
            raise ValueError("vehicle text must belong to a plate")
    if not np.allclose(source, np.hstack([wanted.min(1), wanted.max(1)]), atol=0.01, rtol=0):
        raise ValueError("source boxes disagree with line corners")
    # Oblique parallel labels can have overlapping enclosing boxes.
    for i, j in zip(*np.triu(overlap & overlap.T, 1).nonzero(), strict=True):
        p, q = wanted[i], wanted[j]
        sides = np.diff(wanted[[i, j]][:, [0, 1, 2, 3, 0]], axis=1).reshape(-1, 2)
        axes = np.stack((-sides[:, 1], sides[:, 0]))
        a, b = p @ axes, q @ axes
        if np.all(np.minimum(a.max(0), b.max(0)) > np.maximum(a.min(0), b.min(0)) + 1e-5):
            raise ValueError("overlapping source lines")
    quads = np.asarray([item["quad"] for item in lines]).reshape(-1, 4, 2)
    matrix = np.asarray(row["transform"])
    curl = row.get("acquisition", {}).get("curl")
    if not np.allclose(quads, project_capture(matrix, wanted, curl, row["source_size"]), atol=0.01, rtol=0):
        raise ValueError("line corners disagree with page transform")
    if np.any(quads < 0) or np.any(quads > [row["width"], row["height"]]):
        raise ValueError("line outside captured image")
    boxes = np.array([item["bbox"] for item in lines]).reshape(-1, 4)
    if not np.allclose(boxes, np.hstack([quads.min(1), quads.max(1)]), rtol=0, atol=0.01):
        raise ValueError("line boxes disagree with projected corners")
    for region in row.get("regions", ()):
        x, y, r, b = region["source_box"]
        if not np.allclose(
            region["quad"],
            project_capture(matrix, [[x, y], [r, y], [r, b], [x, b]], curl, row["source_size"]),
            atol=0.01,
        ):
            raise ValueError("region corners disagree with page transform")


def check_text(row, detail):
    if row.get("document_type") in {"receipt", "register"}:
        fields = row.get("fields", {})
        if set(fields) != {"company", "date", "total"} or any(
            [line["text"] for line in row["lines"] if line["kind"] == key] != [text] for key, text in fields.items()
        ):
            raise ValueError("receipt fields disagree with printed lines")
    if row["text"] != "\n".join(line["text"] for line in row["lines"]):
        raise ValueError("incorrect reading-order transcription")
    if set(row["text"]) - set(DOCUMENT_ALPHABET + "\n{}"):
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
            axis = np.asarray(line["quad"])[[1, 2]] - np.asarray(line["quad"])[[0, 3]]
            if edges.shape != (len(text) + 1, 2, 2) or not np.all((np.diff(edges, axis=0) * axis).sum(2) > 0):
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
            # Only the rectified height is needed. Avoid warping every text crop.
            q = np.asarray(page.quads, np.float32).reshape(-1, 4, 2)
            sides = np.linalg.norm(q[:, :2] - q[:, 3:1:-1], axis=2)
            small = np.rint(sides.mean(1)) <= 18
            for line, tiny in zip(lines, small.tolist(), strict=True):
                fonts.add(line["font"])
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
                stats["small_print"] += tiny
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
    print(json.dumps(audit(parser.parse_args().manifest), indent=2))
