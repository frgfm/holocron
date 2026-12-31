# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Load a generated corpus and read the original perspective-correct line crops."""

import json
from math import ceil

import numpy as np

from references.classification._fonts import _sha256
from references.recognition.documents import Document, Line
from references.recognition.synth_ocr import indexed_rows, read_page, source_group, training_records

from .layout import SCENES

_ROLES = {
    "table_cell": "cell",
    "running_head": "header",
    "page_number": "footer",
    "footer": "footer",
    "title": "title",
    "heading": "title",
}


class Corpus:
    """Index a generated training manifest by byte offset, leaving the pixels on disk."""

    def __init__(self, path):
        self.path = path
        self.recipe = json.loads(path.with_name("recipe.json").read_text(encoding="utf-8"))
        if self.recipe["configuration"]["split"] != "train":
            raise ValueError("cannot train on a held-out corpus")
        if _sha256(path) != self.recipe["pages_sha256"]:
            raise ValueError("generated manifest checksum mismatch")
        self.offsets = []
        self.sources = set()
        allowed = {record["family"] for record in self.recipe["fonts"]}
        if allowed.intersection(self.recipe["configuration"]["held_out"]):
            raise ValueError("training recipe includes a held-out family")
        for pos, row in indexed_rows(path):
            if row["split"] != "train" or any(line["font"] not in allowed for line in row["lines"]):
                raise ValueError("unexpected font or split in training corpus")
            self.offsets.append((path, pos))
            self.sources.add(row["source_id"])
        if not self.offsets:
            raise ValueError("empty synthetic corpus")

    def include(self, path, reserved, *, held_out=()):
        held = set(self.recipe["configuration"]["held_out"]).union(held_out)
        # Some external fonts include a style suffix such as "Bitter Thin".
        prefixes = tuple(f"{family} " for family in held)
        count = 0
        for offset, row, labels in training_records(path, reserved, held):
            if len(labels) < 2 or any((label.get("font") or "").startswith(prefixes) for label in labels):
                continue
            self.offsets.append((path, offset))
            self.sources.add(source_group(row))
            count += len(labels)
        if not count:
            raise ValueError("no eligible SYNTH-OCR pages")
        return count

    def _read(self, sample):
        path, offset = sample
        with path.open("rb") as file:
            file.seek(offset)
            row = json.loads(file.readline())
        image, labels = read_page(path, row)
        if path == self.path:
            return document(image, row)
        quads = [item["quad"] for item in labels]
        points = np.asarray(quads)
        boxes = np.hstack((points.min(1), points.max(1))).round().astype(int).tolist()
        lines = [
            Line(item["text"], tuple(box), _ROLES.get(item["role"], "body"))
            for item, box in zip(labels, boxes, strict=True)
        ]
        return Document(image, lines, row["language"], row["document_type"], quads)

    def windows(self, rng, size=16):
        if size < 1:
            raise ValueError("window size must be positive")
        while True:
            samples = self.offsets.copy()
            rng.shuffle(samples)
            for start in range(0, len(samples), size):
                yield [self._read(sample) for sample in samples[start : start + size]]


def document(image, row):
    if image.size != (row["width"], row["height"]):
        raise ValueError("page dimensions disagree with generated labels")
    if image.mode != "L":
        image = image.convert("L")
    items = row["lines"]
    if any(item["order"] != i for i, item in enumerate(items)):
        raise ValueError("generated line order changed")

    def box(x, y, r, b):
        return int(x), int(y), ceil(r), ceil(b)

    lines = [Line(t["text"], box(*t["bbox"]), t["role"], t.get("row", -1), t.get("column", -1)) for t in items]
    quads = [t["quad"] for t in items]
    kinds = [t["kind"] for t in items] if row["document_type"] in SCENES else None
    return Document(
        image, lines, row["language"], row["document_type"], quads, row["renderer"], kinds, row.get("regions")
    )
