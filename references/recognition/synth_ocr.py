# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Read synthetic page annotations, keeping documents and font splits separate."""

import json
import re

import cv2
import numpy as np
from PIL import Image

from references.classification._fonts import _sha256
from references.recognition.documents import Document, Line


def source_group(row):
    # Multiple pages and degradation variants may come from the same source.
    if "source_id" in row:
        return row["source_id"]
    return re.sub(r"(?:_p\d+)?__d\d+$", "", row["page_id"])


def indexed_rows(path):
    with path.open("rb") as file:
        offset = 0
        for record in file:
            yield offset, json.loads(record)
            offset += len(record)


def source_groups(paths):
    return {source_group(row) for path in paths for _, row in indexed_rows(path)}


def read_page(path, row):
    image_path = path.parent / row["image"]
    if "sha256" in row and _sha256(image_path) != row["sha256"]:
        raise ValueError("external page checksum mismatch")
    with Image.open(image_path) as source:
        image = source.convert("L")
    lines = json.loads(row["lines"]) if isinstance(row["lines"], str) else row["lines"]
    return image, lines


def training_records(path, reserved, held_out):
    """Check splits before decoding images.

    Yields:
        byte offset, record and annotations of each eligible synthetic page

    Raises:
        ValueError: for an explicitly held-out training manifest
    """
    blocked = source_groups(reserved)
    for pos, row in indexed_rows(path):
        if row.get("split") == "held":
            raise ValueError("cannot train on a held-out corpus")
        if source_group(row) in blocked:
            continue
        lines = json.loads(row["lines"]) if isinstance(row["lines"], str) else row["lines"]
        if lines and not any(line.get("font") in held_out for line in lines):
            yield pos, row, lines


def training_pages(path, reserved, held_out):
    from references.recognition.page_detection import normalize_scan  # noqa: PLC0415

    for _, row, _ in training_records(path, reserved, held_out):
        image, lines = read_page(path, row)
        quads = np.array([line["quad"] for line in lines], np.float32)
        vectors = quads[:, 1] - quads[:, 0]
        angle = float(np.median(np.rad2deg(np.arctan2(vectors[:, 1], vectors[:, 0]))))
        if abs(angle) > 0.05:
            center = image.width / 2, image.height / 2
            transform = cv2.getRotationMatrix2D(center, angle, 1)
            image = Image.fromarray(
                cv2.warpAffine(np.asarray(image), transform, image.size, borderMode=cv2.BORDER_REPLICATE)
            )
            quads = cv2.transform(quads, transform)
        roles = {"table_cell": "cell", "page_number": "footer", "footer": "footer", "title": "title"}
        labels = []
        for line, quad in zip(lines, quads, strict=True):
            left, top = quad.min(0).round().astype(int).tolist()
            right, bottom = quad.max(0).round().astype(int).tolist()
            if 0 <= left < right <= image.width and 0 <= top < bottom <= image.height:
                labels.append(Line(line["text"], (left, top, right, bottom), roles.get(line["role"], "body")))
        if len(labels) >= 2 and min(image.size) / max(image.size) >= 0.32:
            yield source_group(row), Document(normalize_scan(image), labels, row["language"], row["document_type"])
