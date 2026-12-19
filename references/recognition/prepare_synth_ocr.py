# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Fetch a pinned English and French SYNTH-OCR slice from the Hugging Face viewer."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from references.recognition.synth_ocr import source_group, source_groups

REVISION = "ec37cd847d203cee1b5f6e73fa06f9b31fc3b781"
HOST = "https://datasets-server.huggingface.co"


def _batch(output, offset, blocked=None):
    url = f"{HOST}/rows?dataset=PleIAs%2FSYNTH-OCR&config=default&split=train&offset={offset}&length=100"
    with urlopen(url, timeout=60) as response:  # noqa: S310
        rows = json.load(response)["rows"]
    if [r["row_idx"] for r in rows] != list(range(offset, offset + 100)):
        raise ValueError("expected 100 consecutive SYNTH-OCR rows")
    examples = []
    for item in rows:
        row = item["row"]
        if row["language"] not in {"en", "fr"} or row["script"] != "Latn":
            continue
        if blocked is not None:
            group = source_group(row)
            if group in blocked:
                continue
            blocked.add(group)
        src = row["image"]["src"]
        if item["truncated_cells"] or not src.startswith(f"{HOST}/cached-assets/PleIAs/SYNTH-OCR/--/{REVISION}/"):
            raise ValueError("dataset revision changed or annotations are truncated")
        path = output / f"{item['row_idx']}.jpg"
        with urlopen(src, timeout=60) as response:  # noqa: S310
            data = response.read()
        path.write_bytes(data)
        with Image.open(path) as image:
            if image.size != (row["image"]["width"], row["image"]["height"]):
                raise ValueError("image dimensions disagree with metadata")
            image.verify()
        sample = {k: row[k] for k in ("page_id", "language", "document_type", "lines")}
        sample.update(image=path.name, sha256=hashlib.sha256(data).hexdigest(), revision=REVISION)
        if blocked is not None:
            sample["split"] = "held"
        examples.append(json.dumps(sample, ensure_ascii=False))
    return examples


def prepare(output, offset, batches=1, holdout=None):
    if offset < 0 or batches < 1:
        raise ValueError("offset must be nonnegative and batches must be positive")
    output.mkdir(parents=True, exist_ok=True)
    blocked = source_groups(holdout) if holdout is not None else None
    examples = []
    for start in range(offset, offset + 100 * batches, 100):
        examples.extend(_batch(output, start, blocked))
    if not examples:
        raise ValueError("empty English and French subset")
    (output / "pages.jsonl").write_text("\n".join(examples) + "\n", encoding="utf-8")
    print(f"Prepared {len(examples)} English and French pages from SYNTH-OCR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offset", type=int, default=1000)
    parser.add_argument("--batches", type=int, default=1, help="number of 100-row windows to fetch")
    parser.add_argument(
        "--holdout", type=Path, nargs="*", help="keep one held page per source, excluding sources in these manifests"
    )
    args = parser.parse_args()
    prepare(args.output, args.offset, args.batches, args.holdout)
