# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Build a local annotation viewer beside the corpus images."""

import argparse
import json
from pathlib import Path


def build_review(manifest, limit=168):
    if limit < 1:
        raise ValueError("review limit must be positive")
    samples = []
    with manifest.open(encoding="utf-8") as file:
        for record in file:
            row = json.loads(record)
            image = Path(row["image"])
            if image.suffix not in {".png", ".jpg"} or image.parts != ("images", row["page_id"] + image.suffix):
                raise ValueError("expected a local generated image")
            samples.append(row)
            if len(samples) == limit:
                break
    if not samples:
        raise ValueError("empty corpus")
    # Keep label text as data. It may contain angle brackets and quotes.
    data = json.dumps(samples, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    output = manifest.with_name("review.html")
    output.write_text(template.replace("<!-- ROWS -->", data), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--limit", type=int, default=168, help="maximum number of images in the review")
    args = parser.parse_args()
    print(build_review(args.manifest, args.limit))
