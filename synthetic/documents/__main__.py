# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Export synthetic images and their geometry as a reproducible JSONL corpus."""

import argparse
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from PIL import __version__ as pillow_version

from references.classification._fonts import _sha256, inspect_fonts, resolve_font_records, split_fonts
from references.recognition.documents import DOCUMENT_ALPHABET

from .capture import CAPTURES
from .engine import variants
from .layout import ALL_LAYOUTS, LAYOUTS
from .raster import BROWSER_RENDERERS, RENDERERS
from .receipt_layouts import load_layouts


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--sign-words", type=Path, nargs=2, metavar=("EN", "FR"), help="ranked word lists")
    parser.add_argument("--receipt-layouts", type=Path, help="text-free JSONL from synthetic/receipt_layouts.swift")
    parser.add_argument("--held-out", nargs="+", default=["Noto Serif", "Ubuntu"])
    parser.add_argument("--split", choices=("train", "held"), default="train")
    parser.add_argument("--layouts", nargs="+", choices=ALL_LAYOUTS, default=LAYOUTS)
    parser.add_argument("--languages", nargs="+", choices=("en", "fr"), default=("en", "fr"))
    parser.add_argument("--renderers", nargs="+", choices=RENDERERS, default=("pillow",))
    parser.add_argument(
        "--captures", nargs="+", choices=CAPTURES, help="paired captures per source (default cycles one per source)"
    )
    parser.add_argument("--detail", choices=("line", "word", "character"), default="word")
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9), help="native image workers")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pages", type=int, default=14, help="number of source pages, before variants")
    parser.add_argument("--output", type=Path, required=True, help="new corpus directory")
    return parser


def _write(image, row, images, split, file):
    name = row["page_id"] + ".png"
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=2)
    data = buffer.getvalue()
    (images / name).write_bytes(data)
    row.update(image="images/" + name, sha256=hashlib.sha256(data).hexdigest(), split=split)
    file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def main(args):
    records, manifest = resolve_font_records(DOCUMENT_ALPHABET.replace(" ", ""), args.font_dir, args.manifest)
    training, held = split_fonts(inspect_fonts(records, DOCUMENT_ALPHABET), args.held_out)
    selected = training if args.split == "train" else held
    versions = {"pillow": pillow_version, "holocron-print": version("holocron-print"), "numpy": np.__version__}
    if "dispatch" in args.layouts:
        try:
            versions["zxing-cpp"] = version("zxing-cpp")
        except PackageNotFoundError as e:
            raise ImportError("the dispatch layout requires uv sync --group ocr-symbols") from e
    if set(args.renderers).intersection(BROWSER_RENDERERS):
        versions["playwright"] = version("playwright")
    if "pdf" in args.renderers:
        versions["pypdfium2"] = version("pypdfium2")
    fonts = [{"file": f.path.name, "family": f.family, "sha256": _sha256(f.path)} for f in selected]
    options = {k: getattr(args, k) for k in ("layouts", "languages", "renderers", "captures", "detail", "threads")}
    recipe = {
        "versions": versions,
        "fonts": fonts,
        "sources": manifest["source_revisions"] if manifest else {},
        "configuration": dict(held_out=args.held_out, split=args.split, **options, seed=args.seed, pages=args.pages),
    }
    words = [p.read_text(encoding="utf-8").split() for p in args.sign_words or ()]
    if words:
        if "signs" not in args.layouts or not all(words):
            raise ValueError("--sign-words requires signs and two nonempty lists")
        allowed = set(DOCUMENT_ALPHABET)
        if any(len(w) > 24 or not allowed.issuperset(w) for group in words for w in group):
            raise ValueError("expected up to 24 document characters per word")
        recipe["vocabulary"] = words
    if args.receipt_layouts:
        if not {"receipt", "register"}.intersection(args.layouts):
            raise ValueError("--receipt-layouts needs a receipt or register layout")
        options["templates"] = load_layouts(args.receipt_layouts)
        recipe["receipt_layouts_sha256"] = _sha256(args.receipt_layouts)
    examples = variants(selected, args.seed, args.pages, **options, vocabulary=words)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"choose an empty directory for the corpus: {args.output}")
    images = args.output / "images"
    images.mkdir()
    stats = Counter()
    partial = args.output / "pages.partial"
    # Overlap compression with the next render. Only one image can be in flight.
    pending = None
    with partial.open("x", encoding="utf-8") as file, ThreadPoolExecutor(max_workers=1) as writer:
        for image, row in examples:
            if pending is not None:
                pending.result()
            pending = writer.submit(_write, image, row, images, args.split, file)
            stats["pages"] += 1
            stats["lines"] += len(row["lines"])
            stats["characters"] += sum(len(line["text"]) for line in row["lines"])
            stats["cells"] += sum(line["role"] == "cell" for line in row["lines"])
        if pending is not None:
            pending.result()
    recipe["counts"] = dict(stats)
    recipe["pages_sha256"] = _sha256(partial)
    (args.output / "recipe.json").write_text(json.dumps(recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.rename(args.output / "pages.jsonl")
    print(json.dumps(stats))


if __name__ == "__main__":
    main(get_parser().parse_args())
