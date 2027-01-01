# Copyright (C) 2026-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Shared font metadata and glyph checks without importing the training stack."""

import hashlib
import json
import string
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import ImageFont

FONT_EXTENSIONS = {".otf", ".ttc", ".ttf"}


@dataclass(frozen=True)
class FontRecord:
    """Resolved local font and its optional manifest metadata."""

    path: Path
    family: str
    style: str | None = None
    sha256: str | None = None
    source: str | None = None


def _as_font_record(record: FontRecord | str | Path) -> FontRecord:
    if isinstance(record, FontRecord):
        return record
    path = Path(record).expanduser().resolve()
    return FontRecord(path, str(path))


def _visible(font, classes):
    from matplotlib.ft2font import FT2Font  # noqa: PLC0415

    codepoints = FT2Font(font.path).get_charmap()
    for c in classes:
        try:
            yield ord(c) in codepoints and font.getmask(c, mode="L").getbbox() is not None
        except ValueError:
            yield False


def _inspect_fonts(
    classes: Sequence[str], fonts: Sequence[FontRecord | str | Path], render_size: int, *, glyphs=None
) -> tuple[tuple[FontRecord, ...], list[list[FontRecord]]]:
    records = tuple(_as_font_record(record) for record in fonts)
    if not records:
        raise ValueError("fonts must not be empty")
    if len({record.path for record in records}) != len(records):
        raise ValueError("fonts must not contain duplicate paths")

    compatible: list[list[FontRecord]] = [[] for _ in classes]
    validated_records = []
    for record in records:
        if not record.path.is_file():
            raise FileNotFoundError(f"font file does not exist: {record.path}")
        try:
            font = ImageFont.truetype(str(record.path), render_size)
            supported = (
                glyphs(record.path.read_bytes(), "".join(classes), render_size) if glyphs else _visible(font, classes)
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"unable to load font: {record.path}") from exc

        family, style = font.getname()
        resolved_record = replace(record, family=family, style=style)
        validated_records.append(resolved_record)
        for group, visible in zip(compatible, supported, strict=True):
            if visible:
                group.append(resolved_record)
    return tuple(validated_records), compatible


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _manifest_font_records(
    font_dir: Path, manifest_path: Path, sources: dict[str, Any], font_entries: Sequence[Any]
) -> tuple[FontRecord, ...]:
    records = []
    for entry in font_entries:
        try:
            filename = entry["filename"]
            family = entry["family"]
            expected_hash = entry["sha256"].lower()
            source = entry["source"]
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"invalid font entry in manifest: {manifest_path}") from exc
        if not all(isinstance(value, str) for value in (filename, family, expected_hash, source)):
            raise ValueError(f"invalid font entry in manifest: {manifest_path}")
        if source not in sources:
            raise ValueError(f"unknown font source in manifest: {source}")
        try:
            valid_checksum = len(bytes.fromhex(expected_hash)) == 32
        except ValueError:
            valid_checksum = False
        if not valid_checksum:
            raise ValueError(f"invalid font checksum: {filename}")
        if Path(filename).name != filename:
            raise ValueError(f"invalid font filename: {filename}")
        path = (font_dir / filename).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"font file does not exist: {path}")
        actual_hash = _sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(f"font checksum mismatch: {path}")
        records.append(FontRecord(path, family, entry.get("style"), actual_hash, source))
    return tuple(records)


def resolve_font_records(
    alphabet: Sequence[str], font_dir: Path | None, manifest_path: Path | None
) -> tuple[tuple[FontRecord, ...], dict[str, Any] | None]:
    """Resolve local font files and optional manifest provenance.

    Returns:
        font records and optional manifest metadata

    Raises:
        NotADirectoryError: if the requested font directory does not exist
        TypeError: if a manifest source has an invalid type
        ValueError: if the inputs, manifest, checksums, or discovered corpus are invalid
    """
    if manifest_path is not None:
        if font_dir is None:
            raise ValueError("--manifest requires --font-dir")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("version") != 1:
                raise ValueError("unsupported font manifest version")
            sources = manifest["sources"]
            font_entries = manifest["fonts"]
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid font manifest: {manifest_path}") from exc
        if not isinstance(sources, dict) or not isinstance(font_entries, list):
            raise TypeError(f"invalid font manifest structure: {manifest_path}")
        if any(not isinstance(source, dict) for source in sources.values()):
            raise TypeError(f"invalid font source in manifest: {manifest_path}")

        records = _manifest_font_records(font_dir, manifest_path, sources, font_entries)
        manifest_info = {
            "path": str(manifest_path.resolve()),
            "version": manifest["version"],
            "source_revisions": {name: source.get("revision") for name, source in sources.items()},
        }
        return records, manifest_info

    if font_dir is not None:
        if not font_dir.is_dir():
            raise NotADirectoryError(f"font directory does not exist: {font_dir}")
        paths = sorted(
            path.resolve() for path in font_dir.rglob("*") if path.is_file() and path.suffix.lower() in FONT_EXTENSIONS
        )
    else:
        from holocron.utils import find_fonts  # noqa: PLC0415

        paths = [Path(path).resolve() for path in find_fonts("".join(alphabet))]

    if not paths:
        raise ValueError("no local font files found")
    return tuple(FontRecord(path, str(path)) for path in paths), None


def inspect_fonts(records, alphabet):
    """Reject missing glyphs and case-collapsing fonts instead of learning tofu labels.

    Returns:
        inspected records supporting the complete alphabet

    Raises:
        ValueError: if a font lacks glyphs or renders lowercase as uppercase
    """
    try:
        from holocron_print import glyphs  # noqa: PLC0415
    except ImportError:
        # The original line trainer also runs without the OCR extension.
        glyphs = None

    visible = [char for char in alphabet if char != " "]
    inspected, supported = _inspect_fonts(visible, records, 32, glyphs=glyphs)
    complete = set.intersection(*({record.path for record in group} for group in supported))
    result = []
    for record in inspected:
        if record.path not in complete:
            raise ValueError(f"font does not support the complete alphabet: {record.path}")
        font = ImageFont.truetype(str(record.path), 28)
        for char in string.ascii_lowercase:
            if char in alphabet and char.upper() in alphabet:
                lower, upper = font.getmask(char), font.getmask(char.upper())
                if lower.size == upper.size and bytes(lower) == bytes(upper):
                    raise ValueError(f"font collapses case for {char!r}: {record.path}")
        result.append(record)
    return tuple(result)


def split_fonts(records, held_out):
    """Hold out complete font families, including all of their styles.

    Returns:
        disjoint training and held-out font records

    Raises:
        ValueError: if the split is empty or requests an unknown family
    """
    held_out = set(held_out)
    available = {record.family for record in records}
    if held_out - available:
        raise ValueError(f"unknown held-out families: {sorted(held_out - available)}")
    train = tuple(record for record in records if record.family not in held_out)
    test = tuple(record for record in records if record.family in held_out)
    if not train or not test:
        raise ValueError("both training and held-out font families are required")
    return train, test


@lru_cache(maxsize=256)
def load_font(path, size):
    return ImageFont.truetype(path, size)
