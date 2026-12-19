# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Synthetic printed English and French documents."""

import string
from dataclasses import dataclass

from PIL import Image

ALPHABET = string.digits + string.ascii_uppercase + string.ascii_lowercase + " .,;:!?-+/=()@%$#'\"_&"

DOCUMENT_ALPHABET = ALPHABET + "éèêëàâäîïôöùûüçÿœæÉÈÊËÀÂÄÎÏÔÖÙÛÜÇŸŒÆ«»’–—°€…“”·[]*<>|£"  # noqa: RUF001

ROLES = ("title", "body", "cell", "footer")


@dataclass(frozen=True)
class Line:
    text: str
    box: tuple[int, int, int, int]
    role: str
    row: int = -1
    column: int = -1


@dataclass
class Document:
    image: Image.Image
    lines: list[Line]
    language: str
    layout: str
    quads: list | None = None
    renderer: str | None = None
