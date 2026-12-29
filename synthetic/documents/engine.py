# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Generate one document at a time. All variants of a source share the same reading order."""

import hashlib
from contextlib import nullcontext
from functools import partial

from . import receipt_layouts
from .capture import CAPTURES, MODES, _corners, _project, annotations, capture
from .layout import ALL_LAYOUTS, LAYOUTS, SCENES, compose
from .raster import BROWSER_RENDERERS, RENDERERS, browser, paint
from .receipts import receipt, thermal_print
from .scenes import scene


def variants(
    records,
    seed,
    count,
    *,
    renderers=("pillow",),
    captures=None,
    layouts=LAYOUTS,
    languages=("en", "fr"),
    detail="word",
    threads=4,
    vocabulary=(),
    templates=(),
):
    """Yield (PIL image, annotations) pairs, independent of iteration order and shard boundaries.

    Selects one language and layout per seed. Explicit captures and renderers
    produce their Cartesian product. Without a capture list, rotate the four
    acquisition modes across successive occurrences of each layout.

    Yields:
        The captured image and its JSON-serializable metadata and labels.

    Raises:
        ValueError: for an empty or invalid recipe
    """
    if not 1 <= threads <= 8:
        raise ValueError("use between 1 and 8 image workers")
    if count < 1 or seed < 0 or not records:
        raise ValueError("use a nonnegative seed, a positive page count and at least one font")
    for chosen, available in [
        (renderers, RENDERERS),
        (captures if captures is not None else CAPTURES, MODES),
        (layouts, ALL_LAYOUTS),
        (languages, ("en", "fr")),
    ]:
        if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(available):
            raise ValueError(f"expected unique choices from {available}")
    render_scene = partial(scene, vocabulary=vocabulary)
    with browser() if set(renderers).intersection(BROWSER_RENDERERS) else nullcontext() as session:
        for index in range(seed, seed + count):
            layout = layouts[index % len(layouts)]
            cycle, language = divmod(index // len(layouts), len(languages))
            lang = languages[language]
            planner = receipt if layout in {"receipt", "register"} else render_scene if layout in SCENES else compose
            shape = None
            if templates and planner is receipt:
                # Visit every template in each language before repeating a capture.
                cycle, slot = divmod(cycle, len(templates))
                shape = templates[slot]
                cycle += slot
            plan = (
                receipt_layouts.replay(records, index, layout, lang, shape)
                if shape
                else planner(records, index, layout, lang)
            )
            fields = (
                {s.kind: s.text for s in plan.slots if s.kind in {"company", "date", "total"}}
                if planner is receipt
                else {}
            )
            source = f"print-v1-{index}-{lang}-{layout}"
            # Vary acquisition across layouts in a batch and across repeats
            # of the same (layout, language) pair, even for one-layout runs.
            modes = captures or (CAPTURES[(index % len(layouts) + cycle) % len(CAPTURES)],)
            for renderer in renderers:
                clean, positions = paint(plan, renderer, session, advances=detail != "line")
                reverse = layout in {"screen", "graphics", "equipment", "keyboard", "controls", "monitor"}
                if reverse and index // len(layouts) % 4 in {1, 2}:
                    clean = clean.point(lambda p: 255 - p)
                if fields:
                    clean = thermal_print(clean, index, faded=layout == "register")
                for mode in modes:
                    capture_seed = int.from_bytes(hashlib.sha256(f"{source}-{mode}".encode()).digest()[:8], "big")
                    tabletop = shape is not None and mode in {"photo", "camera"}
                    paper = receipt_layouts.shade(clean, shape, index) if tabletop else clean
                    image, matrix, settings = capture(
                        paper, mode, capture_seed, threads=threads, extend=tabletop, layout=layout
                    )
                    lines = annotations(plan, positions, matrix, detail)
                    regions = [
                        {**item, "quad": _project(matrix, _corners(item["source_box"])).tolist()}
                        for _, item in plan.graphics
                    ]
                    yield (
                        image,
                        {
                            "source_id": source,
                            "page_id": f"{source}-{renderer}-{mode}",
                            "seed": index,
                            "language": lang,
                            "document_type": layout,
                            "renderer": renderer,
                            "capture": mode,
                            "width": image.width,
                            "height": image.height,
                            "source_size": list(clean.size),
                            "transform": matrix.tolist(),
                            "capture_seed": capture_seed,
                            "acquisition": settings,
                            "lines": lines,
                            **({"fields": fields} if fields else {}),
                            **({"regions": regions} if regions else {}),
                            "text": "\n".join(line["text"] for line in lines),
                        },
                    )
