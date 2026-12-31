# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Generate one document at a time. All variants of a source share the same reading order."""

import hashlib
from contextlib import nullcontext

from . import receipt_layouts
from .backdrops import material
from .capture import CAPTURES, MODES, _corners, annotations, capture, project_capture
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
    templates=(),
    backdrops=None,
):
    """Yield (PIL image, annotations) pairs, independent of iteration order and shard boundaries.

    Selects one language and layout per seed. Explicit captures and renderers
    produce their Cartesian product. Pass the result of read_scenes for local
    synthetic backgrounds. Without a capture list, rotate the four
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
    with browser() if set(renderers).intersection(BROWSER_RENDERERS) else nullcontext() as session:
        for index in range(seed, seed + count):
            layout = layouts[index % len(layouts)]
            cycle, language = divmod(index // len(layouts), len(languages))
            lang = languages[language]
            planner = receipt if layout in {"receipt", "register"} else scene if layout in SCENES else compose
            shape = None
            if templates and planner is receipt:
                # Visit every template in each language before repeating a capture.
                cycle, slot = divmod(cycle, len(templates))
                shape = templates[slot]
                cycle += slot
            kind = (
                layout if layout in {"signs", "keyboard"} else "display" if layout in {"screen", "monitor"} else "table"
            )
            assets = (backdrops or {}).get(kind)
            texture = display = backdrop = None
            if assets:
                # Cover the bank before reusing a surface. Rotate even banks on the next pass for bilingual runs.
                batch, place = divmod(index // len(layouts), len(assets))
                backdrop = assets[(place + (batch if len(assets) % 2 == 0 else 0)) % len(assets)]
                texture = material(backdrop, index)
                if kind == "display":
                    display = backdrop.panels[0]
            if shape is not None:
                plan = receipt_layouts.replay(records, index, layout, lang, shape)
            elif backdrop and kind in {"signs", "keyboard"}:
                plan = scene(records, index, layout, lang, (texture, backdrop))
            else:
                plan = planner(records, index, layout, lang)
            fields = (
                {s.kind: s.text for s in plan.slots if s.kind in {"company", "date", "total"}}
                if planner is receipt
                else {}
            )
            source = f"print-v1-{index}-{lang}-{layout}"
            # Vary acquisition across layouts in a batch and across repeats
            # of the same (layout, language) pair, even for one-layout runs.
            modes = captures or (CAPTURES[(index % len(layouts) + cycle) % len(CAPTURES)],)
            dark = index // len(layouts) % 4 in {1, 2}
            for renderer in renderers:
                clean, positions = paint(plan, renderer, session, advances=detail != "line", dark=dark)
                framing = ()
                if layout == "signs" or (layout == "keyboard" and texture):
                    framing = [q for q, _ in positions] + [_corners(r["source_box"]) for _, r in plan.graphics]
                if dark and layout in {"graphics", "equipment"}:
                    clean = clean.point(lambda p: 255 - p)
                if fields:
                    clean = thermal_print(clean, index, faded=layout == "register")
                for mode in modes:
                    capture_seed = int.from_bytes(hashlib.sha256(f"{source}-{mode}".encode()).digest()[:8], "big")
                    image, matrix, settings = capture(
                        clean,
                        mode,
                        capture_seed,
                        threads=threads,
                        layout=layout,
                        framing=framing,
                        desk=texture if kind in {"table", "display"} else None,
                        display=display,
                    )
                    curl = settings.get("curl")
                    lines = annotations(plan, positions, matrix, detail, curl)
                    regions = [
                        {
                            **item,
                            "quad": project_capture(matrix, _corners(item["source_box"]), curl, clean.size).tolist(),
                        }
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
                            **({"backdrop_sha256": backdrop.digest} if backdrop else {}),
                            "lines": lines,
                            **({"fields": fields} if fields else {}),
                            **({"regions": regions} if regions else {}),
                            "text": "\n".join(line["text"] for line in lines),
                        },
                    )
                del clean
