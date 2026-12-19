import json
import random
from pathlib import Path

import holocron_print as native
import matplotlib as mpl
import numpy as np
import pytest
from PIL import Image, ImageDraw

from references.recognition import export, train_document, train_mixed
from references.recognition.data import inspect_fonts
from references.recognition.documents import DOCUMENT_ALPHABET
from references.recognition.evaluate_document import external_pages
from references.recognition.ocr import DocumentOCR
from references.recognition.runtime import CompactOCR, read_codes, rectified_strip
from references.recognition.synth_ocr import training_records
from synthetic.documents import __main__ as exporter
from synthetic.documents.audit import audit, check_geometry, check_text
from synthetic.documents.capture import annotations, capture
from synthetic.documents.corpus import Corpus, document
from synthetic.documents.engine import CAPTURES, LAYOUTS, variants
from synthetic.documents.layout import Face, Plan, Slot
from synthetic.documents.raster import paint
from synthetic.documents.review import build_review


@pytest.fixture(scope="module")
def records():
    root = Path(mpl.get_data_path()) / "fonts" / "ttf"
    return inspect_fonts([root / "DejaVuSans.ttf", root / "DejaVuSerif.ttf"], DOCUMENT_ALPHABET)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_projection_and_supervision(records, layout):
    text = None
    for image, row in variants(
        records, 86, 1, languages=["fr"], layouts=[layout], captures=("clean", "photo"), detail="character"
    ):
        check_geometry(row)
        check_text(row, "character")
        page = document(image, row)
        assert len(page.lines) > 12
        if text is not None:
            assert text == row["text"]
            assert not np.allclose(row["transform"], np.eye(3))
        text = row["text"]
        for item, quad in zip(row["lines"], page.quads, strict=True):
            if item["role"] == "cell":
                assert item["row"] >= 0
                assert item["column"] >= 0
                assert item["colspan"] >= 1
                assert len(item["cell_quad"]) == 4
            if row["capture"] == "clean":
                np.testing.assert_array_equal(rectified_strip(image, quad), image.crop(item["source_box"]))
        if layout == "directory":
            assert any(a.box[1] > b.box[1] + image.height / 2 for a, b in zip(page.lines, page.lines[1:], strict=False))
    row["lines"][0]["quad"][0][0] += 3
    with pytest.raises(ValueError, match="corners"):
        check_geometry(row)


def test_determinism_independent_of_batches_and_modes(records):
    first = list(variants(records, 40, 2, captures=("clean", "copy")))
    replay = list(variants(records, 41, 1, threads=1, captures=("copy",)))
    assert first[-1][1] == replay[0][1]
    assert first[-1][0].tobytes() == replay[0][0].tobytes()
    assert first[0][1]["source_id"] == first[1][1]["source_id"]
    assert first[0][1]["page_id"] != first[1][1]["page_id"]
    with pytest.raises(ValueError, match="unique choices"):
        next(variants(records, 0, 1, captures=("scan", "scan")))


@pytest.mark.parametrize("renderer", ["rust", "pillow"])
def test_local_orientation_preserves_glyphs_and_edges(records, renderer):
    plan = Plan(1024, 512, "fr", "labels")
    face = Face(records[0], 27, 400)
    for i in range(8):
        x, y = 256 * (i % 4) + 18, 256 * (i // 4) + 114
        plan.slots.append(Slot("Quai 89", x, y, 220, face, "label", i, "center", angle=90 * (i % 4), mirrored=i >= 4))
    image, positions = paint(plan, renderer)
    lines = annotations(plan, positions, np.eye(3), "character")
    upright = image.crop(lines[0]["source_box"])
    for line in lines:
        np.testing.assert_array_equal(rectified_strip(image, line["quad"]), upright)
    check_text({"lines": lines, "text": "\n".join(item["text"] for item in lines)}, "character")
    for _, row in variants(
        records, 73, 1, layouts=("labels",), renderers=(renderer,), captures=("photo",), detail="character"
    ):
        check_geometry(row)
        check_text(row, "character")
        mirrored = next(line for line in row["lines"] if line.get("mirrored"))
        mirrored["mirrored"] = False
        with pytest.raises(ValueError, match="orientation"):
            check_geometry(row)


def test_dispatch_separates_graphics_and_captions(records):
    pytest.importorskip("zxingcpp")
    for image, row in variants(
        records, 110, 4, layouts=("dispatch",), renderers=("rust",), captures=("clean", "photo"), detail="word"
    ):
        check_geometry(row)
        check_text(row, "word")
        assert {item["kind"] for item in row["regions"]} == {"qr", "barcode", "plate", "icon", "chart"}
        codes = [item for item in row["regions"] if "payload" in item]
        assert len(codes) == 2
        if row["capture"] == "clean":
            decoded = read_codes(image)
            assert [(c["symbology"], c["payload"]) for c in decoded] == [
                (r.get("symbology", "QRCode"), r["payload"]) for r in codes
            ]
            for hit, ref in zip(decoded, codes, strict=True):
                x, y, right, bottom = ref["source_box"]
                cx, cy = np.mean(hit["quad"], axis=0)
                assert x < cx < right
                assert y < cy < bottom
        for line in row["lines"]:
            if line["kind"] in {"tick", "axis", "plate"}:
                assert row["regions"][line["region"]]["kind"] == ("plate" if line["kind"] == "plate" else "chart")


def test_codes_keep_duplicate_values_and_rotated_positions():
    zx = pytest.importorskip("zxingcpp")
    value = "  Quai 5 / Zürich\n"
    pixels = zx.write_barcode_to_image(zx.create_barcode(value, zx.QRCode), scale=5)
    symbol = Image.fromarray(np.asarray(pixels))
    page = Image.new("L", (600, 300), 255)
    assert read_codes(page) == []
    for x in (50, 350):
        page.paste(symbol, (x, 50))
    codes = read_codes(page.transpose(Image.Transpose.ROTATE_90))
    assert [code["payload"] for code in codes] == [value, value]
    assert codes[0]["box"][3] < 300 < codes[1]["box"][1]


def _export_splits(records, tmp_path):
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    for r in records:
        (fonts / r.path.name).write_bytes(r.path.read_bytes())
    common = [
        "--font-dir",
        str(fonts),
        "--held-out",
        records[1].family,
        "--pages",
        "1",
        "--seed",
        "7",
        "--layouts",
        "invoice",
        "--captures",
        *CAPTURES,
        "--detail",
        "character",
    ]
    for split in ("train", "held"):
        target = tmp_path / split
        args = exporter.get_parser().parse_args([*common, "--split", split, "--output", str(target)])
        exporter.main(args)
        counts = audit(target / "pages.jsonl")
        assert counts["pages"] == 4
        assert counts["sources"] == 1
        assert counts["families"] == 1
        assert counts["low_contrast"] == 0
        with pytest.raises(FileExistsError):
            exporter.main(args)
    return fonts


def test_pipeline_and_holdout_guards(records, tmp_path, monkeypatch):
    fonts = _export_splits(records, tmp_path)
    train = tmp_path / "train" / "pages.jsonl"
    held = tmp_path / "held" / "pages.jsonl"
    with pytest.raises(ValueError, match="held-out"):
        Corpus(held)
    with pytest.raises(ValueError, match="held-out"):
        next(training_records(held, [], []))
    corpus = Corpus(train)
    with pytest.raises(ValueError, match="source group"):
        next(external_pages(held, corpus.sources))
    assert next(external_pages(held))[1].lines[0].role == "header"
    viewer = build_review(held, limit=1).read_text()
    assert "<!-- ROWS -->" not in viewer
    assert "invoice-pillow-clean.png" in viewer
    assert "invoice-pillow-photo.png" not in viewer
    page = next(corpus.windows(random.Random(8), size=1))[0]  # noqa: S311
    assert page.quads
    assert [line.role for line in page.lines[:3]] == ["header", "header", "title"]
    assert sum(line.role == "cell" for line in page.lines) > 0
    args = train_document.get_parser().parse_args([
        "--font-dir",
        str(fonts),
        "--refine-steps",
        "1",
        "--corpus",
        str(train),
        "--output-dir",
        str(tmp_path / "net"),
        "--device",
        "cpu",
        "--detector-steps",
        "1",
        "--reader-steps",
        "1",
        "--layout-steps",
        "1",
        "--threads",
        "1",
    ])
    train_document.main(args)
    engine = DocumentOCR(tmp_path / "net" / "ocr.pth")
    assert engine.metadata["corpus_sha256"] == corpus.recipe["pages_sha256"]
    assert set(engine.metadata["external_groups"]) == corpus.sources
    assert len(engine.recognize(page.image, [page.lines[0].box], quads=page.quads[:1])) == 1
    assert engine.metadata["history"][-1]["stage"] == "refine"
    with pytest.raises(ValueError, match="held-out"):
        corpus.include(held, [])
    with pytest.raises(ValueError, match="no eligible"):
        corpus.include(train, [], held_out=[records[0].family])
    runtime = _export_with_retry(args.output_dir / "ocr.pth", tmp_path / "bundle", monkeypatch)
    boxes = [line.box for line in page.lines[:5]]
    assert runtime.recognize(page.image, boxes, batch_size=3) == engine.recognize(page.image, boxes, batch_size=3)
    _check_mixed(args.output_dir / "ocr.pth", train, fonts, records, tmp_path, engine)
    image_path = train.parent / json.loads(train.read_text().splitlines()[0])["image"]
    image_path.write_bytes(b"damage")
    with pytest.raises(ValueError, match="checksum"):
        audit(train)
    train.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        Corpus(train)


def _check_mixed(base, train, fonts, records, root, engine):
    scenes = root / "scenes"
    args = [f"--font-dir={fonts}", f"--held-out={records[1].family}", "--pages=3", "--renderers=rust"]
    exporter.main(
        exporter.get_parser().parse_args([*args, "--layouts", "labels", "margin", "plates", "--output", str(scenes)])
    )
    target = root / "mixed"
    train_mixed.main(
        train_mixed.get_parser().parse_args([
            str(base),
            f"--documents={train}",
            f"--scenes={scenes / 'pages.jsonl'}",
            f"--font-dir={fonts}",
            "--detector-steps=2",
            "--direction-steps=2",
            "--threads=1",
            f"--output-dir={target}",
        ])
    )
    mixed = DocumentOCR(target / "ocr.pth")
    assert sum(mixed.metadata["parameters"].values()) < 320000
    assert audit(scenes / "pages.jsonl")["sources"] == 3
    for name in ("reader", "layout", "detector"):
        original = getattr(engine, name)
        branch = mixed.detector.base if name == "detector" else getattr(mixed, name)
        for a, b in zip(original.state_dict().values(), branch.state_dict().values(), strict=True):
            np.testing.assert_array_equal(a.numpy(), b.numpy())
    bundle = root / "cpu"
    with pytest.raises(ValueError, match="full precision"):
        export.export(target / "ocr.pth", bundle, corpus=train)
    export.export(target / "ocr.pth", bundle)
    cpu = CompactOCR(bundle)
    for name, shape in (("detector", (1, 1, 80, 112)), ("direction", (7, 1, 16, 96))):
        x = np.random.default_rng(42).random(shape, dtype=np.float32)
        for a, b in zip(mixed._run(name, images=x), cpu._run(name, images=x), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


def _export_with_retry(checkpoint, bundle, monkeypatch):
    def fail_validation(path):
        assert path.is_file()
        raise ValueError("invalid graph")

    with monkeypatch.context() as patch:
        patch.setattr(export, "_compact_names", fail_validation)
        with pytest.raises(ValueError, match="invalid graph"):
            export.export(checkpoint, bundle)
    assert not bundle.exists()
    export.export(checkpoint, bundle)
    with pytest.raises(FileExistsError):
        export.export(checkpoint, bundle)
    return CompactOCR(bundle)


def test_photocopy_preserves_thin_statement_dashes():
    page = Image.new("L", (512, 768), 255)
    draw = ImageDraw.Draw(page)
    for y in range(50, 720, 32):
        draw.rectangle((240, y, 260, y + 1), fill=0)
    result, transform, _ = capture(page, "copy", 14)
    for y in range(50, 720, 32):
        x0, y0, z = transform @ np.array([250, y, 1])
        x, y_center = round(x0 / z), round(y0 / z)
        patch = result.crop((x - 8, y_center - 4, x + 8, y_center + 4))
        low, high = patch.getextrema()
        assert high - low > 24


def test_pdf_and_screen_are_paired_with_pillow(records):
    pytest.importorskip("pypdfium2")
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runtime:
        try:
            session = runtime.chromium.launch()
        except playwright.Error as error:
            if "Executable doesn't exist" in str(error):
                pytest.skip("install the optional Chromium binary to run renderer tests")
            raise
        session.close()
    samples = list(
        variants(
            records,
            13,
            1,
            layouts=("paper",),
            captures=("clean",),
            renderers=("pillow", "chromium", "pdf"),
            detail="character",
        )
    )
    assert len({row["text"] for _, row in samples}) == 1
    assert len({image.tobytes() for image, _ in samples}) == 3
    for _, row in samples:
        check_geometry(row)
        check_text(row, "character")


@pytest.mark.parametrize("language", ["en", "fr"])
def test_invoice_amounts_and_coordinates(records, language):
    _, row = next(variants(records, 42, 1, languages=(language,), layouts=("invoice",), captures=("clean",)))

    def cents(value):
        return int(value.replace(" ", "").replace(".", "").replace(",", ""))

    total = 0
    cells = {}
    for line in row["lines"]:
        if line["role"] == "cell":
            left, top = line["cell_quad"][0]
            right, bottom = line["cell_quad"][2]
            x0, y0, x1, y1 = line["bbox"]
            assert left <= x0 < x1 <= right
            assert top <= y0 < y1 <= bottom
            cells.setdefault(line["row"], []).append(line["text"])
    for _, _, qty, price, amount in list(cells.values())[1:]:
        assert int(qty) * cents(price) == cents(amount)
        total += cents(amount)
    due = next(line["text"] for line in row["lines"] if line["kind"] == "total")
    assert total == cents(due.split("   ")[1][:-4])


def test_capture_balancing_and_paired_seeds(records):
    samples = variants(records, 0, 4, languages=("fr",), layouts=("invoice",), detail="line")
    assert [row["capture"] for _, row in samples] == list(CAPTURES)
    paired = list(variants(records, 0, 1, captures=("scan", "photo")))
    assert paired[0][1]["lines"][0]["source_box"] == paired[1][1]["lines"][0]["source_box"]
    assert paired[0][1]["lines"][0]["quad"] != paired[1][1]["lines"][0]["quad"]


def test_native_sampling_edges():
    # Clamping a one-pixel image should preserve its value at any scale.
    assert native.resize(b"x", (1, 1), (7, 3), False, 2) == b"x" * 21
    assert native.blur(b"x", (1, 1), 0.6, 2, 1) == b"x"
    with pytest.raises(ValueError, match="plane"):
        native.resize(b"x", (1, 2), (7, 3), True, 1)


def test_native_text_and_advances(records):
    data = records[0].path.read_bytes()
    texts = ["AV office", "Été, cœur — 15 €", "fifteen", "AV office"]
    assert native.glyphs(data, "é 你", 19) == [True, False, False]
    strips = native.strips(data, 19, 400, 0, texts)
    assert strips[0] == strips[-1]
    for text, (size, mask, edges) in zip(texts, strips, strict=True):
        assert len(mask) == size[0] * size[1]
        assert max(mask) > 160
        assert len(edges) == len(text) + 1
        assert all(np.diff(edges) > 0)
    spaced = native.strips(data, 19, 400, 1, texts)
    assert spaced[0][0][0] > strips[0][0][0]
    justified = native.strips(data, 19, 400, 0, texts, False, 6)
    assert justified[0][2][-1] == pytest.approx(strips[0][2][-1] + 6)
    assert justified[2] == strips[2]
    with pytest.raises(ValueError, match="font"):
        native.strips(b"broken", 19, 400, 0, texts)
    with pytest.raises(ValueError, match="missing glyph"):
        native.strips(data, 19, 400, 0, ["A你"])


def test_rust_pages_replay_without_a_browser(records, monkeypatch):
    monkeypatch.setattr("synthetic.documents.engine.browser", lambda: pytest.fail("browser launched"))
    args = {"captures": ("clean", "photo"), "detail": "character", "languages": ("fr",), "layouts": ("paper",)}
    paired = list(variants(records, 61, 1, renderers=("pillow", "rust"), **args))
    for (other, reference), (image, row), (replay, labels) in zip(
        paired[:2], paired[2:], variants(records, 61, 1, renderers=("rust",), **args), strict=True
    ):
        assert row == labels
        assert row["text"] == reference["text"]
        assert row["source_id"] == reference["source_id"]
        assert row["transform"] == reference["transform"]
        assert row["renderer"] == "rust"
        assert image.tobytes() == replay.tobytes()
        assert image.tobytes() != other.tobytes()
        check_geometry(row)
        check_text(row, "character")


def test_export_failure_does_not_finalize_manifest(records, tmp_path, monkeypatch):
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    for r in records:
        (fonts / r.path.name).write_bytes(r.path.read_bytes())
    target = tmp_path / "out"
    args = exporter.get_parser().parse_args([
        "--font-dir",
        str(fonts),
        "--held-out",
        records[1].family,
        "--pages",
        "1",
        "--output",
        str(target),
    ])

    def fail(*_args):
        raise OSError("failed write")

    monkeypatch.setattr(exporter, "_write", fail)
    with pytest.raises(OSError, match="failed write"):
        exporter.main(args)
    assert not (target / "pages.jsonl").exists()
    assert not (target / "recipe.json").exists()
