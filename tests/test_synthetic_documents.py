import json
import random
from importlib.util import find_spec
from pathlib import Path

import holocron_print as native
import matplotlib as mpl
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from references.recognition import export, train_document, train_mixed, train_router
from references.recognition.data import inspect_fonts
from references.recognition.documents import DOCUMENT_ALPHABET
from references.recognition.evaluate_document import external_pages
from references.recognition.ocr import DocumentOCR, ReceiptReader
from references.recognition.runtime import CompactOCR, rectified_strip
from references.recognition.synth_ocr import training_records
from synthetic.documents import __main__ as exporter
from synthetic.documents import lines, receipt_layouts
from synthetic.documents.audit import audit, check_geometry, check_text
from synthetic.documents.backdrops import read_scenes
from synthetic.documents.capture import annotations, capture, project_capture
from synthetic.documents.corpus import Corpus, document
from synthetic.documents.engine import CAPTURES, variants
from synthetic.documents.layout import CAMERA_LAYOUTS, PRINT_LAYOUTS, Face, Plan, Slot
from synthetic.documents.raster import paint
from synthetic.documents.receipts import receipt_text
from synthetic.documents.review import build_review


@pytest.fixture(scope="module")
def records():
    root = Path(mpl.get_data_path()) / "fonts" / "ttf"
    return inspect_fonts([root / "DejaVuSans.ttf", root / "DejaVuSerif.ttf"], DOCUMENT_ALPHABET)


@pytest.mark.parametrize("layout", [*PRINT_LAYOUTS, "receipt", "register"])
def test_projection_and_supervision(records, layout):
    text = None
    modes = {"form": ("fax", "archive"), "receipt": ("thermal", "archive"), "register": ("photo", "archive")}
    for image, row in variants(
        records,
        86,
        1,
        languages=["fr"],
        layouts=[layout],
        captures=("clean", *modes.get(layout, ("photo",))),
        detail="character",
    ):
        check_geometry(row)
        check_text(row, "character")
        if row["capture"] == "archive":
            assert image.mode == ("L" if layout == "form" else "RGB")
        page = document(image, row)
        assert len(page.lines) > 12
        quad = page.quads[0]
        np.testing.assert_array_equal(rectified_strip(np.asarray(image), quad), rectified_strip(image, quad))
        if layout in {"receipt", "register"}:
            with pytest.raises(ValueError, match="receipt fields"):
                check_text({**row, "fields": {**row["fields"], "total": "wrong"}}, "line")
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
                np.testing.assert_array_equal(rectified_strip(image, quad), image.crop(item["source_box"]).convert("L"))
        if layout in {"directory", "columns"}:
            assert any(a.box[1] > b.box[1] + image.height / 2 for a, b in zip(page.lines, page.lines[1:], strict=False))
    row["lines"][0]["quad"][0][0] += 3
    with pytest.raises(ValueError, match="corners"):
        check_geometry(row)


def test_receipt_reconstruction(tmp_path, records):
    profile = tmp_path / "geometry.jsonl"
    boxes = [[16, y, 128, y + 14] for y in range(10, 160, 30)] + [[165, 70, 212, 84]]
    profile.write_text(json.dumps({"width": 230, "height": 180, "boxes": boxes[::-1]}))
    shapes = receipt_layouts.load_layouts(profile)
    assert [len(row[2]) for row in shapes[0][2]] == [1, 1, 2, 1, 1]
    pages = variants(records, 12, 2, layouts=["receipt"], templates=shapes, captures=["clean", "photo"])
    clean, photo, other, _ = [r for _, r in pages]
    check_geometry(photo)
    check_text(photo, "word")
    assert clean["fields"] == photo["fields"] != other["fields"]
    assert photo["lines"][-1]["text"] == photo["fields"]["total"]
    width, height, rows = shapes[0]
    pages = variants(records, 0, 4, layouts=["receipt"], templates=[*shapes, (width + 20, height, rows)])
    assert {(r["source_size"][0], r["language"]) for _, r in pages} == {
        (w, lang) for w in (width, width + 20) for lang in ("en", "fr")
    }
    profile.write_text(json.dumps({"width": 230, "height": 180, "boxes": []}))
    with pytest.raises(ValueError, match="no usable"):
        receipt_layouts.load_layouts(profile)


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
    _, row = next(variants(records, 73, 1, layouts=("labels",), renderers=(renderer,), captures=("photo",)))
    check_geometry(row)
    next(line for line in row["lines"] if line.get("mirrored"))["mirrored"] = False
    with pytest.raises(ValueError, match="orientation"):
        check_geometry(row)


def test_dispatch_separates_graphics_and_captions(records):
    zx = pytest.importorskip("zxingcpp")
    for image, row in variants(
        records, 110, 4, layouts=("dispatch",), renderers=("rust",), captures=("clean", "photo"), detail="word"
    ):
        check_geometry(row)
        check_text(row, "word")
        assert {item["kind"] for item in row["regions"]} == {"qr", "barcode", "plate", "icon", "chart"}
        if row["capture"] == "clean":
            for region in row["regions"]:
                if region["kind"] in {"barcode", "qr"}:
                    decoded = zx.read_barcode(image.crop(region["source_box"]))
                    assert decoded is not None
                    assert decoded.text == region["payload"]
        for line in row["lines"]:
            if line["kind"] in {"tick", "axis", "plate"}:
                assert row["regions"][line["region"]]["kind"] == ("plate" if line["kind"] == "plate" else "chart")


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
    assert "invoice-pillow-photo.jpg" not in viewer
    assert "invoice-pillow-photo.jpg" in build_review(held).read_text()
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
    _check_mixed(args.output_dir / "ocr.pth", train, fonts, records[1].family, engine)
    norm = engine.reader.encoder[1]
    count, momentum = norm.num_batches_tracked.item(), norm.momentum
    train_document._calibrate(engine.reader.train(), corpus, random.Random(8), torch.device("cpu"), 1)  # noqa: S311
    assert norm.num_batches_tracked.item() == count + 1
    assert norm.momentum == momentum
    image_path = train.parent / json.loads(train.read_text().splitlines()[0])["image"]
    image_path.write_bytes(b"damage")
    with pytest.raises(ValueError, match="checksum"):
        audit(train)
    train.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        Corpus(train)


def test_price_endings():
    rng = random.Random(998)  # noqa: S311
    prices = [receipt_text(rng, 6) for _ in range(1000)]
    assert 400 < sum(p.endswith("0") for p in prices) < 700
    assert 200 < sum(p.endswith((".00", ",00")) for p in prices) < 400


def test_progressive_width_keeps_repeated_characters():
    assert [lines.resolution(i, 5) for i in range(5)] == [0.75, 0.875, 1, 1, 1]
    assert lines.resolution(0, 1) == 1
    for scale in (0.75, 0.875, 1):
        tile, centers = lines.strip_tensor(
            np.full((32, 12), 255, np.uint8), text="1111", edges=range(0, 13, 3), scale=scale
        )
        assert tile.shape[-1] // 4 >= 7
        assert len(set(centers)) == 4


def test_sign_neighbors():
    rng = random.Random(183)  # noqa: S311
    for _ in range(32):
        a, b = lines.sign_pair(rng, True)
        assert sum(c != d for c, d in zip(a, b, strict=True)) == 1
    a = np.array([[0, 0], [20, 0], [20, 20], [0, 20]])
    words = [a, a * [0.25, 0.7] + [21, 3], a + 24]
    merged = a * [1.2, 1] + [1, 0]
    np.testing.assert_array_equal(lines._boundaries(words, [[0, 0, 25, 20]]), words)
    np.testing.assert_array_equal(lines._boundaries(words, [[0, 0, 20, 21]])[0], a * [1, 1.05])
    for crops, pair in [([], a * [1.3, 1]), ([merged], merged)]:
        boxes, _ = lines._sign_boxes(words, [0, 1, 0], crops)
        assert np.allclose(boxes, [*words, pair])


def _check_mixed(base, train, fonts, held, engine):
    root = base.parents[1]
    scenes, target, bundle = root / "scenes", root / "mixed", root / "cpu"
    render = [f"--font-dir={fonts}", f"--held-out={held}", "--renderers=rust"]
    layouts = ["labels", "margin", "plates", "screen", "graphics", "vehicle", "equipment", "signs", "panel", "controls"]
    args = [*render, f"--pages={len(layouts)}", f"--output={scenes}", "--layouts", *layouts]
    exporter.main(exporter.get_parser().parse_args(args))
    assert audit(scenes / "pages.jsonl")["sources"] == len(layouts)
    common = [f"--documents={train}", f"--scenes={scenes / 'pages.jsonl'}", "--threads=1"]
    steps = [f"--font-dir={fonts}", "--detector-steps=2", "--direction-steps=2"]
    train_mixed.main(train_mixed.get_parser().parse_args([str(base), *common, *steps, f"--output-dir={target}"]))
    mixed = DocumentOCR(target / "ocr.pth")
    assert sum(mixed.metadata["parameters"].values()) < 320000
    for name in ("reader", "layout", "detector"):
        branch = mixed.detector.base if name == "detector" else getattr(mixed, name)
        torch.testing.assert_close(getattr(engine, name).state_dict(), branch.state_dict(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="full precision"):
        export.export(target / "ocr.pth", bundle, corpus=train)
    _check_export(mixed, target, bundle)
    if find_spec("zxingcpp"):
        coded = root / "localized"
        args = [str(target / "ocr.pth"), *common, "--code-steps=2", f"--output-dir={coded}"]
        train_mixed.main(train_mixed.get_parser().parse_args(args))
        extended = DocumentOCR(coded / "ocr.pth")
        assert extended.metadata["format"] == 4
        assert sum(extended.metadata["parameters"].values()) < 350000
        coded_detector = extended.detector
        assert not _changed(mixed.detector, coded_detector)
        _check_export(extended, coded, root / "cpu-codes")
        refined, adapted, final, slips = root / "print", root / "receipt", root / "lines", root / "till" / "pages.jsonl"
        args = [*render, "--layouts=receipt", "--pages=1", "--seed=1", f"--output={slips.parent}"]
        exporter.main(exporter.get_parser().parse_args(args))
        assert json.loads(slips.read_text())["fields"]["total"] == "384,75"
        args = [f"--font-dir={fonts}", "--device=cpu", "--threads=1", "--reader-steps=2", "--detector-steps=2"]
        for stage, src, dest, pages in (
            ("print", coded, refined, train),
            ("receipts", refined, adapted, slips),
            ("receipts", adapted, root / "reg", slips),
        ):
            tune = [f"--tune-{stage}={src / 'ocr.pth'}", f"--corpus={pages}", f"--output-dir={dest}"]
            train_document.main(train_document.get_parser().parse_args(args + tune))
        tune = ["--tune-lines", str(root / "reg/ocr.pth"), str(slips), f"--corpus={train}", f"--output-dir={final}"]
        train_document.main(train_document.get_parser().parse_args([*args, *tune, "--line-weight=1"]))
        extended = DocumentOCR(refined / "ocr.pth")
        tuned = DocumentOCR(final / "ocr.pth")
        changed = _changed(tuned.detector, coded_detector)
        assert changed
        assert all(k.startswith(("base.1.decoder", "base.1.bridge", "base.1.classifier")) for k in changed)
        assert isinstance(tuned.reader, ReceiptReader)
        torch.testing.assert_close(tuned.reader.base.state_dict(), extended.reader.state_dict(), rtol=0, atol=0)
        daily = root / "fields"
        args = [str(final / "ocr.pth"), *common, f"--font-dir={fonts}", f"--output-dir={daily}"]
        train_mixed.main(train_mixed.get_parser().parse_args([*args, "--code-steps=1", "--field-steps=2"]))
        _check_profiles(extended, (tuned, final, 1), (DocumentOCR(daily / "ocr.pth"), daily, 3))
        _check_print(daily / "ocr.pth", slips, root / "reader6", fonts)
        _check_signs(daily / "ocr.pth", root / "signs", [*common, *steps])


def _changed(model, previous):
    state = previous.state_dict()
    return {k for k, v in model.state_dict().items() if not torch.equal(v, state[k])}


def _check_print(checkpoint, pages, folder, fonts):
    args = [f"--tune-print={checkpoint}", f"--corpus={pages}", f"--output-dir={folder}", f"--font-dir={fonts}"]
    train_document.main(train_document.get_parser().parse_args([*args, "--reader-steps=6", "--device=cpu"]))
    active, previous = DocumentOCR(folder / "ocr.pth"), DocumentOCR(checkpoint)
    assert active.metadata["parameters"] == previous.metadata["parameters"]
    assert active.metadata["fine_print"]
    changed = _changed(active.reader, previous.reader)
    assert changed
    assert all(k.startswith("adjust.") and ".plate." not in k and not k.endswith("field") for k in changed)


def _check_signs(checkpoint, folder, args):
    def train(src, dst, *options):
        cli = [str(src), *args, *options, f"--output-dir={dst}"]
        train_mixed.main(train_mixed.get_parser().parse_args(cli))
        return DocumentOCR(dst / "ocr.pth")

    with pytest.raises(ValueError, match="joint-weight"):
        train(checkpoint, folder, "--field-steps=7", "--joint-weight=0.2")
    scene = train(checkpoint, folder, "--field-steps=40")  # Include joint weight averaging.
    cpu = _check_export(scene, folder, folder / "onnx")
    assert cpu.metadata["signs"]
    assert scene.metadata["history"][-1]["stage"] == "joint"
    x = {"images": np.ones((1, 1, 32, 96), np.float32), "lengths": np.array([24]), "profile": np.float32([0, 4, 0])}
    keys = train(folder / "ocr.pth", folder / "keys", "--detector-steps=0", "--key-steps=2")
    assert keys.metadata["keys"]
    assert keys.metadata["parameters"] == scene.metadata["parameters"]
    adapted = train(folder / "keys/ocr.pth", folder / "adapt", "--field-steps=2", "--joint-weight=0.2")
    assert adapted.metadata["keys"]
    assert adapted.metadata["parameters"] == scene.metadata["parameters"]
    optical = train(folder / "keys/ocr.pth", folder / "optical", "--field-steps=5", "--detector-steps=0")
    assert optical.metadata["keys"]
    assert not _changed(optical.detector, keys.detector)
    assert _changed(optical.reader, keys.reader) == {f"adjust.{i}.field" for i in range(5)}
    np.testing.assert_array_equal(keys._run("reader", **x), scene._run("reader", **x))
    np.testing.assert_allclose(scene._run("reader", **x), cpu._run("reader", **x), atol=1e-4)
    refined = train(folder / "ocr.pth", folder / "geometry")
    assert sum(refined.metadata["parameters"].values()) < 350000
    for model in ("reader", "direction", "layout"):
        a, b = (getattr(net, model).state_dict() for net in (scene, refined))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    state = refined.detector.state_dict()
    changed = [k for k, v in scene.detector.state_dict().items() if not torch.equal(v, state[k])]
    assert changed
    assert all(k.startswith("oriented.") for k in changed)
    assert scene.metadata["scene_order"] == refined.metadata["scene_order"]
    assert refined.metadata["parameters"]["order"] == len(refined.metadata["scene_order"]) == 17
    data = torch.load(folder / "ocr.pth", map_location="cpu", weights_only=True)
    images = np.random.default_rng(42).integers(256, size=(2, 256, 256), dtype=np.uint8)
    router = train_router._fit(images, np.array([[2, 3], [3, 5]]), np.array([False, True]), torch.device("cpu"), 1, 42)
    train_router._attach(data, router)
    assert sum(data["parameters"].values()) == sum(scene.metadata["parameters"].values()) + 2
    torch.save(data, folder / "routed.pth")
    auto = DocumentOCR(folder / "routed.pth")
    lines = torch.rand(12, 10)
    torch.testing.assert_close(scene.layout(lines), auto.layout(lines))
    export.export(folder / "routed.pth", folder / "routed")
    runtime = CompactOCR(folder / "routed")
    inputs = {"images": np.ones((1, 1, 128, 128), np.float32), "aspect": np.zeros(1, np.float32)}
    np.testing.assert_allclose(runtime._run("router", **inputs), auto._run("router", **inputs), atol=1e-5)


def _check_profiles(extended, *models):
    for tuned, folder, count in models:
        assert sum(tuned.metadata["parameters"].values()) < 350000
        cpu = _check_export(tuned, folder, folder / "onnx")
        x = {"images": np.ones((1, 1, 32, 96), np.float32), "lengths": np.array([24], np.int64)}
        (original,) = extended._run("reader", **x)
        for profile in np.eye(count + 1, dtype=np.float32)[:, :count]:
            (out,) = cpu._run("reader", **x, profile=profile)
            np.testing.assert_allclose(out, tuned._run("reader", **x, profile=profile)[0], atol=1e-4)
            assert np.allclose(out, original, atol=1e-5) == (not profile.any())


def _check_export(mixed, target, bundle):
    export.export(target / "ocr.pth", bundle)
    cpu = CompactOCR(bundle)
    assert cpu.metadata.get("register", False) == ("register" in mixed.metadata)
    for name, shape in (("detector", (1, 1, 80, 112)), ("direction", (7, 1, 16, 96))):
        x = np.random.default_rng(42).random(shape, dtype=np.float32)
        outputs = mixed._run(name, images=x)
        for a, b in zip(outputs, cpu._run(name, images=x), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
        if name == "detector" and mixed.metadata.get("signs"):
            for engine in mixed, cpu:
                page, *maps = engine._run(name, images=x, skip_upright=True)
                assert page is None
                for a, b in zip(outputs[1:], maps, strict=True):
                    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
    return cpu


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


def test_projected_surfaces(records, tmp_path):
    image = tmp_path / "window.png"
    Image.new("RGB", (512, 320), (19, 58, 87)).save(image)
    path = tmp_path / "scenes.jsonl"
    panel = [40, 75, 480, 22, 476, 124, 32, 214]
    row = {"image": image.name, "kind": "signs", "panels": [panel], "split": "train"}
    path.write_text(json.dumps(row))
    options = {
        "layouts": ["signs"],
        "renderers": ["rust"],
        "captures": ["clean", "camera"],
        "detail": "character",
        "backdrops": read_scenes(path),
    }
    for (im, a), (repeat, b) in zip(
        variants(records, 19, 1, threads=1, **options), variants(records, 19, 1, threads=3, **options), strict=True
    ):
        check_geometry(a)
        check_text(a, "character")
        assert im.mode == "RGB"
        assert a == b
        assert im.tobytes() == repeat.tobytes()
        assert document(im, a).image.mode == "L"
        for line in a["lines"]:
            assert np.ptp(np.asarray(rectified_strip(im, line["quad"]))) > 40
    path.write_text(json.dumps(row) + "\n" + json.dumps({**row, "split": "held"}))
    with pytest.raises(ValueError, match="both splits"):
        read_scenes(path)
    path.write_text(json.dumps({**row, "panels": [panel[2:4] + panel[:2] + panel[6:] + panel[4:6]]}))
    with pytest.raises(ValueError, match="clockwise"):
        read_scenes(path)


@pytest.mark.parametrize("mode", ["camera", "thermal"])
def test_paper_curl_moves_ink_and_labels_together(mode):
    page = Image.new("L", (420, 620), 255)
    centers = [(72, 113), (180, 340), (339, 513)]
    for x, y in centers:
        ImageDraw.Draw(page).ellipse((x - 5, y - 5, x + 5, y + 5), fill=0)
    im, matrix, settings = capture(page.convert("RGB"), mode, 41, layout="receipt")
    gray = np.asarray(im.convert("L"))
    for x, y in project_capture(matrix, centers, settings["curl"], page.size):
        left, top = round(x) - 12, round(y) - 12
        j, i = np.nonzero(gray[top : top + 24, left : left + 24] < 100)
        np.testing.assert_allclose([i.mean() + left, j.mean() + top], [x, y], atol=1.5)


def test_fax_preserves_faded_register_ink():
    page = Image.new("L", (64, 32), 126)
    ImageDraw.Draw(page).rectangle((12, 8, 48, 23), fill=42)
    fax, _, _ = capture(page, "fax", 0, layout="register")
    assert fax.getextrema() == (0, 255)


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
    for layout in ("invoice", "signs", "receipt", "form", "register", *CAMERA_LAYOUTS):
        pair = ("scan", "photo") if layout == "invoice" else ("clean", "camera")
        (_, a), (_, b) = variants(
            records, 27, 1, layouts=[layout], renderers=["rust"], captures=pair, detail="character"
        )
        assert a["text"] == b["text"]
        assert a["lines"][0]["source_box"] == b["lines"][0]["source_box"]
        assert a["lines"][0]["quad"] != b["lines"][0]["quad"]
        if layout == "receipt":
            assert 4 * b["width"] == 3 * b["height"]
            assert b["height"] == round(a["height"] * b["acquisition"]["scale"])
        check_geometry(b)
        check_text(b, "character")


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
    tight, spaced = (native.strips(data, 19, 400, gap, texts) for gap in (-1, 1))
    assert tight[0][0][0] < strips[0][0][0] < spaced[0][0][0]
    # Letter spacing must not move the internal edge of a single fi ligature.
    plain, tracked = (native.strips(data, 40, 400, gap, ["fi"])[0] for gap in (0, 16))
    assert tracked[2][1] == plain[2][1] < tracked[0][0]
    with pytest.raises(ValueError, match="spacing"):
        native.strips(data, 19, 400, -2, texts)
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
