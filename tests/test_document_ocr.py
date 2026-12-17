import json
import random
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from references.recognition import ocr, train, train_document
from references.recognition.data import collate_lines, ensure_alignment, inspect_fonts
from references.recognition.documents import DOCUMENT_ALPHABET, LAYOUTS, Document, Line, crop_line, render_document
from references.recognition.evaluate import load_checkpoint
from references.recognition.evaluate_document import external_pages, measure, summary, synthetic_pages
from references.recognition.page_detection import UNIT, align_scan, decode_boxes, detector_sample, original_box, patch
from references.recognition.runtime import CompactOCR, merge_fragments
from references.recognition.synth_ocr import source_group, training_pages


@pytest.fixture(scope="module")
def records():
    sans = Path(mpl.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    return inspect_fonts([sans, sans.with_name("DejaVuSerif.ttf")], DOCUMENT_ALPHABET)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("language", ["en", "fr"])
def test_synthetic_page_annotations(records, layout, language):
    clean = render_document(records, 97, layout=layout, language=language, degrade=False)
    scan = render_document(records, 97, layout=layout, language=language)
    assert clean.lines == scan.lines
    assert clean.image.tobytes() != scan.image.tobytes()
    assert clean.lines[0].role == "title"
    assert clean.lines[-1].role == "footer"
    assert any(line.role == "cell" for line in clean.lines) == (layout in {"invoice", "journal"})
    for line in clean.lines:
        left, top, right, bottom = line.box
        assert 0 <= left < right <= clean.image.width
        assert 0 <= top < bottom <= clean.image.height
        assert set(line.text) <= set(DOCUMENT_ALPHABET)
        assert np.min(np.asarray(clean.image.crop(line.box))) < 80
    assert len({line.box for line in clean.lines}) == len(clean.lines)


def test_alignment_resamples_only_when_needed_and_padding_is_ignored():
    image = torch.ones(1, 32, 8)
    assert ensure_alignment(image, "AB") is image
    wide = ensure_alignment(image, "AAA")
    assert wide.shape == (1, 32, 20)
    images, lengths, _ = collate_lines([(image, "AB"), (wide, "AAA")], multiple=128)
    assert images.shape == (2, 1, 32, 128)
    assert lengths.tolist() == [2, 5]
    with pytest.raises(ValueError, match="multiple"):
        collate_lines([(image, "AB")], multiple=3)


def test_detection_targets_round_trip_without_merging_columns():
    boxes = [(10, 12, 120, 32), (143, 12, 280, 32), (9, 45, 300, 65)]
    page = Document(Image.new("L", (320, 160), 255), [Line("A", b, "body") for b in boxes], "en", "columns")
    target = patch(detector_sample(page, 320), random.Random(12))  # noqa: S311
    decoded = decode_boxes(target[1], target[2:] * UNIT, page.image.size)
    np.testing.assert_allclose(decoded, boxes, atol=1)
    assert decode_boxes(np.zeros_like(target[1]), target[2:], page.image.size) == []
    assert crop_line(page.image, (0, 0, 320, 160)).size == page.image.size


def test_rejoin_a_split_dash_but_preserve_a_column_gap():
    boxes = [(90, 0, 158, 31), (0, 0, 64, 31)]
    page = np.full((31, 158), 255, np.uint8)
    page[4:27, 60:64] = page[4:27, 90:94] = 0
    assert merge_fragments(page, boxes) == boxes
    page[14:17, 77:89] = 0
    assert merge_fragments(page, boxes) == [(0, 0, 158, 31)]


def test_table_cells_and_reading_order():
    cells = [
        Line("8", (120, 45, 135, 60), "cell"),
        Line("Code", (0, 20, 45, 36), "cell"),
        Line("Count", (120, 20, 165, 36), "cell"),
        Line("A|B", (1, 45, 48, 60), "cell"),
    ]
    title = Line("Invoice", (0, 0, 110, 16), "title")
    ordered = ocr.order_lines([*cells, title], torch.tensor([[0, 0, 0, 0, -1]] * 4 + [[1, 1, 1, 1, 0]]))
    assert [line.text for line in ordered] == ["Invoice", "Code", "Count", "A|B", "8"]
    assert [(cell.row, cell.column) for cell in ordered[1:]] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert ocr.markdown(ordered) == "# Invoice\n\n| Code | Count |\n| --- | --- |\n| A\\|B | 8 |"
    page = [Line("Part II", title.box, "header"), title, Line("23", title.box, "footer")]
    assert ocr.markdown(page, body_only=True) == "# Invoice"
    assert ocr.markdown(page) == "Part II\n\n# Invoice\n\n23"
    assert ocr.table_cells(cells[:3])[-1].column == 1
    amounts = [Line("1,289", (85, 70, 165, 86), "cell"), Line("7", (157, 90, 165, 106), "cell")]
    assert [c.column for c in ocr.table_cells(cells + amounts)] == [0, 1, 0, 1, 1, 1]


def test_dense_page_compares_all_lines_with_bounded_batches():
    def compare(name, *, lines):
        assert name == "layout"
        assert len(lines) <= 512
        return lines[:, :4], lines[:, :1] - lines[:, 0]

    x = np.arange(9470, dtype=np.float32).reshape(-1, 10)
    roles, scores = CompactOCR._layout(SimpleNamespace(_run=compare, metadata={"roles": ocr.ROLES}), x)
    np.testing.assert_array_equal(roles, x[:, :4])
    np.testing.assert_array_equal(scores, x[:, :1] - x[:, 0])


def test_metrics_count_extra_boxes_missed_text_and_order():
    a, b = Line("A", (1, 1, 9, 10), "body"), Line("B", (1, 11, 9, 20), "body")
    page = Document(Image.new("L", (10, 20), 255), [a, b], "en", "report")
    good = summary(measure(page, [a, b], ["A", "B"]))
    assert good["page_cer"] == 0
    assert good["pair_order_accuracy"] == 1
    bad = summary(measure(page, [b, a, a], ["A", "B"]))
    assert bad["pair_order_accuracy"] == 0
    assert bad["precision"] == 2 / 3
    assert bad["page_cer"] > 0
    blank = summary(measure(page, [], ["A", "B"]))
    assert blank["page_cer"] == 1
    assert blank["oracle_cer"] == 0
    assert blank["recall"] == 0


def test_external_rows_retain_unseen_labels(tmp_path):
    Image.new("L", (100, 20), 255).save(tmp_path / "page.png")
    record = {
        "image": "page.png",
        "language": "fr",
        "document_type": "report",
        "lines": json.dumps([{"text": "Été ∑", "bbox": [1, 1, 80, 18]}]),
    }
    path = tmp_path / "pages.jsonl"
    path.write_text(json.dumps(record))
    _, page, _ = next(external_pages(path))
    assert page.lines[0].text == "Été ∑"
    path.write_text(json.dumps({**record, "sha256": "incorrect"}))
    with pytest.raises(ValueError, match="checksum"):
        next(external_pages(path))


def test_train_save_and_infer_document(records, tmp_path, monkeypatch):
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    for record in records:
        (fonts / record.path.name).write_bytes(record.path.read_bytes())
    common = ["--font-dir", str(fonts), "--held-out", records[1].family, "--threads", "1", "--device", "cpu"]
    args = train.get_parser().parse_args([
        *common,
        "--architecture",
        "conv",
        "--document-alphabet",
        "--epochs",
        "1",
        "--samples-per-epoch",
        "4",
        "--validation-samples",
        "4",
        "--batch-size",
        "4",
        "--workers",
        "0",
        "--output-dir",
        str(tmp_path / "pretrain"),
    ])
    train.main(args)
    reader = tmp_path / "pretrain" / "best.pth"
    assert load_checkpoint(reader, "cpu")[1].alphabet == DOCUMENT_ALPHABET
    settings = train_document.get_parser().parse_args([
        *common,
        "--reader",
        str(reader),
        "--detector-steps",
        "1",
        "--layout-steps",
        "1",
        "--reader-steps",
        "1",
        "--pages",
        "2",
        "--output-dir",
        str(tmp_path / "trained"),
    ])
    sample = render_document(records[:1], 12)
    sample.image.save(tmp_path / "train.png")
    annotations = []
    for line in sample.lines[:3]:
        x, y, right, bottom = line.box
        annotations.append({
            "text": line.text,
            "font": records[0].family,
            "role": "paragraph",
            "quad": [[x, y], [right, y], [right, bottom], [x, bottom]],
        })
    settings.synth_ocr = tmp_path / "train.jsonl"
    settings.synth_ocr.write_text(
        json.dumps({
            "page_id": "sample_p00__d1",
            "language": sample.language,
            "document_type": sample.layout,
            "image": "train.png",
            "lines": annotations,
        })
    )
    reserved = tmp_path / "held.jsonl"
    reserved.write_text(json.dumps({"page_id": "other_p00__d2"}))
    settings.reserve = [reserved]
    train_document.main(settings)
    model = ocr.DocumentOCR(tmp_path / "trained" / "ocr.pth")
    assert model.metadata["external_groups"] == ["sample"]
    assert model.metadata["configuration"]["reserve"] == [str(reserved)]
    evaluation = SimpleNamespace(font_dir=fonts, manifest=None, seen=False, seed=settings.seed, pages=1)
    with pytest.raises(ValueError, match="overlap"):
        next(synthetic_pages(evaluation, model))
    evaluation.seed = 700000
    _, held_page, _ = next(synthetic_pages(evaluation, model))
    assert held_page.language == "fr"
    assert sum(model.metadata["parameters"].values()) < 5_000_000
    page = render_document(records, 12)
    boxes = [line.box for line in page.lines[:4]]
    monkeypatch.setattr(ocr, "detect_page", lambda *_: boxes)
    assert sorted(line.box for line in model(page.image)) == sorted(boxes)
    monkeypatch.setattr(ocr, "detect_page", lambda *_: [])
    assert model(page.image) == []
    settings.held_out = [records[0].family]
    with pytest.raises(ValueError, match="outside the training"):
        train_document.main(settings)


@pytest.mark.parametrize("compact", [False, True])
def test_scan_alignment_and_original_image_coordinates(compact):
    page = Image.new("L", (800, 1024), 235)
    draw = ImageDraw.Draw(page)
    for y in range(60, 960, 40):
        draw.rectangle((80, y, 720, y + 8), fill=10)
    assert align_scan(page, compact=compact)[1] is None
    scan = page.rotate(-2, resample=Image.Resampling.BILINEAR, fillcolor=235)
    upright, inverse = align_scan(scan, compact=compact)
    assert upright.size == page.size
    assert inverse is not None
    left, top, right, bottom = original_box((80, 500, 720, 509), inverse, scan.size)
    assert abs(left - 80) < 2
    assert abs(right - 720) < 2
    assert top < 492
    assert bottom > 517
    assert (np.asarray(upright)[504] < 130).sum() > 600


def test_photographed_sheet_maps_back_to_all_four_corners():
    page = Image.new("L", (640, 800), 85)
    corners = [(50, 20), (612, 84), (582, 744), (20, 780)]
    ImageDraw.Draw(page).polygon(corners, fill=248)
    upright, inverse = align_scan(page, compact=True)
    assert inverse.shape == (3, 3)
    assert np.asarray(upright)[32:-32, 32:-32].min() > 230
    bounds = original_box((13, 16, 627, 784), inverse, page.size)
    np.testing.assert_allclose(bounds, [20, 20, 612, 780], atol=3)


def test_synthetic_source_and_font_exclusion(tmp_path):
    Image.new("L", (480, 640), 255).save(tmp_path / "page.png")
    labels = [
        {
            "role": "paragraph",
            "text": "Été",
            "font": "Sample",
            "bbox": [10, y, 40, y + 16],
            "quad": [[10, y], [40, y], [40, y + 16], [10, y + 16]],
        }
        for y in (20, 60)
    ]
    data = {
        "page_id": "source_p00__d34",
        "image": "page.png",
        "language": "fr",
        "document_type": "report",
        "lines": labels,
    }
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(json.dumps(data))
    assert source_group(data) == "source"
    assert not list(training_pages(manifest, [], ["Sample"]))
    group, page = next(training_pages(manifest, [], []))
    assert group == "source"
    assert len(page.lines) == 2
    reserved = tmp_path / "reserved.jsonl"
    reserved.write_text(json.dumps({"page_id": "source_p02__d19"}))
    assert not list(training_pages(manifest, [reserved], []))
    with pytest.raises(ValueError, match="source group"):
        next(external_pages(manifest, ["source"]))
