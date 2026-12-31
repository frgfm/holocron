import json
import random
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from references.recognition import runtime as ocr
from references.recognition.data import collate_lines, required_frames
from references.recognition.documents import Document, Line, OrientedLine
from references.recognition.evaluate_document import external_pages, measure, quad_iou, summary
from references.recognition.orientation import rectified_strip, select
from references.recognition.page_detection import detector_sample, patch
from references.recognition.runtime import CompactOCR, decode_boxes, deskew, merge_fragments, original_box
from references.recognition.synth_ocr import source_group, training_records
from references.recognition.train_mixed import crop_targets, oriented_targets


def test_oversized_scan_coordinates():
    reader = object.__new__(CompactOCR)
    reader.metadata = {}
    reader._read_page = lambda im: ([Line("A", (0, 0, *im.size), "title")], [{"quad": [[0, 0], list(im.size)]}])
    image = Image.new("L", (65537, 32))
    lines, codes = reader.read_with_codes(image)
    assert lines[0].box == codes[0]["box"] == (0, 0, *image.size)


@pytest.mark.parametrize(("ink", "paper"), [("#add8e6", "white"), ("white", "black"), ("#ff0000", "#008200")])
def test_faint_or_reversed_print(ink, paper):
    image = Image.new("RGB", (96, 96), paper)
    ImageDraw.Draw(image).text((24, 40), "Ticket 123", fill=ink)
    plane = np.asarray(ocr._contrast(image))
    assert plane[0, 0] > 220
    assert plane.min() < 32


def test_paper_on_a_dark_table():
    slip = Image.open("apps/shared/Receipt.png").convert("L")
    frame = Image.new("L", (900, 1200))
    frame.paste(slip, (258, 299))
    np.testing.assert_array_equal(ocr._contrast(frame), frame)
    transparent = Image.new("RGBA", slip.size)
    transparent.putalpha(Image.fromarray(255 - np.asarray(slip)))
    np.testing.assert_array_equal(ocr._contrast(transparent), ocr._contrast(slip))


def test_repeated_characters_and_batch_padding():
    image = torch.ones(1, 32, 8)
    wide, _ = ocr.fit(np.ones((32, 8), np.uint8), minimum=4 * required_frames("AAA"), margin=0)
    wide = torch.tensor(wide).unsqueeze(0)
    assert wide.shape == (1, 32, 20)
    images, lengths, _ = collate_lines([(image, "AB"), (wide, "AAA")], multiple=128)
    assert images.shape == (2, 1, 32, 128)
    assert lengths.tolist() == [2, 5]
    with pytest.raises(ValueError, match="multiple"):
        collate_lines([(image, "AB")], multiple=3)


def test_detection_targets_round_trip_without_merging_columns():
    boxes = [(10, 12, 120, 32), (143, 12, 280, 32), (9, 45, 300, 65)]
    quads = [[[x, y], [r, y], [r, b], [x, b]] for x, y, r, b in boxes]
    page = Document(Image.new("L", (320, 160), 255), [], "en", "columns", quads)
    target = patch(detector_sample(page, 320), random.Random(12))  # noqa: S311
    logits = target[1] * 6 - 3
    offsets = np.log(np.expm1(target[2:]).clip(min=1e-6))
    np.testing.assert_allclose(decode_boxes(logits, offsets, page.image.size), boxes, atol=1)
    assert decode_boxes(logits.clip(max=1), offsets, page.image.size) == []
    assert decode_boxes(np.full_like(logits, -3), offsets, page.image.size) == []


def test_sign_contrast():
    ramp = np.arange(120, dtype=np.uint8).reshape(10, 12)
    ramp[:2] = ramp[-2:] = 0
    for field in (False, True):
        hi = np.percentile(ramp, 98 if field else 93)
        expected = np.minimum(ramp * (255 / hi), 255).astype(np.uint8)
        for pixels in ramp, 255 - ramp:
            np.testing.assert_array_equal(ocr.sign_ink(pixels, field), expected)
            assert ocr.sign_ink(pixels, field, minimum=100) is None


def test_sign_offsets():
    # One reversed word and one unrelated proposal.
    quad = [[(31, 18), (71, 18), (69, 10), (29, 10)]]
    x = np.array([[40, 0], [40, 0]])
    offsets, keep = crop_targets(np.array([[48, 14], [108, 14]]), x, x[:, ::-1] / 4, quad)
    assert keep.tolist() == [True, False]
    np.testing.assert_allclose(offsets[0], [0.2, 0.2, 0, 0, np.log(0.8), 0.25], atol=1e-6)
    box = np.array([[(28, 9), (68, 9), (68, 19), (28, 19)]])
    pred = np.pad(offsets[:1] * [3, 3, 7, 7, 3, 3], ((0, 0), (5, 0)))
    (q,) = ocr.adjust(np.zeros((32, 96), np.uint8), box, lambda _: pred)
    np.testing.assert_allclose(q[[0, 2]], [[27.905, 8.58], [71.095, 19.42]])


def test_narrow_detector_crop_keeps_padding_empty():
    pixels = np.zeros((80, 120), np.uint8)
    target = patch((pixels, np.array([[0, 0, 120, 80]])), random.Random(12))  # noqa: S311
    assert target.shape == (4, 160, 320)
    assert target[1, 40, 60]
    assert not target[:, 80:].any()
    assert not target[:, :, 120:].any()


def test_short_screen_columns():
    gray = np.full((96, 330), 24, np.uint8)
    for x in (10, 180):
        gray[20:32, x : x + 120 : 3] = 192
        gray[54:66, x : x + 99 : 3] = 192
    expected = [(8, 18, 130, 34), (8, 52, 109, 68), (178, 18, 300, 34), (178, 52, 279, 68)]
    assert ocr._panel(gray, 24, 42) == expected
    gray[:, 155] = 192
    assert ocr._panel(gray, 24, 42) == expected
    gray[:, 156:170:2] = 192
    assert not ocr._panel(gray, 24, 42)


def test_split_columns_below_heading():
    body = [(x, y, x + 92, y + 12) for x in (10, 110, 210) for y in range(40, 340, 15)]
    header = (10, 4, 300, 28)
    boxes = [header, *body]
    boxes[5] = (10, 100, 202, 112)
    del boxes[25]
    assert ocr._columns(boxes[::-1], 380) == [header, *body]
    assert ocr._columns([*boxes, (10, 130, 300, 155)], 380) is None


def test_automatic_receipt_restores_coordinates_and_resets():
    class Reader(CompactOCR):
        def __init__(self):
            self.receipt = self.field = False
            self.metadata = {"router": True}

        def _run(self, name, **inputs):
            assert self.metadata[name]
            return [[0.5 - inputs["images"].min()]]

        def _read_page(self, image):
            slip = (47, 72) if self._thermal else (100, 170)
            assert image.size == (slip if self.receipt else (128, 128))
            return [Line(str(self.receipt), (3, 3, 9, 9), "body")], [{"quad": [[3, 3], [9, 3], [9, 9], [3, 9]]}]

    reader = Reader()
    image = Image.new("L", (128, 128), 255)
    ImageDraw.Draw(image).rectangle((40, 30, 80, 95), outline=0)
    (line,), (code,) = reader.read_with_codes(image)
    assert line.text == "True"
    assert line.box == code["box"] == (40, 30, 46, 36)
    reader._run = lambda *_a, **_kw: [[-2]]
    assert reader(Image.new("L", (100, 170), 200))[0].text == "True"
    assert reader(Image.new("L", image.size, 255))[0].text == "False"
    reader.field = True
    assert reader(image)[0].text == "False"


def test_inverted_receipt_keeps_original_coordinates():
    reader = CompactOCR.__new__(CompactOCR)
    reader.metadata = {"format": 6}
    reader.receipt, reader.field, reader.scan = True, False, False
    boxes = [(10, 10, 90, 20), (10, 60, 90, 70)]
    reader._detect = lambda *_a, **_kw: (boxes, (), [], None)
    reader._run = lambda *_a, **_kw: (np.float32([[0, 0, 0, 10, 0]] * 2),)
    reader._recognize = lambda _gray, regions: [(str(y), 1) for _, y, _, _ in regions]
    top, bottom = reader(Image.new("L", (100, 100), 255))
    assert (top.text, top.box, bottom.box) == ("30", boxes[1], boxes[0])
    assert top.quad[0][0] > top.quad[1][0]


def test_faint_receipt_fields():
    logits = np.full((16, 16), -4, np.float32)
    logits[6:9, 6:8] = 2
    offsets = np.full((2, 16, 16), -0.15, np.float32)
    assert not decode_boxes(logits, offsets, (16, 16))
    assert len(decode_boxes(logits, offsets, logits.shape, receipt=True)) == 1
    a = np.full((128, 128), 170, np.uint8)
    a[:, 16::12] = 125
    assert np.ptp(ocr._local_paper(Image.fromarray(a))) > 100
    a[:, 17:52] = 170
    assert list(ocr._fields(a, (0, 0, 76, 20))) == [(0, 0, 18, 20), (51, 0, 76, 20)]


def test_code_areas_survive_rotation_and_inverse_projection():
    maps = np.full((2, 48, 48), -8, np.float32)
    maps[0, 5:25, 4:12] = 16
    y, x = np.indices(maps.shape[1:])
    maps[1, abs(x - 31) + abs(y - 10) <= 8] = 16
    maps[1, 29:41, 28:40] = 16
    # A single confident cell among weak neighbors should not hide a short word.
    maps[1, 21:26, 26:31] = 3
    maps[1, 23, 28] = 8
    inverse = np.float32([[1, 0, 3], [0, 1, 8]])
    y, x = np.indices((384, 384))
    gray = np.uint8(((y // 6) ^ ((x // 6) * (x >= 128))) % 2 * 255)
    codes = ocr.locate_codes(maps, gray, (384, 384), inverse)
    assert [c["kind"] for c in codes] == ["qr", "barcode", "qr"]
    assert all(set(c) == {"kind", "quad", "box"} for c in codes)
    np.testing.assert_allclose(np.mean(codes[0]["quad"], 0), [255, 92])
    assert np.abs(np.diff(codes[0]["quad"], axis=0)).min() > 60
    assert ocr.locate_codes(maps.clip(max=1), gray, (384, 384)) == []
    assert ocr.locate_codes(maps[::-1], gray, (384, 384)) == []
    scenes = np.tile(maps, (2, 1, 1))
    assert ocr.locate_codes(scenes, gray, (384, 384), inverse) == codes
    assert not ocr.locate_codes(scenes, np.uint8(x // 6 % 2 * 255), (384, 384))
    caption = Line("123", (18, 60, 38, 84), "")
    bars = [Line("-", caption.box, ""), Line("III", (44, 60, 56, 84), "")]
    assert ocr._outside_codes([*bars, caption], codes, inverse) == [caption]


def test_field_masks_preserve_words_and_ignore_weak_chart_text():
    gray = np.full((32, 160), 255, np.uint8)
    gray[10:22, 16:144:3] = 0
    art = np.full((2, 4, 20), 8, np.float32)
    engine = CompactOCR.__new__(CompactOCR)
    engine.field = True
    engine.metadata = {"signs": True}
    engine._read = lambda crops, _, plate=False, **_kw: [("AB123CD" if plate else "12 € HT", 0.96)] * len(crops)
    lines = [Line("ABC", (0, 0, 32, 16), ""), Line("DEF", (96, 0, 144, 16), "")]
    scores = {(line.text, line.box): 0.75 for line in lines}
    (plate,) = CompactOCR._scene(engine, lines, gray, art, 8, scores)
    assert (plate.role, plate.text) == ("plate", "AB123CD")
    art[0] = -8
    assert CompactOCR._single(engine, gray, art)[0] == "12 € HT"
    button = Line("Open", lines[0].box, "")
    assert CompactOCR._scene(engine, [button], gray, art, 8, {("Open", button.box): 1}) == [button]
    # Weak duplicates must not outvote the tight, reversed crop.
    engine._read = lambda crops, _, **_kw: [("STOP", 0.61)] * (len(crops) - 1) + [("EXIT", 0.62)]
    (sign,) = engine._signs(gray.T, None)
    assert (sign.text, sign.box) == ("EXIT", (5, 5, 27, 155))
    assert sign.quad[0][1] > sign.quad[1][1]


def test_thumbnail_recovers_codes_without_replacing_text_maps():
    calls = []

    def maps(gray, edge, skip_upright=False):
        calls.append(edge)
        regions = np.full((1, 3, 64, 128), -8, np.float32)
        oriented = np.full((1, 4, 32, 64), edge, np.float32)
        codes = np.full((1, 2, 8, 16), -8, np.float32)
        codes[0, 0, 1:7, 2:14] = 12 if edge == 320 else -8
        return gray[:64, :128], (None if skip_upright else regions, oriented, codes)

    engine = SimpleNamespace(_maps=maps, receipt=False, field=False, metadata={})
    image = np.tile(np.uint8(np.arange(1024) // 4 % 2 * 255), (256, 1))
    _, (text, _), found, _ = CompactOCR._detect(engine, image[:, :512], None)
    assert np.all(text == 1536)
    assert [c["kind"] for c in found] == ["barcode"]
    assert found[0]["box"] == (64, 32, 448, 224)
    assert not CompactOCR._detect(engine, image, None)[2]
    assert calls == [1536, 320, 1536]


def _upright(images):
    return np.tile(np.float32([10, 0, 0, 0, -10]), (len(images), 1))


def test_crossing_lines_require_polygon_overlap():
    q = np.array([[8, 0], [100, 92], [92, 100], [0, 8]])
    assert rectified_strip(Image.new("L", (128, 128), 255), q - 8).getextrema() == (255, 255)
    assert quad_iou(q, q[::-1]) == pytest.approx(1)
    assert quad_iou(q, q * [-1, 1] + [100, 0]) < 0.1
    labels = np.array([[[22, 10], [22, 104], [10, 104], [10, 10]], [[37, 12], [113, 12], [113, 30], [37, 30]]])
    out = oriented_targets(labels, 64)
    out[0] = 8 * out[0] - 4
    image = Image.new("L", (128, 128), 255)
    for q in labels:
        ImageDraw.Draw(image).polygon(q.ravel().tolist(), fill=0)

    original = [(37, 12, 113, 30), (40, 62, 114, 84)]
    boxes, lines, scene = select(
        image, original, out, 1, _upright, lambda strips: [("ABC", 1)] * len(strips), with_scores=True
    )
    assert boxes == original[1:]
    assert scene
    assert [reading for reading, _ in lines] == [("ABC", 1)] * 2
    assert all(max(quad_iou(q, ref) for _, q in lines) > 0.5 for ref in labels)
    # A number on its own can read equally well after a half turn.
    assert select(image, original, out, 1, _upright, lambda strips: [("89", 1)] * len(strips)) == (original, [], False)
    out[0, :, :15] = -4
    assert select(image, original, out, 1, _upright, None) == (original, [], False)


def test_rotated_ticks_do_not_replace_the_page_body():
    image = Image.new("L", (256, 256), 255)
    labels = np.array([[[x, 12], [x, 92], [x - 14, 92], [x - 14, 12]] for x in (26, 86, 146)])
    for q in labels:
        ImageDraw.Draw(image).polygon(q.ravel().tolist(), fill=0)
    out = oriented_targets(labels, 128)
    out[0] = 8 * out[0] - 4
    body = [(16, y, 230, y + 8) for y in range(110, 250, 12)]

    boxes, ticks, scene = select(image, body, out, 1, _upright, lambda strips: [("Monday", 1)] * len(strips))
    assert not scene
    assert boxes == body
    assert [text for text, _ in ticks] == ["Monday"] * 3
    assert select(image, body, out, 1, _upright, lambda strips: [("123.45", 1)] * len(strips), receipt=True) == (
        body,
        [],
        False,
    )
    assert select(image, body, out, 1, _upright, lambda strips: [("3 2 1 4 5", 1)] * len(strips)) == (body, [], False)


def test_reflection_and_spurious_text_are_scored_independently():
    q = ((10, 80), (10, 10), (0, 10), (0, 80))
    line = OrientedLine("Quai", (0, 10, 10, 80), "body", quad=q)
    assert line.mirrored
    assert line.angle == 90
    symbol = {"quad": [[20, 0], [60, 0], [60, 40], [20, 40]], "kind": "qr"}
    page = Document(Image.new("L", (80, 80)), [line], "fr", "labels", [q], kinds=["label"], regions=[symbol])
    groups = defaultdict(Counter)
    bad = OrientedLine(line.text, line.box, "body", quad=q[::-1])
    codes = [symbol, symbol, dict(symbol, kind="barcode")]
    measure(page, [bad, Line("I", (22, 10, 26, 19), "body")], [line.text], groups, codes)
    assert summary(groups["code/qr"])["recall"] == 1
    assert summary(groups["code/qr"])["precision"] == 0.5
    assert summary(groups["code/barcode"])["precision"] == 0
    direction = summary(groups["direction/mirror-90"])
    assert direction["exact_line_recall"] == 1
    assert direction["direction_accuracy"] == 0
    assert summary(groups["region/qr"])["exact_region_rate"] == 0
    blank = Document(page.image, [], "fr", "graphics", [], kinds=[], regions=[symbol])
    measure(blank, [], [], groups)
    assert summary(groups["region/qr"])["exact_region_rate"] == 0.5


def test_rejoin_a_split_dash_but_preserve_a_column_gap():
    boxes = [(90, 0, 158, 31), (0, 0, 64, 31)]
    page = np.full((31, 158), 255, np.uint8)
    page[4:27, 60:64] = page[4:27, 90:94] = 0
    assert merge_fragments(page, boxes) == boxes
    page[14:17, 77:89] = 0
    assert merge_fragments(page, boxes) == [(0, 0, 158, 31)]
    # Overlapping boxes on different baselines must merge independently.
    shifted = [(x, y + 6, r, b + 6) for x, y, r, b in boxes]
    assert merge_fragments(np.pad(page, ((0, 6), (0, 0)), constant_values=255), boxes + shifted) == [
        (0, 0, 158, 31),
        (0, 6, 158, 37),
    ]


def test_table_cells_and_reading_order():
    cells = [
        Line("8", (120, 45, 135, 60), "cell"),
        Line("Code", (0, 20, 45, 36), "cell"),
        Line("Count", (120, 20, 165, 36), "cell"),
        Line("A|B", (1, 45, 48, 60), "cell"),
    ]
    title = Line("Invoice", (0, 0, 110, 16), "title")
    receipt = CompactOCR._order(SimpleNamespace(receipt=True), [*cells, title], [], (180, 90))
    ordered = ocr.order_lines([*cells, title], np.float32([[0, 0, 0, 0, -1]] * 4 + [[1, 1, 1, 1, 0]]))
    assert [line.text for line in ordered] == ["Invoice", "Code", "Count", "A|B", "8"]
    assert ocr.markdown(receipt) == ocr.markdown(ordered).removeprefix("# ")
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


def test_scan_alignment_and_original_image_coordinates():
    page = Image.new("L", (800, 1024), 235)
    draw = ImageDraw.Draw(page)
    for y in range(60, 960, 40):
        draw.rectangle((80, y, 720, y + 8), fill=10)
    assert deskew(page)[1] is None
    scan = page.rotate(-2, resample=Image.Resampling.BILINEAR, fillcolor=235)
    upright, inverse = deskew(scan)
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
    upright, inverse = deskew(page)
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
    assert not list(training_records(manifest, [], ["Sample"]))
    assert next(training_records(manifest, [], []))[2] == labels
    reserved = tmp_path / "reserved.jsonl"
    reserved.write_text(json.dumps({"page_id": "source_p02__d19"}))
    assert not list(training_records(manifest, [reserved], []))
    with pytest.raises(ValueError, match="source group"):
        next(external_pages(manifest, ["source"]))
