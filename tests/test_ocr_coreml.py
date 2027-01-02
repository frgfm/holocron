import json
import platform

import pytest
import torch

from holocron.models.recognition import ConvCTCRecognizer, PairwiseLayout
from references.recognition import train_router
from references.recognition.export_coreml import align_decoder, export, pack_reader
from references.recognition.ocr import ReceiptReader
from references.recognition.page_detection import CropDirection, MixedDetector, direction_classifier, line_detector
from references.recognition.runtime import PRINT_ROLES
from synthetic.documents.lines import ALPHABET


@pytest.mark.parametrize("version", [2, 3, 4])
@torch.inference_mode()
def test_aligned_decoder_preserves_detector_outputs(version):
    detector = (MixedDetector(codes=version == 4) if version >= 3 else line_detector()).eval()
    images = [torch.rand(1, 1, h, w) for h, w in [(8, 24), (432, 160), (480, 160)]]
    reference = [detector(image) for image in images]
    align_decoder(detector)
    for image, expected in zip(images, reference, strict=True):
        torch.testing.assert_close(detector(image), expected, rtol=0, atol=0)


@pytest.mark.parametrize("scenes", [False, True])
@torch.inference_mode()
def test_packed_reader_preserves_profiles(scenes):
    reader = ReceiptReader(ConvCTCRecognizer(len(ALPHABET)), scenes=scenes).eval()
    for update in reader.adjust:
        update.up.weight.uniform_(-0.02, 0.02)
        update.gain.uniform_(-0.05, 0.05)
        if scenes:
            update.plate.up.weight.uniform_(-0.02, 0.02)
            update.field.uniform_(-0.1, 0.1)
    packed = pack_reader(reader, 512)
    assert any(layer.down is None for layer in packed.adjust)
    assert all(layer.down is not None for layer in reader.adjust)
    x, lengths = torch.rand(3, 1, 32, 172), torch.tensor([43, 28, 12])
    for profile in [torch.zeros(3), *torch.eye(3), torch.tensor([0, 0, -0.62])] if scenes else (0.0, 1.0):
        torch.testing.assert_close(packed(x, lengths, profile), reader(x, lengths, profile))
        if scenes:
            torch.testing.assert_close(packed(x, lengths, tuple(profile.tolist())), reader(x, lengths, profile))


@pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64", reason="Apple Silicon runtime")
@pytest.mark.parametrize(("version", "fused"), [(2, False), (3, False), (4, False), (5, False), (6, False), (6, True)])
def test_coreml_document_export(tmp_path, version, fused):
    ct = pytest.importorskip("coremltools")
    checkpoint, bundle = tmp_path / "ocr.pth", tmp_path / "Models"
    models = {
        "detector": MixedDetector(codes=version >= 4, scenes=version == 6, signs=version == 6)
        if version >= 3
        else line_detector(),
        "reader": ConvCTCRecognizer(len(ALPHABET)),
        "layout": PairwiseLayout(len(PRINT_ROLES)),
    }
    if version >= 3:
        direction = direction_classifier(fused=fused)
        models["direction"] = CropDirection(direction) if version == 6 else direction
    if version >= 5:
        models["reader"] = ReceiptReader(models["reader"], scenes=version == 6)
    meta = {
        "format": version,
        "alphabet": ALPHABET,
        "roles": PRINT_ROLES,
        "parameters": {k: sum(p.numel() for p in v.parameters()) for k, v in models.items()},
    }
    if version >= 3:
        meta["scene_order"] = [0.0] * 16
    if version == 5:
        meta["register"] = {"steps": 1}
    if version == 6:
        models["direction"].fit.reset_parameters()
        meta.update(signs=True, rectify=True, keys=True, scored=True, glyph_scores=True, fine_print=True)
        meta["sign_votes"] = [0.09, 0.03, -0.44] + ([0.0] * 81 if fused else [])
    state = {**meta, **{k: v.state_dict() for k, v in models.items()}}
    if version == 6:
        models["router"] = train_router.ReceiptRouter()
        train_router._attach(state, models["router"])
    torch.save(state, checkpoint)
    fast = version == 6 and int(platform.mac_ver()[0].split(".")[0]) >= 15
    export(checkpoint, bundle, ios18=fast)
    assert not (bundle / "street.words").exists()
    assert {p.stem for p in bundle.glob("*.mlpackage")} == set(models) | ({"camera", "paper"} if fast else set())
    for name in models.keys() - {"layout"}:
        spec = ct.utils.load_spec(str(bundle / f"{name}.mlpackage"))
        assert set(spec.mlProgram.functions) == ({"main", "short"} if fast and name == "reader" else {"main"})
        if name == "detector":
            assert [v.name for v in spec.description.output] == ["regions", "oriented", "codes"][: version - 1]
        for block in spec.mlProgram.functions["main"].block_specializations.values():
            ops = {op.type for op in block.operations}
            assert "batch_norm" not in ops
            if name == "detector":
                assert ("cond" in ops) == (version == 6)
                if version < 6:
                    assert "slice_by_index" not in ops
    metadata = json.loads((bundle / "ocr.json").read_text())
    assert metadata["alphabet"] == ALPHABET
    assert metadata.get("accelerated", False) == fast
    assert metadata.get("paper", False) == fast
    assert metadata.get("scene_order") == meta.get("scene_order")
    assert metadata.get("sign_votes") == meta.get("sign_votes")
    for flag in ("rectify", "keys", "scored", "router", "glyph_scores", "fine_print"):
        assert metadata.get(flag, False) == (version == 6)
    assert metadata.get("register", False) == (version == 5)
    with pytest.raises(FileExistsError):
        export(checkpoint, bundle)
