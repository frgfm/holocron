import json
import platform

import pytest
import torch

from holocron.models.recognition import ConvCTCRecognizer, PairwiseLayout
from references.recognition.export_coreml import align_decoder, export
from references.recognition.page_detection import line_detector
from references.recognition.runtime import PRINT_ROLES
from references.recognition.synthetic.lines import ALPHABET


@torch.inference_mode()
def test_aligned_decoder_preserves_detector_outputs():
    detector = line_detector(compact=True).eval()
    images = [torch.rand(1, 1, h, w) for h, w in [(8, 24), (432, 160), (480, 160)]]
    reference = [detector(image) for image in images]
    align_decoder(detector)
    for image, expected in zip(images, reference, strict=True):
        torch.testing.assert_close(detector(image), expected, rtol=0, atol=0)


@pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64", reason="Apple Silicon runtime")
def test_coreml_document_export(tmp_path):
    ct = pytest.importorskip("coremltools")
    checkpoint, bundle = tmp_path / "ocr.pth", tmp_path / "Models"
    models = {
        "detector": line_detector(compact=True),
        "reader": ConvCTCRecognizer(len(ALPHABET), compact=True),
        "layout": PairwiseLayout(len(PRINT_ROLES)),
    }
    meta = {
        "format": 2,
        "alphabet": ALPHABET,
        "roles": PRINT_ROLES,
        "parameters": {k: sum(p.numel() for p in v.parameters()) for k, v in models.items()},
    }
    torch.save({**meta, **{k: v.state_dict() for k, v in models.items()}}, checkpoint)
    export(checkpoint, bundle)  # Runs the saved programs on multiple tensor shapes.
    assert {p.stem for p in bundle.glob("*.mlpackage")} == set(models)
    for name in ("detector", "reader"):
        spec = ct.utils.load_spec(str(bundle / f"{name}.mlpackage"))
        for block in spec.mlProgram.functions["main"].block_specializations.values():
            ops = {op.type for op in block.operations}
            assert "batch_norm" not in ops
            if name == "detector":
                assert "slice_by_index" not in ops
    assert json.loads((bundle / "ocr.json").read_text())["alphabet"] == ALPHABET
    with pytest.raises(FileExistsError):
        export(checkpoint, bundle)
