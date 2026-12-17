import json
import platform

import pytest
import torch

from holocron.models.recognition import ConvCTCRecognizer, PairwiseLayout
from references.recognition.export_coreml import export
from references.recognition.page_detection import line_detector
from references.recognition.runtime import PRINT_ROLES
from references.recognition.synthetic.lines import ALPHABET


@pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64", reason="Apple Silicon runtime")
def test_coreml_document_export(tmp_path):
    pytest.importorskip("coremltools")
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
    assert json.loads((bundle / "ocr.json").read_text())["alphabet"] == ALPHABET
    with pytest.raises(FileExistsError):
        export(checkpoint, bundle)
