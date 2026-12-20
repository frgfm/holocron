# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Read page images with the synthetic document checkpoint."""

import torch

from holocron.models.recognition import ConvCTCRecognizer, PairwiseLayout
from holocron.trainer import resolve_device
from references.recognition.page_detection import MixedDetector, direction_classifier, line_detector
from references.recognition.runtime import PRINT_ROLES, ROLES, CompactOCR, main


class DocumentOCR(CompactOCR):
    """Load one inference checkpoint and infer structure from page pixels."""

    def __init__(self, path, device="cpu", *, scan=False):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("format") not in {2, 3, 4} or tuple(checkpoint["roles"]) not in {ROLES, PRINT_ROLES}:
            raise ValueError("expected a compact document checkpoint")
        self.device = resolve_device(device)
        self.threads = torch.get_num_threads()
        self.scan = scan
        self.multiple = 4 if self.device.type == "cpu" else 128
        mixed = checkpoint["format"] >= 3
        self.detector = MixedDetector(codes=checkpoint["format"] == 4) if mixed else line_detector()
        if mixed:
            self.direction = direction_classifier()
            self.direction.load_state_dict(checkpoint.pop("direction"))
            self.direction.eval().to(self.device)
        self.reader = ConvCTCRecognizer(len(checkpoint["alphabet"]))
        self.layout = PairwiseLayout(len(checkpoint["roles"]))
        for name, model in (("detector", self.detector), ("reader", self.reader), ("layout", self.layout)):
            model.load_state_dict(checkpoint.pop(name))
            model.eval()
        self.detector.to(self.device)
        self.reader.to(self.device)
        if self.device.type == "cpu":
            self.detector.to(memory_format=torch.channels_last)
        self.metadata = checkpoint

    @torch.inference_mode()
    def _run(self, name, **inputs):
        tensors = [
            torch.from_numpy(a).to(self.device if name != "layout" and k != "lengths" else "cpu")
            for k, a in inputs.items()
        ]
        output = getattr(self, name)(*tensors)
        return tuple(v.cpu().numpy() for v in (output if isinstance(output, tuple) else (output,)))


if __name__ == "__main__":
    main()
