# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Read page images with the synthetic document checkpoint."""

from dataclasses import replace

import torch

from holocron.models.recognition import ConvCTCRecognizer, LineLayout, PairwiseLayout
from holocron.trainer import resolve_device
from holocron.utils import CTCCodec
from references.recognition.data import collate_lines, image_tensor
from references.recognition.documents import ROLES, Line, crop_line
from references.recognition.evaluate import predict_lines
from references.recognition.page_detection import align_scan, detect_page, line_detector, original_box, relative_boxes
from references.recognition.runtime import (
    PRINT_ROLES,
    CompactOCR,
    main,
    markdown,  # noqa: F401
    order_lines,
    rectified_strip,
    table_cells,  # noqa: F401
)


class DocumentOCR(CompactOCR):
    """Load one inference checkpoint and infer structure from page pixels."""

    def __init__(self, path, device="cpu", *, scan=False):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        expected = (ROLES, PRINT_ROLES) if checkpoint.get("format") == 2 else (ROLES,)
        if checkpoint.get("format") not in {1, 2} or tuple(checkpoint["roles"]) not in expected:
            raise ValueError("expected a document OCR checkpoint")
        self.device = resolve_device(device)
        self.threads = torch.get_num_threads()
        self.scan = scan
        self.codec = CTCCodec(checkpoint["alphabet"])
        self.compact = checkpoint["format"] == 2
        self.multiple = 4 if self.device.type == "cpu" else 128
        self.detector = line_detector(compact=self.compact)
        self.reader = ConvCTCRecognizer(len(self.codec.alphabet), compact=self.compact)
        self.layout = (PairwiseLayout if self.compact else LineLayout)(len(checkpoint["roles"]))
        for name, model in (("detector", self.detector), ("reader", self.reader), ("layout", self.layout)):
            model.load_state_dict(checkpoint.pop(name))
            model.eval()
        self.detector.to(self.device)
        self.reader.to(self.device)
        if self.compact and self.device.type == "cpu":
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

    def recognize(self, image, boxes, batch_size=16, *, quads=None, min_confidence=0):
        if self.compact:
            return super().recognize(image, boxes, batch_size, quads=quads, min_confidence=min_confidence)
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        order = sorted(range(len(boxes)), key=lambda i: (boxes[i][2] - boxes[i][0]) / (boxes[i][3] - boxes[i][1]))
        texts = [""] * len(boxes)
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            crops = [
                (image_tensor(crop_line(image, boxes[i]) if quads is None else rectified_strip(image, quads[i])), "")
                for i in indices
            ]
            images, lengths, _ = collate_lines(crops, multiple=128)
            for i, text in zip(
                indices, predict_lines(self.reader, self.codec, images, lengths, self.device), strict=True
            ):
                texts[i] = text
        return texts

    @torch.inference_mode()
    def __call__(self, image):
        if self.compact:
            return super().__call__(image)
        image, inverse = align_scan(image) if self.scan else (image, None)
        boxes = detect_page(self.detector, image, self.device)
        if not boxes:
            return []
        roles, order = self.layout(relative_boxes(boxes, image.size))
        texts = self.recognize(image, boxes)
        lines = [
            Line(text, box, ROLES[role]) for text, box, role in zip(texts, boxes, roles.argmax(1).tolist(), strict=True)
        ]
        ordered = order_lines(lines, order)
        if inverse is not None:
            ordered = [replace(line, box=original_box(line.box, inverse, image.size)) for line in ordered]
        return ordered


if __name__ == "__main__":
    main()
