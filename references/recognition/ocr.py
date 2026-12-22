# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Read page images with the synthetic document checkpoint."""

import torch

from holocron.models.recognition import ConvCTCRecognizer, PairwiseLayout
from holocron.trainer import resolve_device
from references.recognition.page_detection import MixedDetector, direction_classifier, line_detector
from references.recognition.runtime import PRINT_ROLES, ROLES, CompactOCR, main


class _Correction(torch.nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.down = torch.nn.Conv2d(layer.in_channels, rank, layer.kernel_size, layer.stride, layer.padding, bias=False)
        self.up = torch.nn.Conv2d(rank, layer.out_channels, 1)
        self.gain = torch.nn.Parameter(torch.zeros(1, layer.out_channels, 1, 1))
        torch.nn.init.zeros_(self.up.weight)
        torch.nn.init.zeros_(self.up.bias)

    def forward(self, x, y, profile):
        if self.down is None:
            y, low = y.split([self.up.out_channels, self.up.in_channels], 1)
        else:
            low = self.down(x)
        return y + profile * (self.up(low) + self.gain * y)


class ReceiptReader(torch.nn.Module):
    """Share the frozen CTC reader across normal print and thermal receipts."""

    def __init__(self, reader):
        super().__init__()
        self.base = reader.eval().requires_grad_(False)
        self.adjust = torch.nn.ModuleList(
            _Correction(m, 7 if m is reader.head else 2) for m in reader.modules() if isinstance(m, torch.nn.Conv2d)
        )

    def forward(self, images, lengths, profile=1.0, support=None):
        # Apply corrections after normalization so each frozen convolution
        # can still be fused with its batch norm for deployment.
        layers = iter(self.adjust)

        def conv(block, i, x):
            return next(layers)(x, block[i + 1](block[i](x)), profile)

        x = 1 - images
        for i in range(0, len(self.base.encoder), 3):
            x = conv(self.base.encoder, i, x).relu()
        valid = torch.arange(x.shape[-1], device=x.device)[None, :] < lengths.to(x.device)[:, None]
        for block in self.base.context:
            y = conv(block, 0, x * valid[:, None, None, :]).relu()
            # A blank frame can still have a nonzero projection. Simulate the
            # physical edge of a shorter batch before the seven-tap convolution.
            if support is not None:
                y = torch.mul(y, support[:, None, None, :])
            x = (x + conv(block, 3, y)).relu()
        logits = next(layers)(x, self.base.head(x), profile)
        return logits.squeeze(2).permute(2, 0, 1).log_softmax(-1)


class DocumentOCR(CompactOCR):
    """Load one inference checkpoint and infer structure from page pixels."""

    def __init__(self, path, device="cpu", *, scan=False, receipt=False):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("format") not in {2, 3, 4, 5} or tuple(checkpoint["roles"]) not in {ROLES, PRINT_ROLES}:
            raise ValueError("expected a compact document checkpoint")
        self.device = resolve_device(device)
        self.threads = torch.get_num_threads()
        self.scan = scan
        self.receipt = receipt
        self.multiple = 4 if self.device.type == "cpu" else 128
        mixed = checkpoint["format"] >= 3
        self.detector = MixedDetector(codes=checkpoint["format"] >= 4) if mixed else line_detector()
        if mixed:
            self.direction = direction_classifier()
            self.direction.load_state_dict(checkpoint.pop("direction"))
            self.direction.eval().to(self.device)
        self.reader = ConvCTCRecognizer(len(checkpoint["alphabet"]))
        if checkpoint["format"] == 5:
            self.reader = ReceiptReader(self.reader)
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
