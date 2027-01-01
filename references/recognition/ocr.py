# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Read page images with the synthetic document checkpoint."""

import torch

from holocron.models.recognition import ConvCTCRecognizer, PairwiseLayout
from holocron.trainer import resolve_device
from references.recognition.page_detection import (
    CropDirection,
    MixedDetector,
    ReceiptRouter,
    direction_classifier,
    line_detector,
)
from references.recognition.runtime import PRINT_ROLES, ROLES, CompactOCR, main


class _Correction(torch.nn.Module):
    def __init__(self, layer, rank, plate=0):
        super().__init__()
        self.down = torch.nn.Conv2d(layer.in_channels, rank, layer.kernel_size, layer.stride, layer.padding, bias=False)
        self.up = torch.nn.Conv2d(rank, layer.out_channels, 1)
        self.gain = torch.nn.Parameter(torch.zeros(1, layer.out_channels, 1, 1))
        torch.nn.init.zeros_(self.up.weight)
        torch.nn.init.zeros_(self.up.bias)
        if plate:
            self.plate = _Correction(layer, plate)
            self.field = torch.nn.Parameter(torch.zeros_like(self.gain))

    def forward(self, x, y, profile):
        p = getattr(self, "plate", None)
        if self.down is None:
            widths = [self.up.out_channels, self.up.in_channels]
            if p is not None:
                widths.append(p.up.in_channels)
            y, low, *extra = y.split(widths, 1)
        if isinstance(profile, tuple) and not profile[0]:
            if not profile[2]:
                return y + profile[1] * self.field
            if self.down is not None and not profile[1]:
                return self.plate(x, y, profile[2])
        if self.down is not None:
            low = self.down(x)
        if p is None:
            return y + profile * (self.up(low) + self.gain * y)
        other = extra[0] if self.down is None else p.down(x)
        a, b, c = profile[0], profile[1], profile[2]
        if hasattr(self, "joint"):
            # Gate the low-rank channels before the large projection. Keep the
            # thermal bias in the convolution for identical FP16 rounding.
            z = torch.nn.functional.conv2d(torch.cat((a * low, c * other), 1), self.joint, self.up.bias)
            offset = (a - 1) * self.up.bias + b * self.field.flatten() + c * p.up.bias
            return y + (z + offset[None, :, None, None] + y * (a * self.gain + c * p.gain))
        return y + a * (self.up(low) + self.gain * y) + b * self.field + c * (p.up(other) + p.gain * y)


class ReceiptReader(torch.nn.Module):
    """Share the frozen CTC reader across print, receipts, short fields and plates."""

    def __init__(self, reader, *, scenes=False):
        super().__init__()
        self.base = reader.eval().requires_grad_(False)
        self.adjust = torch.nn.ModuleList()
        for layer in reader.modules():
            if isinstance(layer, torch.nn.Conv2d):
                head = layer is reader.head
                rank = 3 if head else 2 if layer.out_channels <= 64 and layer.kernel_size == (3, 3) else 1
                self.adjust.append(_Correction(layer, 7 if head else 2, rank if scenes else 0))

    def forward(self, images, lengths, profile=1.0, support=None):
        # Apply corrections after normalization so each frozen convolution
        # can still be fused with its batch norm for deployment.
        layers = iter(self.adjust)
        if isinstance(profile, (float, int)) and hasattr(self.adjust[0], "plate"):
            profile = images.new_tensor([profile, 0, 0])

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

    def __init__(self, path, device="cpu", *, scan=False, receipt=False, field=False):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        version = checkpoint.get("format")
        if version not in {2, 3, 4, 5, 6} or tuple(checkpoint["roles"]) not in {ROLES, PRINT_ROLES}:
            raise ValueError("expected a compact document checkpoint")
        self.device = resolve_device(device)
        self.threads = torch.get_num_threads()
        self.scan = scan
        self.receipt = receipt
        self.field = field
        # Extra padded frames change the right edge of the CTC context.
        self.multiple = 128 if self.device.type == "mps" else 4
        self.detector = (
            MixedDetector(codes=version >= 4, scenes=version == 6, signs=checkpoint.get("signs", False))
            if version >= 3
            else line_detector()
        )
        if version >= 3:
            state = checkpoint.pop("direction")
            if checkpoint.get("rectify"):
                self.direction = CropDirection(weights=state)
            else:
                self.direction = direction_classifier()
                self.direction.load_state_dict(state)
            self.direction.eval().to(self.device)
        self.reader = ConvCTCRecognizer(len(checkpoint["alphabet"]))
        if version >= 5:
            self.reader = ReceiptReader(self.reader, scenes=version == 6)
        self.layout = PairwiseLayout(len(checkpoint["roles"]))
        if "router" in checkpoint:
            self.router = ReceiptRouter()
            self.router.load_state_dict(checkpoint.pop("router"))
            self.router.eval().to(self.device)
            self.layout.local.bias = self.layout.global_nodes.bias = None
            checkpoint["router"] = True
        for name, model in (("detector", self.detector), ("reader", self.reader), ("layout", self.layout)):
            model.load_state_dict(checkpoint.pop(name))
            model.eval()
        self.detector.to(self.device)
        self.reader.to(self.device)
        if self.device.type == "cpu":
            self.detector.to(memory_format=torch.channels_last)
        self.metadata = checkpoint

    @torch.inference_mode()
    def _run(self, name, *, skip_upright=False, **inputs):
        if skip_upright:
            _, _, angles, codes = self.detector.detect(torch.from_numpy(inputs["images"]).to(self.device))
            return None, angles.cpu().numpy(), codes.cpu().numpy()
        # A fixed field profile skips the unused receipt and plate projections.
        tensors = [
            tuple(a.tolist())
            if k == "profile" and a.shape == (3,) and not a[0] and not a[2]
            else torch.from_numpy(a).to(self.device if name != "layout" and k != "lengths" else "cpu")
            for k, a in inputs.items()
        ]
        output = getattr(self, name)(*tensors)
        return tuple(v.cpu().numpy() for v in (output if isinstance(output, tuple) else (output,)))


if __name__ == "__main__":
    main()
