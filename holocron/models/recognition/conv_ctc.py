# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""A fully convolutional reader for variable-width text lines."""

import torch
from torch import Tensor, nn

from .crnn import _validate_lengths

__all__ = ["ConvCTCRecognizer"]


class ConvCTCRecognizer(nn.Module):
    """Recognize grayscale lines with a convolutional encoder and temporal convolutions.

    Args:
        num_classes: alphabet size excluding CTC blank

    Inputs follow the same convention as CTCRecognizer. White pixels are +1.
    Each output step spans four input columns. Horizontal context is local,
    so the model can read longer lines than those seen during training.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        layers = []
        channels = 1
        widths = (16, 32, 64, 96)
        for index, width in enumerate(widths):
            layers.extend([
                nn.Conv2d(channels, width, 3, (2, 2 if index < 2 else 1), padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            ])
            channels = width
        self.encoder = nn.Sequential(
            *layers, nn.Conv2d(channels, channels, (2, 1), bias=False), nn.BatchNorm2d(channels), nn.ReLU()
        )
        self.context = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, 40, 1, bias=False),
                nn.BatchNorm2d(40),
                nn.ReLU(),
                nn.Conv2d(40, channels, (1, 7), padding=(0, 3), bias=False),
                nn.BatchNorm2d(channels),
            )
            for _ in range(4)
        ])
        self.head = nn.Conv2d(channels, num_classes + 1, 1)

    def forward(self, images: Tensor, lengths: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:3] != (1, 32) or images.shape[0] == 0 or images.shape[-1] % 4:
            raise ValueError("expected nonempty (N, 1, 32, W) images with width divisible by four")
        _validate_lengths(lengths, images.shape[0], images.shape[-1] // 4)
        features = self.encoder(1 - images)
        valid = torch.arange(features.shape[-1], device=images.device)[None, :] < lengths.to(images.device)[:, None]
        for block in self.context:
            features = (features + block(features * valid[:, None, None, :])).relu()
        return self.head(features).squeeze(2).permute(2, 0, 1).log_softmax(-1)
