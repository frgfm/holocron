# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Page layout from the geometry of text lines."""

import torch
from torch import Tensor, nn

__all__ = ["LineLayout", "PairwiseLayout"]


class LineLayout(nn.Module):
    """Classify lines and predict pairwise reading order from normalized boxes.

    Args:
        num_classes: number of semantic roles for each text line

    Each page is an unordered set of rectangles in left, top, right, bottom
    order with coordinates relative to the page width and height. The output
    contains role logits (N, C) and antisymmetric order logits (N, N).
    A positive entry (i, j) means line i should precede line j.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.embed = nn.Linear(6, 48)
        self.context = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(48, 4, 96, dropout=0.05, batch_first=True),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.roles = nn.Linear(48, num_classes)
        self.order = nn.Linear(48, 48)

    def forward(self, boxes: Tensor) -> tuple[Tensor, Tensor]:
        if boxes.ndim != 2 or boxes.shape[1] != 4 or boxes.shape[0] == 0:
            raise ValueError("expected boxes with shape (N, 4) and at least one line")
        width, height = (boxes[:, 2:] - boxes[:, :2]).unbind(-1)
        features = torch.cat((boxes, width[:, None], height[:, None] * 40), dim=1)
        encoded = self.context(self.embed(features).unsqueeze(0)).squeeze(0)
        first, second = self.order(encoded).chunk(2, dim=-1)
        scores = first @ second.T
        return self.roles(encoded), scores - scores.T


class PairwiseLayout(nn.Module):
    """Predict roles and precedence from boxes and six transcript statistics.

    The first four columns are normalized left, top, right and bottom edges.
    The reference runtime builds the remaining features from recognized text.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        dim = 36
        self.geometry = nn.Linear(17, dim)
        self.local = nn.Linear(12, 2 * dim)
        self.edges = nn.Sequential(nn.ReLU(), nn.Linear(dim, dim), nn.ReLU())
        self.context = nn.Sequential(nn.Linear(12 + 2 * dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU())
        self.roles = nn.Linear(dim, num_classes)
        self.global_nodes = nn.Linear(dim, 2 * dim)
        self.global_edges = nn.Linear(dim, dim)
        self.order = nn.Sequential(nn.ReLU(), nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, lines: Tensor) -> tuple[Tensor, Tensor]:
        if lines.ndim != 2 or lines.shape[1] != 10 or lines.shape[0] == 0:
            raise ValueError("expected nonempty (N, 10) line features")
        boxes = lines[:, :4]
        left, top, right, bottom = boxes.unbind(1)
        width, height = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0.002).unbind(1)
        nodes = torch.cat((boxes, width[:, None], height[:, None] * 35, lines[:, 4:]), 1)

        # Compare offsets in page units, line heights and line widths.
        # Absolute distances alone can confuse narrow columns with cells.
        def diff(t: Tensor) -> Tensor:
            return t[:, None] - t

        scale = (height[:, None] + height).clamp(min=0.01) * 0.5
        dx, dy = diff(left), diff((top + bottom) * 0.5)
        overlap = torch.minimum(right[:, None], right) - torch.maximum(left[:, None], left)
        relative = torch.stack(
            [
                dx,
                dy,
                diff(right),
                dx * 10,
                dy * 10,
                overlap * 10,
                overlap / torch.minimum(width[:, None], width),
                dx / scale,
                dy / scale,
                diff(right) / scale,
                diff(bottom) / scale,
                dy.abs() / scale,
                dx.abs() / scale,
                dx / width,
                diff(right) / width,
                overlap / scale,
                dy.abs().clamp_min(1e-30).sqrt() * 2,
            ],
            -1,
        ).clamp(-3, 3)

        # Project before broadcasting so line features are stored only once.
        first, second = self.local(nodes).chunk(2, 1)
        position = self.geometry(relative)
        edges = self.edges(position + first[:, None] + second)
        context = self.context(torch.cat((nodes, edges.mean(1), edges.amax(1)), 1))
        first, second = self.global_nodes(context).chunk(2, 1)
        scores = self.order(position + self.global_edges(edges) + first[:, None] + second).squeeze(-1)
        return self.roles(context), scores - scores.T
