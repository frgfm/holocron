# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import math

import torch
from torch import Tensor
from torchvision.ops.boxes import box_area

__all__ = ["box_giou", "ciou_loss", "diou_loss"]


def _geometry(boxes1: Tensor, boxes2: Tensor, aligned: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    area1, area2 = box_area(boxes1), box_area(boxes2)
    if not aligned:
        boxes1, area1 = boxes1[:, None], area1[:, None]
    lo1, hi1 = boxes1.split(2, -1)
    lo2, hi2 = boxes2.split(2, -1)
    inter = (torch.minimum(hi1, hi2) - torch.maximum(lo1, lo2)).clamp_min(0).prod(-1)
    union = area1 + area2 - inter
    extent = torch.maximum(hi1, hi2) - torch.minimum(lo1, lo2)
    return inter / union.masked_fill(union == 0, 1), union, extent


def box_giou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    r"""Computes the Generalized-IoU as described in ["Generalized Intersection over Union: A Metric and A Loss
    for Bounding Box Regression"](https://arxiv.org/pdf/1902.09630.pdf). This implementation was adapted
    from https://github.com/facebookresearch/detr/blob/master/util/box_ops.py

    The generalized IoU is defined as follows:

    $$
    GIoU = IoU - \frac{|C - A \cup B|}{|C|}
    $$

    where $\IoU$ is the Intersection over Union,
    $A \cup B$ is the area of the boxes' union,
    and $C$ is the area of the smallest enclosing box covering the two boxes.

    Args:
        boxes1: bounding boxes of shape [M, 4]
        boxes2: bounding boxes of shape [N, 4]

    Returns:
        Generalized-IoU of shape [M, N]

    Raises:
        AssertionError: if the boxes are in incorrect coordinate format
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    if torch.any(boxes1[:, 2:] < boxes1[:, :2]) or torch.any(boxes2[:, 2:] < boxes2[:, :2]):
        raise AssertionError("Incorrect coordinate format")
    iou, union, extent = _geometry(_upcast(boxes1), _upcast(boxes2))
    area = extent.prod(-1)
    return iou - (area - union) / area.masked_fill(area == 0, 1)


def _penalty(boxes1: Tensor, boxes2: Tensor, extent: Tensor) -> Tensor:
    delta = (boxes1[..., :2] + boxes1[..., 2:]) - (boxes2[..., :2] + boxes2[..., 2:])
    diagonal = extent.square().sum(-1)
    return delta.square().sum(-1) / (4 * diagonal.masked_fill(diagonal == 0, 1))


def iou_penalty(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """Implements the penalty term for the Distance-IoU loss

    Args:
        boxes1: bounding boxes of shape [M, 4]
        boxes2: bounding boxes of shape [N, 4]

    Returns:
        penalty term of shape [M, N]
    """
    boxes1, boxes2 = _upcast(boxes1), _upcast(boxes2)
    extent = torch.maximum(boxes1[:, None, 2:], boxes2[:, 2:]) - torch.minimum(boxes1[:, None, :2], boxes2[:, :2])
    return _penalty(boxes1[:, None], boxes2, extent)


def diou_loss(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    r"""Computes the Distance-IoU loss as described in ["Distance-IoU Loss: Faster and Better Learning for
    Bounding Box Regression"](https://arxiv.org/pdf/1911.08287.pdf).

    The loss is defined as follows:

    $$
    \mathcal{L}_{DIoU} = 1 - IoU + \frac{\rho^2(b, b^{GT})}{c^2}
    $$

    Illustration from the original paper:

    ![Distance-IoU loss](https://github.com/frgfm/Holocron/releases/download/v0.1.3/diou_loss.png)

    where $\IoU$ is the Intersection over Union,
    $b$ and $b^{GT}$ are the centers of the box and the ground truth box respectively,
    $c$ is the diagonal length of the smallest enclosing box covering the two boxes,
    and $\rho(.)$ is the Euclidean distance.

    Args:
        boxes1: bounding boxes of shape [M, 4]
        boxes2: bounding boxes of shape [N, 4]

    Returns:
        Distance-IoU loss of shape [M, N]
    """
    boxes1, boxes2 = _upcast(boxes1), _upcast(boxes2)
    iou, _, extent = _geometry(boxes1, boxes2)
    return 1 - iou + _penalty(boxes1[:, None], boxes2, extent)


def _upcast(boxes: Tensor) -> Tensor:
    if boxes.dtype in {torch.float32, torch.float64}:
        return boxes
    wide = boxes.dtype in {torch.int32, torch.int64} and boxes.device.type != "mps"
    return boxes.double() if wide else boxes.float()


def aspect_ratio(boxes: Tensor) -> Tensor:
    """Computes the aspect ratio of boxes

    Args:
        boxes: bounding boxes of shape [N, 4]

    Returns:
        aspect ratio of shape [N]
    """
    boxes = _upcast(boxes)
    w, h = (boxes[..., 2:] - boxes[..., :2]).unbind(-1)
    return torch.atan2(w, h.masked_fill((w == 0) & (h == 0), 1))


def aspect_ratio_consistency(boxes1: Tensor, boxes2: Tensor, *, aligned: bool = False) -> Tensor:
    """Computes the aspect ratio consistency from the complete IoU loss

    Args:
        boxes1: bounding boxes of shape [M, 4]
        boxes2: bounding boxes of shape [N, 4]
        aligned: compare corresponding pairs only (M = N), returning shape [N]

    Returns:
        aspect ratio consistency of shape [M, N] or [N] for aligned pairs
    """
    a = aspect_ratio(boxes1)
    return ((a if aligned else a[:, None]) - aspect_ratio(boxes2)).square() * (4 / math.pi**2)


def ciou_loss(boxes1: Tensor, boxes2: Tensor, *, aligned: bool = False) -> Tensor:
    r"""Computes the Complete IoU loss as described in ["Distance-IoU Loss: Faster and Better Learning for
    Bounding Box Regression"](https://arxiv.org/pdf/1911.08287.pdf).

    The loss is defined as follows:

    $$
    \mathcal{L}_{CIoU} = 1 - IoU + \frac{\rho^2(b, b^{GT})}{c^2} + \alpha v
    $$

    where $\IoU$ is the Intersection over Union,
    $b$ and $b^{GT}$ are the centers of the box and the ground truth box respectively,
    $c$ is the diagonal length of the smallest enclosing box covering the two boxes,
    $\rho(.)$ is the Euclidean distance,
    $\alpha$ is a positive trade-off parameter,
    and $v$ is the aspect ratio consistency.

    More specifically:

    $$
    v = \frac{4}{\pi^2} \Big(\arctan{\frac{w^{GT}}{h^{GT}}} - \arctan{\frac{w}{h}}\Big)^2
    $$

    and

    $$
    \alpha = \frac{v}{(1 - IoU) + v}
    $$

    Both inputs use ordered corners with `x1 <= x2` and `y1 <= y2`.

    Args:
        boxes1: bounding boxes of shape [M, 4]
        boxes2: bounding boxes of shape [N, 4]
        aligned: compare corresponding pairs only (M = N), returning shape [N]

    Returns:
        Complete IoU loss of shape [M, N] or [N] for aligned pairs

    Raises:
        ValueError: if aligned boxes have different shapes

    Example:
        ```python
        import torch
        from holocron.ops.boxes import ciou_loss
        boxes1 = torch.tensor([[0, 0, 100, 100], [100, 100, 200, 200]], dtype=torch.float32)
        boxes2 = torch.tensor([[50, 50, 150, 150]], dtype=torch.float32)
        ciou_loss(boxes1, boxes2)
        ```
    """
    if aligned and boxes1.shape != boxes2.shape:
        raise ValueError("aligned boxes must have the same shape")
    boxes1, boxes2 = _upcast(boxes1), _upcast(boxes2)
    iou, _, extent = _geometry(boxes1, boxes2, aligned)
    v = aspect_ratio_consistency(boxes1, boxes2, aligned=aligned)
    penalty = _penalty(boxes1 if aligned else boxes1[:, None], boxes2, extent)
    return 1 - iou + penalty + v.square() / (1 - iou + v).clamp_min(torch.finfo(v.dtype).tiny)
