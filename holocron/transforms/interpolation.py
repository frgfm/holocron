# Copyright (C) 2022-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

from enum import StrEnum
from math import sqrt
from numbers import Integral
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import v2 as T
from torchvision.transforms.v2.functional import get_size, pad, resize

__all__ = ["RandomZoomOut", "Resize", "ResizeMethod"]


class ResizeMethod(StrEnum):
    """Resize methods
    Available methods are ``squish``, ``pad``.
    """

    SQUISH = "squish"
    PAD = "pad"


class Resize(T.Resize):
    """Implements a more flexible resizing scheme.

    ![Resize example](https://github.com/frgfm/Holocron/releases/download/v0.2.1/resize_example.png)

    Example:
        ```python
        from holocron.transforms import Resize, ResizeMethod
        pil_img = ...
        tf = Resize((224, 224), mode=ResizeMethod.PAD)
        resized_img = tf(pil_img)
        ```

    Args:
        size: the desired height and width of the image in pixels
        mode: the resizing scheme ("squish" is similar to PyTorch, "pad" will preserve the aspect ratio and pad)
        pad_mode: padding mode when `mode` is "pad"
        kwargs: options for [`torchvision.transforms.v2.Resize`][torchvision.transforms.v2.Resize].
            `antialias` applies to squish mode. Padded bilinear and bicubic resizing always use antialiasing.
    """

    def __init__(
        self,
        size: tuple[int, int],
        mode: ResizeMethod = ResizeMethod.SQUISH,
        pad_mode: str = "constant",
        **kwargs: Any,
    ) -> None:
        if not isinstance(mode, ResizeMethod):
            raise TypeError("mode is expected to be a ResizeMethod")
        if (
            not isinstance(size, (tuple, list))
            or len(size) != 2
            or any(not isinstance(s, Integral) or s <= 0 for s in size)
        ):
            raise ValueError("size is expected to be a sequence of 2 positive integers")
        super().__init__(tuple(map(int, size)), **kwargs)
        if mode == ResizeMethod.PAD:
            self.antialias = True
        self.mode: ResizeMethod = mode
        self.pad_mode: str = pad_mode
        self.size: tuple[int, int]

    def _fit(self, image: Image.Image | torch.Tensor, scale: float) -> tuple[int, int]:
        if isinstance(image, torch.Tensor) and image.ndim < 3:
            raise ValueError("expected an image tensor of shape (..., C, H, W)")
        h, w = get_size(image)
        ratio = h / w
        height, width = self.size
        if height / width > ratio:
            height = width * ratio
        else:
            width = height / ratio
        factor = sqrt(scale)
        return max(1, round(height * factor)), max(1, round(width * factor))

    def get_params(self, image: Image.Image | torch.Tensor) -> tuple[int, int]:  # noqa: D102
        return self._fit(image, 1)

    def forward(self, image: Image.Image | torch.Tensor) -> Image.Image | torch.Tensor:  # noqa: D102
        if self.mode == ResizeMethod.SQUISH:
            return super().forward(image)
        h, w = self.get_params(image)
        img = resize(image, [h, w], self.interpolation, antialias=self.antialias)
        dh, dw = self.size[0] - h, self.size[1] - w
        if not (dh or dw):
            return img
        return pad(img, [dw // 2, dh // 2, (dw + 1) // 2, (dh + 1) // 2], padding_mode=self.pad_mode)


class RandomZoomOut(Resize):
    """Shrink the image on a centered, fixed-size canvas.

    ![RandomZoomOut example](https://github.com/frgfm/Holocron/releases/download/v0.2.1/randomzoomout_example.png)

    Example:
        ```python
        from holocron.transforms import RandomZoomOut
        pil_img = ...
        tf = RandomZoomOut((224, 224), scale=(0.3, 1.))
        resized_img = tf(pil_img)
        ```

    Args:
        size: the desired height and width of the image in pixels
        scale: fraction of the largest fitted image area, in (0, 1]. A batch shares one scale.
        kwargs: the keyword arguments of [`torchvision.transforms.v2.Resize`][torchvision.transforms.v2.Resize]
    """

    def __init__(self, size: tuple[int, int], scale: tuple[float, float] = (0.5, 1.0), **kwargs: Any) -> None:
        super().__init__(size, ResizeMethod.PAD, **kwargs)
        if len(scale) != 2 or not 0 < scale[0] <= scale[1] <= 1:
            raise ValueError("expected 0 < scale[0] <= scale[1] <= 1")
        # Zoom has always honored the caller's interpolation settings.
        self.antialias = kwargs.get("antialias", True)
        self.scale = scale

    def get_params(self, image: Image.Image | torch.Tensor) -> tuple[int, int]:  # noqa: D102
        low, high = self.scale
        return self._fit(image, low if low == 1 else torch.empty(()).uniform_(low, high).item())
