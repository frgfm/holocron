# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

from collections import OrderedDict
from collections.abc import Callable
from enum import Enum
from functools import partial
from math import ceil
from typing import Any

import torch
from torch import Tensor, nn

from holocron.nn import GlobalAvgPool2d, init

from ..checkpoints import Checkpoint, Dataset, _handle_legacy_pretrained
from ..utils import _checkpoint, _configure_model, _imagenette_recipe, conv_sequence

__all__ = [
    "ReXBlock",
    "ReXNet",
    "ReXNet1_0x_Checkpoint",
    "ReXNet1_3x_Checkpoint",
    "ReXNet1_5x_Checkpoint",
    "ReXNet2_0x_Checkpoint",
    "ReXNet2_2x_Checkpoint",
    "SEBlock",
    "rexnet1_0x",
    "rexnet1_3x",
    "rexnet1_5x",
    "rexnet2_0x",
    "rexnet2_2x",
]


class SEBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        se_ratio: int = 12,
        act_layer: nn.Module | None = None,
        norm_layer: Callable[[int], nn.Module] | None = None,
        drop_layer: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.pool = GlobalAvgPool2d(flatten=False)
        self.conv = nn.Sequential(
            *conv_sequence(
                channels,
                channels // se_ratio,
                act_layer,
                norm_layer,
                drop_layer,
                kernel_size=1,
                stride=1,
            ),
            nn.Conv2d(channels // se_ratio, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        y = self.pool(x)
        y = self.conv(y)
        return x * y


class ReXBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: int,
        t: int,
        stride: int,
        use_se: bool = True,
        se_ratio: int = 12,
        act_layer: nn.Module | None = None,
        norm_layer: Callable[[int], nn.Module] | None = None,
        drop_layer: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()

        expand_act = nn.SiLU(inplace=True) if act_layer is None else act_layer
        if act_layer is None:
            act_layer = nn.ReLU6(inplace=True)

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        self.use_shortcut: bool = stride == 1 and in_channels <= channels
        self.in_channels: int = in_channels
        self.out_channels: int = channels

        layers = []
        if t != 1:
            dw_channels = in_channels * t
            layers.extend(
                conv_sequence(
                    in_channels,
                    dw_channels,
                    expand_act,
                    norm_layer,
                    drop_layer,
                    kernel_size=1,
                    stride=1,
                )
            )
        else:
            dw_channels = in_channels

        layers.extend(
            conv_sequence(
                dw_channels,
                dw_channels,
                None,
                norm_layer,
                drop_layer,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=dw_channels,
            )
        )

        if use_se:
            layers.append(SEBlock(dw_channels, se_ratio, act_layer, norm_layer, drop_layer))

        layers.append(act_layer)
        layers.extend(conv_sequence(dw_channels, channels, None, norm_layer, drop_layer, kernel_size=1, stride=1))
        self.conv = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv(x)
        if self.use_shortcut:
            # Slice assignment exports a pair of full-size ScatterND operations.
            if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
                return torch.cat((out[:, : self.in_channels] + x, out[:, self.in_channels :]), 1)
            out[:, : self.in_channels].add_(x)

        return out


class ReXNet(nn.Sequential):
    def __init__(
        self,
        width_mult: float = 1.0,
        depth_mult: float = 1.0,
        num_classes: int = 1000,
        in_channels: int = 3,
        in_planes: int = 16,
        final_planes: int = 180,
        use_se: bool = True,
        se_ratio: int = 12,
        dropout_ratio: float = 0.2,
        bn_momentum: float = 0.1,
        act_layer: nn.Module | None = None,
        norm_layer: Callable[[int], nn.Module] | None = None,
        drop_layer: Callable[..., nn.Module] | None = None,
    ) -> None:
        """Adapted from https://github.com/clovaai/rexnet/blob/master/rexnetv1.py

        Raises:
            ValueError: if a width or depth multiplier is nonpositive
        """
        if width_mult <= 0 or depth_mult <= 0:
            raise ValueError("width_mult and depth_mult must be positive")
        stem_act = nn.SiLU(inplace=True) if act_layer is None else act_layer
        if norm_layer is None or norm_layer is nn.BatchNorm2d:
            norm_layer = partial(nn.BatchNorm2d, momentum=bn_momentum)

        num_blocks = [ceil(n * depth_mult) for n in (1, 2, 2, 3, 3, 5)]
        strides = [s if i == 0 else 1 for n, s in zip(num_blocks, (1, 2, 2, 2, 1, 2), strict=True) for i in range(n)]
        depth = sum(num_blocks)

        inplanes = in_planes / min(width_mult, 1)
        chans = [round(32 * max(width_mult, 1))]
        chans.extend(round(width_mult * (inplanes + idx * final_planes / depth)) for idx in range(depth))
        se_start = num_blocks[0] + num_blocks[1]

        layers = conv_sequence(
            in_channels,
            chans[0],
            stem_act,
            norm_layer,
            drop_layer,
            kernel_size=3,
            stride=2,
            padding=1,
        )

        layers.extend([
            ReXBlock(
                chans[i],
                chans[i + 1],
                6 if i else 1,
                stride,
                use_se and i >= se_start,
                se_ratio,
                act_layer,
                norm_layer,
                drop_layer,
            )
            for i, stride in enumerate(strides)
        ])

        pen_channels = int(width_mult * 1280)
        layers.extend(
            conv_sequence(
                chans[-1],
                pen_channels,
                stem_act,
                norm_layer,
                drop_layer,
                kernel_size=1,
                stride=1,
                padding=0,
            )
        )

        super().__init__(
            OrderedDict([
                ("features", nn.Sequential(*layers)),
                ("pool", GlobalAvgPool2d(flatten=True)),
                ("head", nn.Sequential(nn.Dropout(dropout_ratio), nn.Linear(pen_channels, num_classes))),
            ])
        )

        # Init all layers
        init.init_module(self, nonlinearity="relu")


def _rexnet(
    checkpoint: Checkpoint | None,
    progress: bool,
    width_mult: float,
    depth_mult: float,
    **kwargs: Any,
) -> ReXNet:
    outputs = len(checkpoint.meta.categories) if checkpoint else kwargs.get("num_classes", 1000)
    classes = kwargs.pop("num_classes", outputs)
    model = ReXNet(width_mult, depth_mult, num_classes=outputs, **kwargs)
    _configure_model(model, checkpoint, progress=progress)
    if classes != outputs:
        head = model[-1]
        head[1] = nn.Linear(head[1].in_features, classes)
    return model


class ReXNet1_0x_Checkpoint(Enum):
    # Porting of Ross Wightman's weights
    IMAGENET1K = _checkpoint(
        arch="rexnet1_0x",
        url="https://github.com/frgfm/Holocron/releases/download/v0.1.2/rexnet1_0x_224-ab7b9733.pth",
        dataset=Dataset.IMAGENET1K,
        acc1=0.7786,
        acc5=0.93870,
        sha256="ab7b973341a59832099f6ee2a41eb51121b287ad4adaae8b2cd8dd92ef058f01",
        size=19424064,
        num_params=4796186,
    )

    IMAGENETTE = _checkpoint(
        arch="rexnet1_0x",
        url="https://github.com/frgfm/Holocron/releases/download/v0.2.1/rexnet1_0x_224-7c19fd53.pth",
        acc1=0.9439,
        acc5=0.9962,
        sha256="7c19fd53a5433927e9b4b22fa9cb0833eb1e4c3254b4079b6818fce650a77943",
        size=14351299,
        num_params=3527996,
        commit="d4a59999179b42fc0d3058ac6b76cc41f49dd56e",
        train_args=_imagenette_recipe("rexnet1_0x"),
    )
    DEFAULT = IMAGENET1K


def rexnet1_0x(
    pretrained: bool = False,
    checkpoint: Checkpoint | None = None,
    progress: bool = True,
    **kwargs: Any,
) -> ReXNet:
    """ReXNet-1.0x from
    ["ReXNet: Diminishing Representational Bottleneck on Convolutional Neural Network"](https://arxiv.org/pdf/2007.00992.pdf)

    Args:
        pretrained: If True, returns a model pre-trained on ImageNet-1K
        checkpoint: If specified, the model's parameters will be set to the checkpoint's values
        progress: If True, displays a progress bar of the download to stderr
        kwargs: keyword args of [`ReXNet`][holocron.models.classification.rexnet.ReXNet]

    Returns:
        classification model

    ::: holocron.models.ReXNet1_0x_Checkpoint
        options:
            heading_level: 4
            show_if_no_docstring: true
    """
    checkpoint = _handle_legacy_pretrained(
        pretrained,
        checkpoint,
        ReXNet1_0x_Checkpoint.DEFAULT.value,
    )
    return _rexnet(checkpoint, progress, 1, 1, **kwargs)


class ReXNet1_3x_Checkpoint(Enum):
    # Porting of Ross Wightman's weights
    IMAGENET1K = _checkpoint(
        arch="rexnet1_3x",
        url="https://github.com/frgfm/Holocron/releases/download/v0.1.2/rexnet1_3x_224-95479104.pth",
        dataset=Dataset.IMAGENET1K,
        acc1=0.7950,
        acc5=0.9468,
        sha256="95479104024ce294abbdd528df62bd1a23e67a9db2956e1d6cdb9a9759dc1c69",
        size=30513885,
        num_params=7556198,
    )

    IMAGENETTE = _checkpoint(
        arch="rexnet1_3x",
        url="https://github.com/frgfm/Holocron/releases/download/v0.2.1/rexnet1_3x_224-cf85ae91.pth",
        acc1=0.9488,
        acc5=0.9939,
        sha256="cf85ae919cbc9484f9fa150106451f68d2e84c73f1927a1b80aeeaa243ccd65b",
        size=23920480,
        num_params=5907848,
        commit="d4a59999179b42fc0d3058ac6b76cc41f49dd56e",
        train_args=_imagenette_recipe("rexnet1_3x"),
    )
    DEFAULT = IMAGENET1K


def rexnet1_3x(
    pretrained: bool = False,
    checkpoint: Checkpoint | None = None,
    progress: bool = True,
    **kwargs: Any,
) -> ReXNet:
    """ReXNet-1.3x from
    ["ReXNet: Diminishing Representational Bottleneck on Convolutional Neural Network"](https://arxiv.org/pdf/2007.00992.pdf)

    Args:
        pretrained: If True, returns a model pre-trained on ImageNet-1K
        checkpoint: If specified, the model's parameters will be set to the checkpoint's values
        progress: If True, displays a progress bar of the download to stderr
        kwargs: keyword args of [`ReXNet`][holocron.models.classification.rexnet.ReXNet]

    Returns:
        classification model

    ::: holocron.models.ReXNet1_3x_Checkpoint
        options:
            heading_level: 4
            show_if_no_docstring: true
    """
    checkpoint = _handle_legacy_pretrained(
        pretrained,
        checkpoint,
        ReXNet1_3x_Checkpoint.DEFAULT.value,
    )
    return _rexnet(checkpoint, progress, 1.3, 1, **kwargs)


class ReXNet1_5x_Checkpoint(Enum):
    # Porting of Ross Wightman's weights
    IMAGENET1K = _checkpoint(
        arch="rexnet1_5x",
        url="https://github.com/frgfm/Holocron/releases/download/v0.1.2/rexnet1_5x_224-c42a16ac.pth",
        dataset=Dataset.IMAGENET1K,
        acc1=0.8031,
        acc5=0.9517,
        sha256="c42a16ac73470d64852b8317ba9e875c833595a90a086b90490a696db9bb6a96",
        size=39232451,
        num_params=9727562,
    )

    IMAGENETTE = _checkpoint(
        arch="rexnet1_5x",
        url="https://github.com/frgfm/Holocron/releases/download/v0.2.1/rexnet1_5x_224-4b9d7a59.pth",
        acc1=0.9447,
        acc5=0.9962,
        sha256="4b9d7a5901da6c2b9386987a6120bc86089d84df7727e43b78a4dfe2fc1c719a",
        size=31625286,
        num_params=7825772,
        commit="d4a59999179b42fc0d3058ac6b76cc41f49dd56e",
        train_args=_imagenette_recipe("rexnet1_5x"),
    )
    DEFAULT = IMAGENET1K


def rexnet1_5x(
    pretrained: bool = False,
    checkpoint: Checkpoint | None = None,
    progress: bool = True,
    **kwargs: Any,
) -> ReXNet:
    """ReXNet-1.5x from
    ["ReXNet: Diminishing Representational Bottleneck on Convolutional Neural Network"](https://arxiv.org/pdf/2007.00992.pdf)

    Args:
        pretrained: If True, returns a model pre-trained on ImageNet-1K
        checkpoint: If specified, the model's parameters will be set to the checkpoint's values
        progress: If True, displays a progress bar of the download to stderr
        kwargs: keyword args of [`ReXNet`][holocron.models.classification.rexnet.ReXNet]

    Returns:
        classification model

    ::: holocron.models.ReXNet1_5x_Checkpoint
        options:
            heading_level: 4
            show_if_no_docstring: true
    """
    checkpoint = _handle_legacy_pretrained(
        pretrained,
        checkpoint,
        ReXNet1_5x_Checkpoint.DEFAULT.value,
    )
    return _rexnet(checkpoint, progress, 1.5, 1, **kwargs)


class ReXNet2_0x_Checkpoint(Enum):
    # Porting of Ross Wightman's weights
    IMAGENET1K = _checkpoint(
        arch="rexnet2_0x",
        url="https://github.com/frgfm/Holocron/releases/download/v0.1.2/rexnet2_0x_224-c8802402.pth",
        dataset=Dataset.IMAGENET1K,
        acc1=0.8164,
        acc5=0.9567,
        sha256="c8802402442551c77fe3874f84d4d7eb1bd67cce274375db11a869ed074a1089",
        size=65865977,
        num_params=16365244,
    )

    IMAGENETTE = _checkpoint(
        arch="rexnet2_0x",
        url="https://github.com/frgfm/Holocron/releases/download/v0.2.1/rexnet2_0x_224-3f00641e.pth",
        acc1=0.9524,
        acc5=0.9957,
        sha256="3f00641e48a6d1d3c9794534eb372467e0730700498933c9e79e60c838671d13",
        size=55724412,
        num_params=13829854,
        commit="d4a59999179b42fc0d3058ac6b76cc41f49dd56e",
        train_args=_imagenette_recipe("rexnet2_0x", batch_size=32),
    )
    DEFAULT = IMAGENET1K


def rexnet2_0x(
    pretrained: bool = False,
    checkpoint: Checkpoint | None = None,
    progress: bool = True,
    **kwargs: Any,
) -> ReXNet:
    """ReXNet-2.0x from
    ["ReXNet: Diminishing Representational Bottleneck on Convolutional Neural Network"](https://arxiv.org/pdf/2007.00992.pdf)

    Args:
        pretrained: If True, returns a model pre-trained on ImageNet-1K
        checkpoint: If specified, the model's parameters will be set to the checkpoint's values
        progress: If True, displays a progress bar of the download to stderr
        kwargs: keyword args of [`ReXNet`][holocron.models.ReXNet]

    Returns:
        classification model

    ::: holocron.models.ReXNet2_0x_Checkpoint
        options:
            heading_level: 4
            show_if_no_docstring: true
    """
    checkpoint = _handle_legacy_pretrained(
        pretrained,
        checkpoint,
        ReXNet2_0x_Checkpoint.DEFAULT.value,
    )
    return _rexnet(checkpoint, progress, 2, 1, **kwargs)


class ReXNet2_2x_Checkpoint(Enum):
    IMAGENETTE = _checkpoint(
        arch="rexnet2_2x",
        url="https://github.com/frgfm/Holocron/releases/download/v0.2.1/rexnet2_2x_224-b23b2847.pth",
        acc1=0.9544,
        acc5=0.9946,
        sha256="b23b28475329e413bfb491503460db8f47a838ec8dcdc5d13ade6f40ee5841a6",
        size=67217933,
        num_params=16694966,
        commit="d4a59999179b42fc0d3058ac6b76cc41f49dd56e",
        train_args=_imagenette_recipe("rexnet2_2x", batch_size=32),
    )
    DEFAULT = IMAGENETTE


def rexnet2_2x(
    pretrained: bool = False,
    checkpoint: Checkpoint | None = None,
    progress: bool = True,
    **kwargs: Any,
) -> ReXNet:
    """ReXNet-2.2x from
    ["ReXNet: Diminishing Representational Bottleneck on Convolutional Neural Network"](https://arxiv.org/pdf/2007.00992.pdf)

    Args:
        pretrained: If True, returns a model pre-trained on Imagenette
        checkpoint: If specified, the model's parameters will be set to the checkpoint's values
        progress: If True, displays a progress bar of the download to stderr
        kwargs: keyword args of [`ReXNet`][holocron.models.classification.rexnet.ReXNet]

    Returns:
        classification model

    ::: holocron.models.ReXNet2_2x_Checkpoint
        options:
            heading_level: 4
            show_if_no_docstring: true
    """
    checkpoint = _handle_legacy_pretrained(
        pretrained,
        checkpoint,
        ReXNet2_2x_Checkpoint.DEFAULT.value,
    )
    return _rexnet(checkpoint, progress, 2.2, 1, **kwargs)
