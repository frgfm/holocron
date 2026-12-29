# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import io
import json
import logging
import pickle  # noqa: S403
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeVar, cast
from urllib.parse import urlparse

import torch
from torch import nn
from torch.hub import get_dir, load_state_dict_from_url
from torchvision.transforms.functional import InterpolationMode

from holocron import models
from holocron.nn import BlurPool2d

from .checkpoints import Checkpoint, Dataset, Evaluation, LoadingMeta, Metric, PreProcessing, TrainingRecipe
from .presets import IMAGENET, IMAGENETTE

if TYPE_CHECKING:
    from huggingface_hub import DryRunFileInfo

__all__ = ["conv_sequence", "fuse_conv_bn", "load_pretrained_params", "model_from_hf_hub"]

M = TypeVar("M", bound=nn.Module)
logger = logging.getLogger(__name__)


def _forward_input(input_tensor: torch.Tensor | None, legacy_x: torch.Tensor | None) -> torch.Tensor:
    if input_tensor is not None:
        if legacy_x is not None:
            raise TypeError("Specify either input or x, not both")
        return input_tensor
    if legacy_x is None:
        raise TypeError("An input tensor is required")
    return legacy_x


def conv_sequence(
    in_channels: int,
    out_channels: int,
    act_layer: nn.Module | None = None,
    norm_layer: Callable[[int], nn.Module] | None = None,
    drop_layer: Callable[..., nn.Module] | None = None,
    conv_layer: Callable[..., nn.Module] | None = None,
    bn_channels: int | None = None,
    attention_layer: Callable[[int], nn.Module] | None = None,
    blurpool: bool = False,
    **kwargs: Any,
) -> list[nn.Module]:
    """Builds a sequence of convolutional layers.

    from torch import nn
    from holocron.models.utils import conv_sequence
    layers = conv_sequence(3, 32, nn.ReLU(), norm_layer=nn.BatchNorm2d, kernel_size=3, blurpool=True)

    Args:
        in_channels: number of channels of the input tensor
        out_channels: number of convolutional filters
        act_layer: the non linearity layer to apply
        norm_layer: the normalization layer
        drop_layer: the dropout-like layer for regularization
        conv_layer: if specified, replaces `torch.nn.Conv2d` as the convolutional layer
        bn_channels: if specified, replaces the normalization channels
        attention_layer: the self attention layer
        blurpool: whether blur pooling should be applied
        kwargs: the keyword arguments of the conv_layer

    Returns:
        a list of layers
    """
    if conv_layer is None:
        conv_layer = nn.Conv2d
    if bn_channels is None:
        bn_channels = out_channels

    conv_stride = kwargs.get("stride", 1)
    if blurpool and conv_stride > 1:
        kwargs["stride"] = 1

    # Avoid bias if there is batch normalization
    kwargs["bias"] = kwargs.get("bias", norm_layer is None)

    conv_seq = [conv_layer(in_channels, out_channels, **kwargs)]

    if callable(norm_layer):
        conv_seq.append(norm_layer(bn_channels))
    if callable(act_layer):
        conv_seq.append(act_layer)
    if blurpool and conv_stride > 1:
        conv_seq.append(BlurPool2d(bn_channels, stride=conv_stride))
    if callable(attention_layer):
        conv_seq.append(attention_layer(bn_channels))
    if callable(drop_layer):
        conv_seq.append(drop_layer(inplace=act_layer is None and attention_layer is None))

    return conv_seq


class _WeightsUnpickler(pickle.Unpickler):  # noqa: S301
    """Unpickler that only rebuilds tensors and ordered dictionaries (`torch.load` resolves the storages)."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unsupported global in a weights file: {module}.{name}")


_weights_pickle = ModuleType("_weights_pickle")
_weights_pickle.Unpickler = _WeightsUnpickler  # type: ignore[attr-defined]
_weights_pickle.load = lambda f, **kwargs: _WeightsUnpickler(f, **kwargs).load()  # type: ignore[attr-defined]


def _load_legacy_weights(path: str | Path) -> dict[str, torch.Tensor]:
    """Load weights saved in the format used before PyTorch 1.6, which PyTorch 2.16 rejects with `weights_only=True`.

    Returns:
        the state dict
    """
    # A buffer, unlike a file, makes torch skip its even older tar format, which is unsafe to extract
    buffer = io.BytesIO(Path(path).read_bytes())
    return torch.load(buffer, map_location="cpu", pickle_module=_weights_pickle, weights_only=False)


def load_pretrained_params(
    model: nn.Module,
    url: str | None = None,
    progress: bool = True,
    key_replacement: tuple[str, str] | None = None,
    key_filter: str | None = None,
) -> None:
    """Loads a checkpoint on a model given its URL.

    Args:
        model: PyTorch model
        url: the URL of the checkpoint to download
        progress: whether a progress br should be displayed when downloading the checkpoint
        key_replacement: a mapping to replace keys in the checkpoint before loading them
        key_filter: prefix of the checkpoint keys to be loaded
    """
    if url is None:
        logger.warning("Invalid model URL, using default initialization.")
    else:
        try:
            state_dict = load_state_dict_from_url(url, progress=progress, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError:
            state_dict = _load_legacy_weights(Path(get_dir()) / "checkpoints" / Path(urlparse(url).path).name)
        if isinstance(key_filter, str):
            state_dict = {k: v for k, v in state_dict.items() if k.startswith(key_filter)}
        if isinstance(key_replacement, tuple):
            state_dict = {k.replace(*key_replacement): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse convolution and batch normalization layers into a convolution with bias.

    from torch import nn
    from holocron.models.utils import fuse_conv_bn
    fuse_conv_bn(nn.Conv2d(3, 32, 3), nn.BatchNorm2d(32))

    Args:
        conv: the convolutional layer
        bn: the batch normalization layer

    Returns:
        the fused kernel and bias of the new convolution

    Raises:
        AssertionError: if the number of output channels is not the same for both `conv` and `bn`
    """
    if bn.num_features != conv.out_channels:
        raise AssertionError("expected same number of output channels for both `conv` and `bn`")
    kernel, bias = nn.utils.fusion.fuse_conv_bn_weights(
        conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias
    )
    return kernel.detach(), bias.detach()


def _check_eval(model: nn.Module) -> None:
    if model.training or any(m.training for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))):
        raise ValueError("call eval() before reparametrizing")


def _check_probabilities(actual: torch.Tensor, expected: torch.Tensor, atol: float, *, per_class: bool = False) -> None:
    if expected.shape[-1] == 1:
        actual, expected = actual.sigmoid(), expected.sigmoid()
    else:
        actual, expected = actual.softmax(-1), expected.softmax(-1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=atol)
    if not per_class and ((actual - expected).abs().sum(-1) > 2 * atol).any():
        raise AssertionError(f"Total variation exceeds {atol}")


def _can_fold(model: nn.Module) -> bool:
    # Custom normalization may depend on the input even in evaluation mode.
    if not isinstance(model, (models.MobileOne, models.RepVGG, models.RepViT)):
        return False
    for block in model.modules():
        if isinstance(block, _RepBranches):
            for branch in block:
                norm = branch[1] if isinstance(branch, nn.Sequential) and len(branch) == 2 else branch
                if not isinstance(norm, nn.BatchNorm2d) or not norm.affine or not norm.track_running_stats:
                    return False
    return True


class _RepBranches(nn.ModuleList):
    """Sum parallel convolutions and an optional normalized identity."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum(branch(x) for branch in self)

    @torch.no_grad()
    def reparametrize(self) -> nn.Conv2d:
        """Fold the branches into the largest convolution.

        Returns:
            Equivalent evaluation convolution.
        """
        main = max((b for b in self if isinstance(b, nn.Sequential)), key=lambda b: b[0].kernel_size)
        conv = nn.utils.fuse_conv_bn_eval(*main)
        center = conv.kernel_size[0] // 2
        for branch in self:
            if branch is main:
                continue
            if isinstance(branch, nn.Sequential):
                kernel, bias = fuse_conv_bn(*branch)
                view = conv.weight if kernel.shape == conv.weight.shape else conv.weight[..., 1:2, 1:2]
                view.add_(kernel)
                conv.bias.add_(bias)
            else:
                scale = branch.weight / (branch.running_var + branch.eps).sqrt()
                kernel = conv.weight[..., center, center]
                (kernel.diagonal() if conv.groups == 1 else kernel[:, 0]).add_(scale)
                conv.bias.add_(branch.bias - scale * branch.running_mean)
        return conv


def model_from_hf_hub(repo_id: str, **kwargs: Any) -> nn.Module:
    """Instantiate & load a pretrained model from HF hub.

    from holocron.models import model_from_hf_hub
    model = model_from_hf_hub("frgfm/rexnet1_0x")

    Args:
        repo_id: HuggingFace model hub repo
        kwargs: kwargs of `hf_hub_download`

    Returns:
        Model loaded with the checkpoint
    """
    # Imported on use: the hub client adds ~0.35 s to `import holocron`
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    # Pin the config and checkpoint to the same immutable revision.
    requested_revision = kwargs.pop("revision", None)
    info = cast(
        "DryRunFileInfo",
        hf_hub_download(repo_id, filename="config.json", revision=requested_revision, **{**kwargs, "dry_run": True}),
    )
    kwargs.pop("dry_run", None)

    # Get the config
    with Path(hf_hub_download(repo_id, filename="config.json", revision=info.commit_hash, **kwargs)).open("rb") as f:
        cfg = json.load(f)

    model = models.__dict__[cfg["arch"]](num_classes=len(cfg["classes"]), pretrained=False)
    # Patch the config
    if model.default_cfg is None:
        model.default_cfg = cfg
    elif isinstance(model.default_cfg, Checkpoint):
        model.default_cfg = _checkpoint_from_hub_config(cfg)
    else:
        model.default_cfg.update(cfg)

    # Load the checkpoint
    checkpoint_path = hf_hub_download(repo_id, filename="pytorch_model.bin", revision=info.commit_hash, **kwargs)
    try:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        state_dict = _load_legacy_weights(checkpoint_path)
    model.load_state_dict(state_dict)

    return model


def _configure_model(
    model: M,
    checkpoint: Checkpoint | None,
    **kwargs: Any,
) -> M:
    model.default_cfg = checkpoint  # type: ignore[assignment]
    # Load pretrained parameters
    if isinstance(checkpoint, Checkpoint):
        load_pretrained_params(model, checkpoint.meta.url, **kwargs)

    return model


def _checkpoint_from_hub_config(hub_config: dict[str, Any]) -> Checkpoint:
    return Checkpoint(
        evaluation=Evaluation(
            dataset=Dataset.IMAGENETTE,
            results={},
        ),
        meta=LoadingMeta(
            url="N/A", sha256="N/A", size=0, num_params=0, arch=hub_config["arch"], categories=hub_config["classes"]
        ),
        pre_processing=PreProcessing(
            input_shape=hub_config["input_shape"], mean=hub_config["mean"], std=hub_config["std"]
        ),
        recipe=TrainingRecipe(commit=None, script="references/classification/train.py", args=None),
    )


_IMAGENETTE_VAL_RESIZE = 232


def _imagenette_recipe(arch: str, batch_size: int = 64) -> str:
    """Return the fixed Imagenette training arguments for published v0.2.1 checkpoints.

    Returns:
        Historical command-line arguments, including accumulation for batches of 32.
    """
    batch_args = f"{batch_size} --grad-acc 2" if batch_size == 32 else str(batch_size)
    return (
        f"./imagenette2-320/ --arch {arch} --batch-size {batch_args} --mixup-alpha 0.2 --amp"
        " --device 0 --epochs 100 --lr 1e-3 --label-smoothing 0.1 --random-erase 0.1 --train-crop-size 176"
        f" --val-resize-size {_IMAGENETTE_VAL_RESIZE} --opt adamw --weight-decay 5e-2"
    )


def _checkpoint(
    arch: str,
    url: str,
    acc1: float,
    acc5: float | None,
    sha256: str,
    size: int,
    num_params: int,
    commit: str | None = None,
    train_args: str | None = None,
    dataset: Dataset = Dataset.IMAGENETTE,
) -> Checkpoint:
    preset = IMAGENETTE if dataset == Dataset.IMAGENETTE else IMAGENET
    results = {Metric.TOP1_ACC: acc1}
    if acc5 is not None:
        results[Metric.TOP5_ACC] = acc5
    return Checkpoint(
        evaluation=Evaluation(dataset, results),
        meta=LoadingMeta(
            url=url, sha256=sha256, size=size, num_params=num_params, arch=arch, categories=preset.classes
        ),
        # ImageNet-1K uses bicubic resizing and a crop fraction of 0.875.
        pre_processing=PreProcessing((3, 224, 224), preset.mean, preset.std, resize_size=_IMAGENETTE_VAL_RESIZE)
        if dataset == Dataset.IMAGENETTE
        else PreProcessing((3, 224, 224), preset.mean, preset.std, InterpolationMode.BICUBIC, resize_size=256),
        recipe=TrainingRecipe(commit, "references/classification/train.py" if train_args else None, train_args),
    )
