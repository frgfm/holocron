# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import math
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor, nn
from torchvision.transforms.functional import to_pil_image
from tqdm.auto import tqdm

from ..nn import ClassBalancedWrapper, MutualChannelLoss
from .core import Trainer

__all__ = ["BinaryClassificationTrainer", "ClassificationTrainer"]


class ClassificationTrainer(Trainer):
    """Image classification trainer class.

    Args:
        model: model to train
        train_loader: training loader
        val_loader: validation loader
        criterion: loss criterion
        optimizer: parameter optimizer
        gpu: index of the GPU to use
        output_file: path where checkpoints will be saved
        amp: whether to use automatic mixed precision
        skip_nan_loss: whether the optimizer step should be skipped when the loss is NaN
        nan_tolerance: number of consecutive batches with NaN loss before stopping the training
        gradient_acc: number of batches to accumulate the gradient of before performing the update step
        gradient_clip: the gradient clip value
        on_epoch_end: callback triggered at the end of an epoch
    """

    is_binary: bool = False

    @contextmanager
    def _evaluation(self, reduction: str | None = None) -> Generator[tuple[nn.Module, str]]:
        self.model.eval()
        loss = self.criterion
        criterion = loss.criterion if isinstance(loss, ClassBalancedWrapper) else loss
        mode = getattr(criterion, "reduction", "mean")
        if reduction is not None and not hasattr(criterion, "reduction"):
            raise ValueError("plot_top_losses requires a criterion with a reduction attribute")
        if reduction is None and isinstance(criterion, (nn.CrossEntropyLoss, nn.NLLLoss)):
            # Sum directly even when a batch has zero total class weight.
            reduction = "sum"
        active = [m for m in loss.modules() if m.training] if isinstance(loss, nn.Module) else []
        try:
            for module in active:
                module.training = False
            if reduction is not None:
                criterion.reduction = reduction
            yield criterion, mode
        finally:
            for module in active:
                module.training = True
            if reduction is not None:
                criterion.reduction = mode

    @torch.inference_mode()
    def evaluate(self) -> dict[str, float]:
        """Evaluate the model on the validation set

        Returns:
            evaluation metrics (validation loss, top1 accuracy, top5 accuracy)

        Raises:
            ValueError: if the loss is non-finite, all labels are ignored or the mean has zero total weight.
        """
        stats = torch.zeros(5, device=self.device)
        total, normalizer, count, top1, top5 = stats.unbind()
        with self._evaluation() as (criterion, reduction):
            # For class logits, mutual-channel diversity is one per valid example.
            weight = (
                criterion.weight
                if reduction != "sum" and isinstance(criterion, (nn.CrossEntropyLoss, nn.NLLLoss, MutualChannelLoss))
                else None
            )
            mean = getattr(criterion, "reduction", "mean") == "mean"
            for x, target in self.val_loader:
                x, target = self.to_cuda(x, target)
                loss, out = self._get_loss(x, target, return_logits=True)  # ty: ignore[invalid-argument-type]
                if self.is_binary:
                    top1 += ((target.view_as(out) >= 0.5) == (out >= 0)).sum()
                    n = scale = target.numel()
                else:
                    if isinstance(criterion, MutualChannelLoss):
                        out = out.unflatten(1, (-1, criterion.xi)).amax(2)
                    soft = target.ndim == out.ndim
                    labels = target.argmax(1) if soft else target
                    valid = (
                        torch.ones_like(labels, dtype=torch.bool)
                        if soft
                        else labels != getattr(criterion, "ignore_index", -100)
                    )
                    n = scale = valid.sum()
                    if weight is not None and not soft:
                        scale = weight[labels.masked_fill(~valid, 0)].masked_fill(~valid, 0).sum()
                    pred = out.topk(5, dim=1).indices if out.shape[1] >= 5 else out.argmax(1, keepdim=True)
                    correct = pred.eq(labels[:, None]) & valid[:, None]
                    top1 += correct[:, 0].sum()
                    if out.shape[1] >= 5:
                        top5 += correct.any(1).sum()
                count += n
                normalizer += scale
                total += loss.float() * scale if mean else loss.sum()

        # Transfer all totals once, including the final partial batch.
        loss_sum, denominator, samples, first, fifth = stats.tolist()
        if not math.isfinite(loss_sum):
            raise ValueError("non-finite validation loss")
        if not samples or not denominator:
            raise ValueError("validation requires valid labels and a nonzero denominator for the mean")
        val_loss = loss_sum if reduction == "sum" else loss_sum / denominator
        if self.is_binary:
            return {"val_loss": val_loss, "acc": first / samples}
        return {"val_loss": val_loss, "acc1": first / samples, "acc5": fifth / samples}

    @staticmethod
    def _eval_metrics_str(eval_metrics: dict[str, float]) -> str:
        return (
            f"Validation loss: {eval_metrics['val_loss']:.4} "
            f"(Acc@1: {eval_metrics['acc1']:.2%}, Acc@5: {eval_metrics['acc5']:.2%})"
        )

    @torch.inference_mode()
    def plot_top_losses(
        self,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        classes: Sequence[str] | None = None,
        num_samples: int = 12,
        **kwargs: Any,
    ) -> None:
        """Plot the top losses for a criterion that supports `reduction="none"`.

        Args:
            mean: mean of the dataset
            std: standard deviation of the dataset
            classes: list of classes
            num_samples: number of samples to plot
            **kwargs: keyword args of [`matplotlib.pyplot.show`][matplotlib.pyplot.show]

        Raises:
            AssertionError: if the argument 'classes' is not specified for multi-class classification
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415

        if not self.is_binary and classes is None:
            raise AssertionError("arg 'classes' must be specified for multi-class classification")

        # Rank scalar losses on the host. Copy only new winners and keep at most num_samples.
        best = [torch.empty(0)] * 4
        with self._evaluation("none") as (criterion, _):
            for x, target in tqdm(self.train_loader):
                x, target = self.to_cuda(x, target)
                loss, logits = self._get_loss(x, target, return_logits=True)  # ty: ignore[invalid-argument-type]
                loss = loss.reshape(len(x))
                if isinstance(criterion, MutualChannelLoss):
                    logits = logits.unflatten(1, (-1, criterion.xi)).amax(2)
                if not self.is_binary and target.ndim == logits.ndim:
                    target = target.argmax(1)
                elif not self.is_binary:
                    loss = loss.masked_fill(target == getattr(criterion, "ignore_index", -100), -torch.inf)
                batch = loss.float().cpu(), x, logits, target.flatten()
                scores = torch.cat((best[0], batch[0]))
                ids = scores.topk(min(num_samples, len(scores))).indices
                ids = ids[scores[ids] != -torch.inf]
                previous = len(best[0])
                keep, add = ids[ids < previous], ids[ids >= previous] - previous
                if len(add):
                    best = [
                        torch.cat((old[keep], new[add].cpu())) if previous else new[add].cpu()
                        for old, new in zip(best, batch, strict=True)
                    ]

        losses, images, logits, targets = best
        if not len(losses):
            return
        if self.is_binary:
            probs = logits.flatten().sigmoid()
        else:
            probs, preds = logits.float().softmax(1).max(1)
        _, axes = plt.subplots(math.ceil(len(losses) / 4), 4, figsize=(20, 5), squeeze=False)
        scale, shift = torch.tensor(std)[:, None, None], torch.tensor(mean)[:, None, None]
        for ax, i in zip(axes.flat, losses.argsort(descending=True).tolist(), strict=False):
            ax.imshow(to_pil_image(images[i] * scale + shift))
            if self.is_binary:
                ax.set_title(f"{losses[i]:.3} / {probs[i]:.2} / {float(targets[i]):.2}")
            else:
                ax.set_title(f"{losses[i]:.3} / {classes[preds[i]]} ({probs[i]:.1%}) / {classes[targets[i]]}")
            ax.axis("off")
        plt.show(**kwargs)


class BinaryClassificationTrainer(ClassificationTrainer):
    """Image binary classification trainer class.

    Args:
        model: model to train
        train_loader: training loader
        val_loader: validation loader
        criterion: loss criterion
        optimizer: parameter optimizer
        gpu: index of the GPU to use
        output_file: path where checkpoints will be saved
        amp: whether to use automatic mixed precision
    """

    is_binary: bool = True

    def _get_loss(
        self, x: torch.Tensor, target: torch.Tensor, return_logits: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        with torch.amp.autocast(self.device.type, enabled=self.amp):
            out = self.model(x)
            loss = self.criterion(out, target.to(dtype=x.dtype).view_as(out))
        return (loss, out) if return_logits else loss

    @staticmethod
    def _eval_metrics_str(eval_metrics: dict[str, float]) -> str:
        return f"Validation loss: {eval_metrics['val_loss']:.4} (Acc: {eval_metrics['acc']:.2%})"
