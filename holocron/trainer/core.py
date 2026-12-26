# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import math
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from copy import copy, deepcopy
from itertools import islice
from pathlib import Path
from shutil import copymode
from tempfile import TemporaryDirectory
from typing import Any, cast, overload

import torch
from torch import Tensor, nn
from torch.amp.grad_scaler import GradScaler
from torch.nn.modules.batchnorm import _BatchNorm  # noqa: PLC2701
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler, MultiplicativeLR, OneCycleLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from holocron.optim import AdamWScheduleFree, Lion, Lookahead, Muon, MuSGD

from .utils import freeze_bn, freeze_model, resolve_device, split_normalization_params

ParamSeq = Sequence[torch.nn.Parameter]

__all__ = ["Trainer"]


class Trainer:
    """Baseline trainer class.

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
        device: CPU, CUDA, MPS, or auto; cannot be combined with gpu
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        gpu: int | None = None,
        output_file: str = "./checkpoint.pth",
        amp: bool = False,
        skip_nan_loss: bool = False,
        nan_tolerance: int = 5,
        gradient_acc: int = 1,
        gradient_clip: float | None = None,
        on_epoch_end: Callable[[dict[str, float]], Any] | None = None,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.amp = amp
        self.scaler: GradScaler
        self.on_epoch_end = on_epoch_end
        self.skip_nan_loss = skip_nan_loss
        self.nan_tolerance = nan_tolerance
        self.gradient_acc = gradient_acc
        self.grad_clip = gradient_clip

        # Output file
        self.output_file = output_file

        # Initialize
        self.step = 0
        self.start_epoch = 0
        self.epoch = 0
        self._grad_count = 0
        self.min_loss = math.inf
        self.gpu = gpu
        self._params: tuple[ParamSeq, ParamSeq] = ([], [])
        self.lr_recorder: list[float] = []
        self.loss_recorder: list[float] = []
        # Device moves can replace parameters. Save group options by name, never optimizer state.
        base = self._base_optimizer
        self._overrides = []
        if isinstance(base, (Muon, MuSGD, Lion, AdamWScheduleFree)):
            names = {p: n for n, p in model.named_parameters()}
            keys = base.defaults.keys() - {"lr", "step", "lr_max", "weight_sum", "train_mode"}
            self._overrides = [
                ({names[p] for p in g["params"] if p in names}, options)
                for g in base.param_groups
                if (options := {k: g[k] for k in keys & g.keys() if g[k] != base.defaults[k]})
            ]
        if device is None:
            self.set_device(gpu)
        else:
            self.set_device(gpu, device=device)
        self._reset_opt(self.optimizer.defaults["lr"])

    @property
    def _base_optimizer(self) -> torch.optim.Optimizer:
        return self.optimizer.base_optimizer if isinstance(self.optimizer, Lookahead) else self.optimizer

    def set_device(self, gpu: int | None = None, *, device: str | torch.device | None = None) -> None:
        """Move the model and criterion to CPU, CUDA, or MPS.

        Args:
            gpu: index of the target GPU device
            device: explicit device or auto; legacy gpu=None selects CPU

        Raises:
            ValueError: if both gpu and device are specified
        """
        if gpu is not None and device is not None:
            raise ValueError("Specify either gpu or device, not both")
        self.device = resolve_device(gpu if device is None else device)
        self.gpu = self.device.index if self.device.type == "cuda" else None
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.model = self.model.to(self.device)
        if isinstance(self.criterion, nn.Module):
            self.criterion = self.criterion.to(self.device)

    def save(self, output_file: str) -> None:
        """Save a trainer checkpoint atomically

        Args:
            output_file: destination file path
        """
        path = Path(output_file).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            candidate = Path(directory) / path.name
            torch.save(
                {
                    "epoch": self.epoch,
                    "step": self.step,
                    "min_loss": self.min_loss,
                    "model": self.model.state_dict(),
                },
                candidate,
            )
            if path.exists():
                copymode(path, candidate)
            candidate.replace(path)

    def load(self, state: dict[str, Any]) -> None:
        """Resume from a trainer state

        Args:
            state: checkpoint dictionary
        """
        self.start_epoch = state["epoch"]
        self.epoch = self.start_epoch
        self.step = state["step"]
        self.min_loss = state["min_loss"]
        self.model.load_state_dict(state["model"])

    def _fit_epoch(self) -> None:
        """Fit a single epoch

        Raises:
            ValueError: if the loss value is NaN or inf
        """
        freeze_bn(self.model.train())

        nan_cnt = 0

        pb = tqdm(self.train_loader, desc="Training", leave=False)
        for x, target in pb:
            x, target = self.to_cuda(x, target)

            # Forward
            batch_loss: Tensor = self._get_loss(x, target)  # type: ignore[assignment]

            # Backprop
            if not self.skip_nan_loss or torch.isfinite(batch_loss):
                nan_cnt = 0
                if self._backprop_step(batch_loss) and self.scheduler is not None:
                    self.scheduler.step()
            else:
                nan_cnt += 1
                if nan_cnt > self.nan_tolerance:
                    raise ValueError(f"loss value has been NaN or inf for more than {self.nan_tolerance} steps.")
            pb.set_postfix_str(f"Training loss: {batch_loss.item():.4}", refresh=False)

            self.step += 1
        if self._optimizer_step() and self.scheduler is not None:
            self.scheduler.step()
        self.epoch += 1

    @overload
    def to_cuda(self, x: Tensor, target: Tensor) -> tuple[Tensor, Tensor]: ...

    @overload
    def to_cuda(self, x: Tensor, target: list[dict[str, Tensor]]) -> tuple[Tensor, list[dict[str, Tensor]]]: ...

    def to_cuda(
        self, x: Tensor, target: Tensor | list[dict[str, Tensor]]
    ) -> tuple[Tensor, Tensor | list[dict[str, Tensor]]]:
        """Compatibility alias for moving input and target to the selected device.

        Args:
            x: input tensor
            target: target tensor or list of target dictionaries

        Returns:
            tuple of input and target tensors

        """
        return self.to_device(x, target)

    @overload
    def to_device(self, x: Tensor, target: Tensor) -> tuple[Tensor, Tensor]: ...

    @overload
    def to_device(self, x: Tensor, target: list[dict[str, Tensor]]) -> tuple[Tensor, list[dict[str, Tensor]]]: ...

    def to_device(
        self, x: Tensor, target: Tensor | list[dict[str, Tensor]]
    ) -> tuple[Tensor, Tensor | list[dict[str, Tensor]]]:
        """Move input and target tensors to the selected device.

        Args:
            x: input tensor
            target: class, pixel, or detection targets

        Returns:
            Inputs and targets on the trainer device.
        """
        x = x.to(self.device, non_blocking=self.device.type == "cuda")
        if isinstance(target, Tensor):
            target = target.to(self.device, non_blocking=self.device.type == "cuda")
        else:
            target = [
                {k: v.to(self.device, non_blocking=self.device.type == "cuda") for k, v in t.items()} for t in target
            ]
        return x, target

    def _backprop_step(self, loss: Tensor, force: bool = False) -> bool:
        self._grad_count += 1
        if self.amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        if self._grad_count < self.gradient_acc and not force:
            return False
        return self._optimizer_step()

    def _optimizer_step(self) -> bool:
        if self._grad_count == 0:
            return False

        if self.amp:
            self.scaler.unscale_(self.optimizer)
        if self._grad_count > 1:
            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad.div_(self._grad_count)
        if isinstance(self.grad_clip, float):
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

        if self.amp:
            scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            stepped = self.scaler.get_scale() >= scale
        else:
            self.optimizer.step()
            stepped = True
        self.optimizer.zero_grad(set_to_none=True)
        self._grad_count = 0
        return stepped

    def _get_loss(self, x: Tensor, target: Tensor, return_logits: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        # AMP
        if self.amp:
            with torch.amp.autocast(self.device.type):
                # Forward
                out = self.model(x)
                # Loss computation
                loss = cast(Tensor, self.criterion(out, target))
                if return_logits:
                    return loss, out
                return loss

        # Forward
        out = self.model(x)
        loss = cast(Tensor, self.criterion(out, target))
        if return_logits:
            return loss, out
        return loss

    def _set_params(self, norm_weight_decay: float | None = None) -> None:
        if not any(p.requires_grad for p in self.model.parameters()):
            raise AssertionError("All parameters are frozen")

        if norm_weight_decay is None:
            self._params = [p for p in self.model.parameters() if p.requires_grad], []
        else:
            self._params = split_normalization_params(self.model)

    def _reset_opt(self, lr: float, norm_weight_decay: float | None = None) -> None:
        """Reset the target params of the optimizer"""
        optimizer = self._base_optimizer
        optimizer.defaults["lr"] = lr
        optimizer.state = defaultdict(dict)
        optimizer.param_groups = []
        self._set_params(norm_weight_decay)
        named = dict(self.model.named_parameters()) if self._overrides else {}
        groups = [({named[n] for n in names if n in named}, options) for names, options in self._overrides]
        for params, wd in zip(self._params, (norm_weight_decay, None), strict=True):
            decay = {} if wd is None else {"weight_decay": wd}
            for members, options in groups:
                if selected := [p for p in params if p in members]:
                    optimizer.add_param_group({"params": selected, **options, **decay})
                    params = [p for p in params if p not in members]
            if params:
                optimizer.add_param_group({"params": params, **decay})
        if isinstance(optimizer, AdamWScheduleFree):
            optimizer.train()
        if isinstance(self.optimizer, Lookahead):
            self.optimizer.reset()
        self.optimizer.zero_grad(set_to_none=True)
        self._grad_count = 0

    @torch.inference_mode()
    def evaluate(self):  # type: ignore[no-untyped-def]  # noqa: D102, ANN201
        raise NotImplementedError

    @staticmethod
    def _eval_metrics_str(eval_metrics) -> str:  # type: ignore[no-untyped-def]  # noqa: ANN001
        raise NotImplementedError

    def _reset_scheduler(self, lr: float, num_epochs: int, sched_type: str = "onecycle", **kwargs: Any) -> None:
        self.scheduler: LRScheduler | None
        if isinstance(self._base_optimizer, AdamWScheduleFree):
            self.scheduler = None
            return
        num_steps = num_epochs * math.ceil(len(self.train_loader) / self.gradient_acc)
        if sched_type == "onecycle":
            if "pct_start" in kwargs and num_steps * kwargs["pct_start"] == 1:
                raise ValueError("OneCycle cannot use exactly one warmup update; change epochs or use cosine")
            self.scheduler = OneCycleLR(self.optimizer, lr, num_steps, **kwargs)
        elif sched_type == "cosine":
            self.scheduler = CosineAnnealingLR(self.optimizer, num_steps, **kwargs)
        else:
            raise ValueError(f"The following scheduler type is not supported: {sched_type}")

    @torch.no_grad()
    def _refresh_bn(self, steps: int) -> None:
        # Refresh only unfrozen statistics, without dropout, losses or optimizer steps.
        layers = [m for m in self.model.modules() if isinstance(m, _BatchNorm) and m.training and m.track_running_stats]
        if not layers:
            return
        self.model.eval()
        for layer in layers:
            layer.train()
        with torch.amp.autocast(self.device.type, enabled=self.amp):
            for x, target in islice(self.train_loader, steps):
                self.model(self.to_cuda(x, target)[0])

    def fit_n_epochs(
        self,
        num_epochs: int,
        lr: float,
        freeze_until: str | None = None,
        sched_type: str = "onecycle",
        norm_weight_decay: float | None = None,
        *,
        bn_update_steps: int = 50,
        **kwargs: Any,
    ) -> None:
        """Train the model for a given number of epochs.

        Args:
            num_epochs: number of epochs to train
            lr: learning rate to be used by the scheduler
            freeze_until: last layer to freeze
            sched_type: scheduler to use, ignored by schedule-free AdamW
            norm_weight_decay: weight decay to apply to normalization parameters
            bn_update_steps: maximum training batches to refresh BatchNorm at schedule-free evaluation weights
            **kwargs: keyword args passed to the [`LRScheduler`][torch.optim.lr_scheduler.LRScheduler]

        Raises:
            ValueError: if the BatchNorm refresh limit is negative
        """
        if bn_update_steps < 0:
            raise ValueError("bn_update_steps must be non-negative")
        freeze_model(self.model.train(), freeze_until)
        # Update param groups & LR
        self._reset_opt(lr, norm_weight_decay)
        # Scheduler
        self._reset_scheduler(lr, num_epochs, sched_type, **kwargs)

        if self.amp:
            self.scaler = GradScaler(self.device.type, enabled=self.device.type != "cpu")

        optimizer = self._base_optimizer
        for _ in tqdm(range(num_epochs), desc="Epochs"):
            if isinstance(optimizer, AdamWScheduleFree):
                optimizer.train()
            self._fit_epoch()
            if isinstance(optimizer, AdamWScheduleFree):
                optimizer.eval()
                if bn_update_steps:
                    self._refresh_bn(bn_update_steps)
            eval_metrics = self.evaluate()

            tqdm.write(f"Epoch {self.epoch}/{self.start_epoch + num_epochs} - {self._eval_metrics_str(eval_metrics)}")

            if eval_metrics["val_loss"] < self.min_loss:
                print(  # noqa: T201
                    f"Validation loss decreased {self.min_loss:.4} --> {eval_metrics['val_loss']:.4}: saving state..."
                )
                self.min_loss = eval_metrics["val_loss"]
                self.save(self.output_file)

            if self.on_epoch_end is not None:
                self.on_epoch_end(eval_metrics)

    @contextmanager
    def _preserve_training_state(self) -> Generator[None, None, None]:
        model_state = deepcopy(self.model.state_dict())
        parameters = [(p, p.requires_grad, p.grad) for p in self.model.parameters()]
        modes = [(module, module.training) for module in self.model.modules()]
        # _reset_opt replaces these containers; retain their original objects.
        original = self.optimizer
        optimizer = self._base_optimizer
        state, groups, defaults = optimizer.state, optimizer.param_groups, optimizer.defaults.copy()
        params, grad_count = self._params, self._grad_count
        scaler = getattr(self, "scaler", None)
        devices = [] if self.device.type == "cpu" else [self.device.index or 0]
        with torch.random.fork_rng(devices=devices, device_type=self.device.type):
            try:
                if isinstance(original, Lookahead):
                    # The diagnostic reset will replace this copy's slow weights and counter.
                    self.optimizer = copy(original)
                yield
            finally:
                self.model.load_state_dict(model_state)
                self.optimizer = original
                optimizer.state, optimizer.param_groups = state, groups
                optimizer.defaults.clear()
                optimizer.defaults.update(defaults)
                self._params, self._grad_count = params, grad_count
                for parameter, requires_grad, gradient in parameters:
                    parameter.requires_grad_(requires_grad)
                    parameter.grad = gradient
                for module, training in modes:
                    module.training = training
                if scaler is None:
                    self.__dict__.pop("scaler", None)
                else:
                    self.scaler = scaler

    def find_lr(
        self,
        freeze_until: str | None = None,
        start_lr: float = 1e-7,
        end_lr: float = 1,
        norm_weight_decay: float | None = None,
        num_it: int = 100,
    ) -> None:
        """Gridsearch the optimal learning rate for the training as described in
        ["Cyclical Learning Rates for Training Neural Networks"](https://arxiv.org/pdf/1506.01186.pdf).

        Restore model and optimizer state after the sweep, including on failure.
        Keep the recorded learning rates and losses for plot_recorder().

        Args:
           freeze_until: last layer to freeze
           start_lr: initial learning rate
           end_lr: final learning rate
           norm_weight_decay: weight decay to apply to normalization parameters
           num_it: number of microbatches represented by the sweep; AMP overflow retries may consume more

        Raises:
            ValueError: if the number of iterations is greater than the number of available batches
            RuntimeError: if AMP overflows exhaust the available batches before the sweep completes
        """  # noqa: DOC502
        if num_it > len(self.train_loader):
            raise ValueError("the value of `num_it` needs to be lower than the number of available batches")

        with self._preserve_training_state():
            self._find_lr(freeze_until, start_lr, end_lr, norm_weight_decay, num_it)

    def _find_lr(
        self,
        freeze_until: str | None,
        start_lr: float,
        end_lr: float,
        norm_weight_decay: float | None,
        num_it: int,
    ) -> None:
        freeze_model(self.model.train(), freeze_until)
        # Update param groups & LR
        self._reset_opt(start_lr, norm_weight_decay)
        if isinstance(self._base_optimizer, AdamWScheduleFree):
            # The sweep supplies the actual step size, including the first update.
            for group in self.optimizer.param_groups:
                group["warmup_steps"] = 0
        num_steps = math.ceil(num_it / self.gradient_acc)
        gamma = (end_lr / start_lr) ** (1 / (num_steps - 1)) if num_steps > 1 else 1
        scheduler = MultiplicativeLR(self.optimizer, lambda step: gamma)

        self.lr_recorder = []
        self.loss_recorder = []

        if self.amp:
            self.scaler = GradScaler(self.device.type, enabled=self.device.type != "cpu")

        batch_iter = iter(self.train_loader)
        final_step_batches = num_it - self.gradient_acc * (num_steps - 1)
        for step_idx in tqdm(range(num_steps), total=num_steps, desc="Learning rates"):
            step_batches = final_step_batches if step_idx == num_steps - 1 else self.gradient_acc
            stepped = False
            while not stepped:
                accumulated_loss = 0.0
                for batch_idx in range(step_batches):
                    try:
                        x, target = next(batch_iter)
                    except StopIteration as exc:
                        raise RuntimeError("LR finder ran out of batches while recovering from AMP overflow") from exc
                    x, target = self.to_cuda(x, target)

                    # Forward
                    batch_loss: Tensor = self._get_loss(x, target)  # type: ignore[assignment]
                    if torch.isnan(batch_loss) or torch.isinf(batch_loss):
                        if len(self.loss_recorder) == 0:
                            raise ValueError("loss value is NaN or inf.")
                        return

                    accumulated_loss += batch_loss.item()
                    stepped = self._backprop_step(batch_loss, force=batch_idx == step_batches - 1)

                if stepped:
                    self.lr_recorder.append(float(self.optimizer.param_groups[0]["lr"]))
                    self.loss_recorder.append(accumulated_loss / step_batches)
                    scheduler.step()

    def plot_recorder(self, beta: float = 0.95, **kwargs: Any) -> None:
        """Display the results of the LR grid search

        Args:
            beta: smoothing factor
            **kwargs: keyword args of [`matplotlib.pyplot.show`][matplotlib.pyplot.show]

        Raises:
            AssertionError: if the number of learning rate recorder and loss recorder are not the same or if the number of learning rate recorder is 0
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415

        if len(self.lr_recorder) != len(self.loss_recorder) or len(self.lr_recorder) == 0:
            raise AssertionError("Please run the `lr_find` method first")

        # Exp moving average of loss
        smoothed_losses = []
        avg_loss = 0.0
        for idx, loss in enumerate(self.loss_recorder):
            avg_loss = beta * avg_loss + (1 - beta) * loss
            smoothed_losses.append(avg_loss / (1 - beta ** (idx + 1)))

        plt.plot(self.lr_recorder, smoothed_losses)
        plt.xscale("log")
        plt.xlabel("Learning Rate")
        plt.ylabel("Training loss")
        plt.grid(True, linestyle="--", axis="x")
        plt.show(**kwargs)

    def check_setup(
        self,
        freeze_until: str | None = None,
        lr: float = 3e-4,
        norm_weight_decay: float | None = None,
        num_it: int = 100,
        **kwargs: Any,
    ) -> None:
        """Check whether you can overfit one batch

        Args:
            freeze_until: last layer to freeze
            lr: learning rate to be used for training
            norm_weight_decay: weight decay to apply to normalization parameters
            num_it: number of iterations to perform
            **kwargs: keyword args of [`matplotlib.pyplot.show`][matplotlib.pyplot.show]

        Raises:
            ValueError: if the loss value is NaN or inf
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415

        freeze_model(self.model.train(), freeze_until)
        # Update param groups & LR
        self._reset_opt(lr, norm_weight_decay)

        x, target = next(iter(self.train_loader))
        x, target = self.to_cuda(x, target)

        losses = []

        if self.amp:
            self.scaler = GradScaler(self.device.type, enabled=self.device.type != "cpu")

        for idx in range(num_it):
            # Forward
            batch_loss: Tensor = self._get_loss(x, target)  # type: ignore[assignment]
            if torch.isnan(batch_loss) or torch.isinf(batch_loss):
                raise ValueError("loss value is NaN or inf.")

            # Backprop
            self._backprop_step(batch_loss, force=idx + 1 == num_it)

            losses.append(batch_loss.item())

        plt.plot(range(len(losses)), losses)
        plt.xlabel("Optimization steps")
        plt.ylabel("Training loss")
        plt.grid(True, linestyle="--", axis="x")
        plt.show(**kwargs)
