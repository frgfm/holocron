# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Common setup for the reference training scripts."""

import datetime as dt
import os
import time
from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from typing import Any

import torch
from torch import nn
from torch.optim import SGD, AdamW, Optimizer, RAdam
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler

from holocron.optim import AdaBelief, AdamP, AdamWScheduleFree, Adan, AdEMAMix, Lion, Muon, MuSGD
from holocron.trainer import Trainer
from holocron.trainer.utils import resolve_device

OPTIMIZERS = {
    "sgd": SGD,
    "radam": RAdam,
    "adamw": AdamW,
    "adamp": AdamP,
    "adabelief": AdaBelief,
    "ademamix": AdEMAMix,
    "adan": Adan,
    "lion": Lion,
    "muon": Muon,
    "musgd": MuSGD,
    "schedulefree": AdamWScheduleFree,
}


def load_checkpoint(trainer: Trainer, path: str) -> None:
    """Load the requested reference checkpoint before a task-specific action."""
    if path:
        print(f"Resuming {path}")
        trainer.load(torch.load(path, map_location="cpu", weights_only=True))


def run_training(
    trainer: Trainer,
    args: Namespace,
    *,
    project: str,
    config: dict[str, Any],
    setup_iterations: int | None = None,
    **scheduler_kwargs: Any,
) -> None:
    """Run the common reference action and finish optional experiment tracking."""
    if args.test_only:
        print("Running evaluation")
        print(trainer._eval_metrics_str(trainer.evaluate()))
        return
    if args.find_lr:
        print("Looking for optimal LR")
        trainer.find_lr(
            args.freeze_until,
            start_lr=getattr(args, "find_lr_start", 1e-7),
            end_lr=getattr(args, "find_lr_end", 1),
            norm_weight_decay=args.norm_wd,
            num_it=min(len(trainer.train_loader), 100),
        )
        trainer.plot_recorder()
        return
    if args.check_setup:
        print("Checking batch overfitting")
        trainer.check_setup(
            args.freeze_until,
            args.lr,
            norm_weight_decay=args.norm_wd,
            num_it=min(len(trainer.train_loader), 100) if setup_iterations is None else setup_iterations,
        )
        return

    if getattr(args, "opt", None) == "schedulefree":
        scheduler_kwargs["bn_update_steps"] = args.bn_update_steps
        config.update(scheduler=None, warmup_steps=args.warmup_steps, bn_update_steps=args.bn_update_steps)
    run = None
    if args.wb:
        import wandb  # noqa: PLC0415

        timestamp = dt.datetime.now(tz=dt.UTC).strftime("%Y%m%d-%H%M%S")
        name = f"{args.arch}-{timestamp}" if args.name is None else args.name
        run = wandb.init(name=name, project=project, config=config)
        callback = getattr(trainer, "on_epoch_end", None)

        def log_epoch(metrics):
            if callback is not None:
                callback(metrics)
            wandb.log(metrics)

        trainer.on_epoch_end = log_epoch

    print("Start training")
    start_time = time.time()
    exit_code = 1
    try:
        trainer.fit_n_epochs(
            args.epochs, args.lr, args.freeze_until, args.sched, norm_weight_decay=args.norm_wd, **scheduler_kwargs
        )
        print(f"Training time {dt.timedelta(seconds=int(time.time() - start_time))}")
        exit_code = 0
    finally:
        if run is not None:
            trainer.on_epoch_end = callback
            run.finish(exit_code=exit_code)


def create_optimizer(model: nn.Module, args: Namespace) -> Optimizer:
    """Create the reference optimizer with the task's learning rate and weight decay.

    Returns:
        Optimizer with the model's parameter groups.

    Raises:
        ValueError: If the optimizer or its requested options are unsupported.
    """
    if args.opt not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {args.opt}")
    if args.opt != "schedulefree" and getattr(args, "warmup_steps", 0):
        raise ValueError("--warmup-steps requires --opt schedulefree")
    options = {}
    if args.opt in {"sgd", "musgd"}:
        options["momentum"] = getattr(args, "momentum", 0.9)
    elif args.opt in {"radam", "adamp", "adabelief", "ademamix"}:
        options.update(betas=(0.95, 0.99, 0.9999) if args.opt == "ademamix" else (0.95, 0.99), eps=1e-6)
    elif args.opt == "schedulefree":
        options["warmup_steps"] = getattr(args, "warmup_steps", 0)
    if getattr(args, "opt_fused", False):
        if args.opt not in {"adamp", "adamw", "sgd"}:
            raise ValueError(f"--opt-fused is unavailable for {args.opt}")
        options["mps_fused" if args.opt == "adamp" else "fused"] = True
    if args.opt == "muon":
        # Record frozen layers too. The trainer filters each group after (un)freezing.
        weights = [p for p in model.parameters() if p.ndim >= 2]
        heads = {"head", "heads", "classifier", "aux_classifier", "one_to_many", "one_to_one", "roi_heads", "rpn"}
        fallback = {*weights[:1], *weights[-1:]}
        fallback.update(
            p
            for name, m in model.named_modules()
            if name in heads or isinstance(m, nn.Embedding)
            for p in m.parameters()
        )
        params = [
            {"params": [p for p in model.parameters() if p not in fallback]},
            {"params": [p for p in model.parameters() if p in fallback], "use_muon": False},
        ]
    else:
        params = [p for p in model.parameters() if p.requires_grad]
    return OPTIMIZERS[args.opt](params, args.lr, weight_decay=args.weight_decay, **options)


def create_loader(
    dataset: Dataset, args: Namespace, *, training: bool, loader_cls: type[DataLoader] = DataLoader, **kwargs: Any
) -> DataLoader:
    """Create a reference loader, retaining task-specific collation and memory options.

    Returns:
        Loader with random training or sequential validation sampling.
    """
    options = {"drop_last": training, "pin_memory": resolve_device(args.device).type == "cuda", **kwargs}
    return loader_cls(
        dataset,
        batch_size=args.batch_size,
        sampler=RandomSampler(dataset) if training else SequentialSampler(dataset),
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        **options,
    )


def add_loading_args(parser: ArgumentParser) -> None:
    """Add the common hardware and data-loading argument groups."""
    group = parser.add_argument_group("Hardware")
    group.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N, mps, or a legacy CUDA index")
    group.add_argument("--amp", help="Use Automatic Mixed Precision", action=BooleanOptionalAction, default=False)
    group = parser.add_argument_group("Data loading")
    group.add_argument("-b", "--batch-size", default=32, type=int, help="batch size")
    group.add_argument(
        "-j", "--workers", default=min(os.cpu_count(), 16), type=int, help="number of data loading workers"
    )


def add_optimization_args(parser: ArgumentParser, lr: float = 1e-3):
    """Add common optimizer settings.

    Returns:
        The argument group for task-specific options.
    """
    group = parser.add_argument_group("Optimization")
    group.add_argument("--epochs", default=20, type=int, help="number of epochs")
    group.add_argument("--lr", default=lr, type=float, help="initial learning rate")
    group.add_argument("--freeze-until", help="last layer to freeze")
    group.add_argument("--grad-acc", default=1, type=int, help="batches per optimizer update")
    group.add_argument("--opt", default="adamp", choices=OPTIMIZERS, help="optimizer")
    group.add_argument("--opt-fused", action="store_true", help="Use AdamP Metal fusion or PyTorch fused AdamW/SGD")
    group.add_argument("--momentum", default=0.9, type=float, help="SGD or MuSGD momentum, overridden by onecycle")
    group.add_argument("--sched", default="onecycle", choices=("onecycle", "cosine"), help="ignored by schedulefree")
    group.add_argument("--warmup-steps", type=int, default=0, help="linear warmup updates for schedulefree")
    group.add_argument("--bn-update-steps", type=int, default=50, help="BatchNorm refresh batches for schedulefree")
    group.add_argument("--wd", "--weight-decay", default=0, type=float, help="weight decay", dest="weight_decay")
    group.add_argument("--norm-wd", type=float, help="weight decay of norm parameters")
    return group
