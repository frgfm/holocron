# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Training script for image classification"""

import hashlib
import logging
import math
import time
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder, Imagenette
from torchvision.transforms import v2 as T
from torchvision.transforms.v2.functional import InterpolationMode, to_pil_image

from holocron.experiments import evaluation_transform
from holocron.models import get_model, get_model_info, list_checkpoints, presets
from holocron.models.presets import CIFAR10 as CIF10
from holocron.models.presets import IMAGENETTE
from holocron.trainer import ClassificationTrainer, resolve_device
from holocron.utils.data import Mixup
from holocron.utils.misc import find_image_size
from references._common import (
    add_loading_args,
    add_optimization_args,
    create_loader,
    create_optimizer,
    load_checkpoint,
    run_training,
)

# Prevent the annoying console log of codecarbon
logger = logging.getLogger("codecarbon")
handler = logging.StreamHandler()
formatter = logging.Formatter("[%(name)s %(levelname)s %(asctime)s] %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)
logger.setLevel(logging.ERROR)


class _TrainLoader(DataLoader):
    def __init__(self, *args, normalize, mixup, device, **kwargs):
        super().__init__(*args, **kwargs)
        self.normalize, self.mixup = normalize, mixup
        self.device = device if self.pin_memory else torch.device("cpu")

    def __iter__(self):
        # Keep prefetched batches in uint8 unless erasing needs per-image normalized pixels.
        for batch, target in super().__iter__():
            images = batch.to(self.device, non_blocking=True)
            labels = target.to(self.device, non_blocking=True)
            if self.normalize is not None:
                images = self.normalize(images.float().mul_(1 / 255))
            yield self.mixup(images, labels) if self.mixup else (images, labels)


def plot_samples(
    images, targets, num_samples=8, *, classes=IMAGENETTE.classes, mean=IMAGENETTE.mean, std=IMAGENETTE.std
):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    nb_samples = min(num_samples, images.shape[0])
    cols = min(nb_samples, 4)
    _, axes = plt.subplots(math.ceil(nb_samples / cols), cols, figsize=(20, 5), squeeze=False)
    images = images[:nb_samples] * torch.tensor(std)[:, None, None] + torch.tensor(mean)[:, None, None]
    for ax, img, label in zip(axes.flat, images, targets, strict=False):
        ax.imshow(to_pil_image(img))
        ax.axis("off")
        if label.ndim:
            ax.set_title(" ".join(f"{classes[i]} ({label[i]:.2f})" for i in torch.where(label > 0)[0]))
        else:
            ax.set_title(classes[label.item()])

    plt.show()


class _CachedValidation:
    """Reuse a prefix of the sequential, deterministic validation batches in host memory."""

    def __init__(self, loader, budget):
        if budget < 0:
            raise ValueError("Validation cache size must be nonnegative")
        self.loader, self.dataset = loader, loader.dataset
        self.remaining, self.cache = budget, []

    def __len__(self):
        return math.ceil(len(self.dataset) / self.loader.batch_size)

    def __iter__(self):
        # Prefetch the suffix while replaying the prefix. Even an empty iterator preserves the loader's RNG draw.
        start = len(self.cache) * self.loader.batch_size
        self.loader.batch_sampler.sampler = range(start, len(self.dataset))
        batches = iter(self.loader)
        yield from self.cache
        for batch in batches:
            # CUDA rounds each pinned allocation up to a power of two.
            size = sum(1 << (t.nbytes - 1).bit_length() if t.is_pinned() else t.nbytes for t in batch)
            if size > self.remaining:
                yield batch
                yield from batches
                return
            self.remaining -= size
            # Release worker shared memory. CUDA loaders already return pinned copies.
            self.cache += [[t.clone() if t.is_shared() else t for t in batch]]
            yield batch


def main(args):
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    if args.benchmark:
        from references.classification._benchmark import run_benchmark  # noqa: PLC0415

        return run_benchmark(args, _train)
    return _train(args)


def _classifier(args, classes):
    if not get_model_info(args.arch).pretrained:
        raise ValueError(f"No pretrained weights available for {args.arch}")
    if classes == sorted(torchvision.datasets.Imagenette._WNID_TO_CLASS):
        classes = IMAGENETTE.classes
    elif len(classes) == 1000:
        # SHA256 of timm/data/_info/imagenet_synsets.txt, including the final newline.
        digest = hashlib.sha256(("\n".join(classes) + "\n").encode()).hexdigest()
        if digest == "70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15":
            classes = presets.IMAGENET.classes
    match = next((c for c in list_checkpoints(args.arch) if c.meta.categories == classes), None)
    model = get_model(args.arch, pretrained=True, checkpoint=match)
    if match or (isinstance(model.default_cfg, dict) and model.default_cfg["classes"] == classes):
        return model
    if args.test_only:
        raise ValueError("pretrained classes differ from validation classes")
    # Replace the projection even for equal-sized but unrelated label sets.
    name = "classifier" if hasattr(model, "classifier") else "head"
    head = model.get_submodule(name)
    if isinstance(head, nn.Sequential):
        name += f".{len(head) - 1}"
        head = head[-1]
    model.set_submodule(
        name,
        nn.Conv2d(head.in_channels, len(classes), 1)
        if isinstance(head, nn.Conv2d)
        else nn.Linear(head.in_features, len(classes)),
    )
    return model


def _train(args, on_epoch_end=None, on_setup=None, *, model=None):
    print(args)

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    train_loader, val_loader = None, None

    imagenette = args.dataset.lower() == "imagenette"
    cifar = CIFAR100 if args.dataset.lower() == "cifar100" else CIFAR10
    # Keep the shared CIFAR normalization used by existing checkpoints.
    preset = IMAGENETTE if imagenette else CIF10
    mean, std = preset.mean, preset.std
    normalize = T.Compose([T.Lambda(torch.Tensor.contiguous), T.Normalize(mean, std, inplace=True)])
    interpolation = InterpolationMode.BILINEAR
    prefetch = 1 if args.workers else None
    num_classes = None
    if not args.test_only:
        st = time.time()
        transforms = [
            *(
                [T.RandomResizedCrop(args.train_crop_size, scale=(0.3, 1.0), interpolation=interpolation)]
                if imagenette
                else []
            ),
            T.RandomHorizontalFlip(),
            T.TrivialAugmentWide(interpolation=interpolation),
            T.PILToTensor(),
            *([T.ToDtype(torch.float32, scale=True), normalize] if args.random_erase else []),
            # Even at p=0, this draw keeps the following crops and flips reproducible.
            T.RandomErasing(
                p=args.random_erase, scale=(0.02, 0.2 if imagenette else 0.33), value="random", inplace=True
            ),
        ]
        transform = None if args.find_size else T.Compose(transforms)
        train_set = (
            ImageFolder(Path(args.data_path) / "train", transform)
            if imagenette
            else cifar(args.data_path, True, transform, download=True)
        )

        # Suggest size
        if args.find_size:
            print("Looking for optimal image size")
            find_image_size(train_set)
            return None

        classes = train_set.classes
        if imagenette and classes == sorted(getattr(Imagenette, "_WNID_TO_CLASS", ())):
            classes = IMAGENETTE.classes
        num_classes = len(classes)
        train_loader = create_loader(
            train_set,
            args,
            training=True,
            loader_cls=_TrainLoader,
            device=resolve_device(args.device),
            prefetch_factor=prefetch,
            normalize=None if args.random_erase else normalize,
            mixup=Mixup(num_classes, args.mixup_alpha) if args.mixup_alpha else None,
        )

        print(
            f"Training set loaded in {time.time() - st:.2f}s ({len(train_set)} samples in {len(train_loader)} batches)"
        )

    if args.show_samples:
        x, target = next(iter(train_loader))
        plot_samples(x.cpu(), target.cpu(), classes=classes, mean=mean, std=std)
        return None

    if not (args.find_lr or args.check_setup):
        st = time.time()
        if imagenette:
            val_set = ImageFolder(
                Path(args.data_path).joinpath("val"),
                evaluation_transform(args.val_resize_size, args.val_crop_size),
            )
        else:
            val_set = cifar(
                args.data_path,
                False,
                T.Compose([T.PILToTensor(), T.ConvertImageDtype(torch.float32), normalize]),
                download=True,
            )
        if train_loader is not None and train_set.class_to_idx != val_set.class_to_idx:
            raise ValueError("training and validation classes must match in order")
        num_classes = len(val_set.classes)

        val_loader = create_loader(val_set, args, training=False, prefetch_factor=prefetch)

        if args.val_cache_mib and not args.test_only:
            val_loader = _CachedValidation(val_loader, args.val_cache_mib << 20)
        print(f"Validation set loaded in {time.time() - st:.2f}s ({len(val_set)} samples in {len(val_loader)} batches)")

    if model is None:
        model = (
            _classifier(args, (val_set if val_loader is not None else train_set).classes)
            if args.pretrained and not args.resume
            else get_model(args.arch, num_classes=num_classes)
        )

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    optimizer = create_optimizer(model, args)

    trainer = ClassificationTrainer(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        output_file=args.output_file,
        device=args.device,
        gradient_acc=args.grad_acc,
        amp=args.amp,
        on_epoch_end=on_epoch_end,
    )
    load_checkpoint(trainer, args.resume)
    scheduler_kwargs = (
        {"div_factor": 100, "pct_start": 0.1} if args.sched == "onecycle" and args.opt != "schedulefree" else {}
    )
    if on_setup is not None:
        on_setup(trainer, scheduler_kwargs)

    if args.plot_loss and not args.test_only:
        print("Checking top losses")
        trainer.plot_top_losses(mean, std, classes)
        return None

    run_training(
        trainer,
        args,
        project="holocron-image-classification",
        config={
            "learning_rate": args.lr,
            "scheduler": args.sched,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "architecture": args.arch,
            "train_crop_size": args.train_crop_size,
            "val_resize_size": args.val_resize_size,
            "val_crop_size": args.val_crop_size,
            "optimizer": args.opt,
            "dataset": args.dataset,
            "loss": "crossentropy",
            "label_smoothing": args.label_smoothing,
            "mixup_alpha": args.mixup_alpha,
            "seed": args.seed,
        },
        **scheduler_kwargs,
    )
    return trainer


def get_parser():
    parser = ArgumentParser(
        description="Holocron Classification Training", formatter_class=ArgumentDefaultsHelpFormatter
    )

    # Data & model
    group = parser.add_argument_group("Data & model")
    group.add_argument("data_path", type=str, help="path to dataset folder")
    group.add_argument("--dataset", default="imagenette", type=str, help="dataset to train on")
    group.add_argument("--arch", default="darknet19", type=str, help="architecture to use")
    group.add_argument("--pretrained", action="store_true", help="Use pre-trained models from the modelzoo")
    group.add_argument("--output-file", default="./checkpoints/checkpoint.pth", help="path where to save")
    group.add_argument("--resume", default="", help="resume from checkpoint")
    group.add_argument("--seed", default=0, type=int, help="random seed")
    add_loading_args(parser)
    parser.add_argument("--threads", type=int, help="CPU intra-op threads; defaults to PyTorch's current setting")
    parser.add_argument("--val-cache-mib", type=int, default=0, help="host memory budget for validation tensors in MiB")
    # Transformations
    group = parser.add_argument_group("Transformations")
    group.add_argument("--train-crop-size", default=176, type=int, help="training image size")
    group.add_argument("--val-resize-size", default=232, type=int, help="validation image resize size")
    group.add_argument("--val-crop-size", default=224, type=int, help="validation image size")
    group.add_argument("--random-erase", default=0.0, type=float, help="probability to do random erasing")
    group.add_argument("--mixup-alpha", default=0.2, type=float, help="Mixup alpha factor")
    group = add_optimization_args(parser)
    group.add_argument("--label-smoothing", default=0.1, type=float, help="label smoothing to apply")
    # Actions
    group = parser.add_argument_group("Actions")
    group.add_argument("--find-lr", action="store_true", help="Should you run LR Finder")
    group.add_argument("--find-size", dest="find_size", action="store_true", help="Should you run Image size Finder")
    group.add_argument("--check-setup", action="store_true", help="Check your training setup")
    group.add_argument("--show-samples", action="store_true", help="Whether training samples should be displayed")
    group.add_argument("--test-only", help="Only test the model", action="store_true")
    group.add_argument("--plot-loss", help="Check the top losses of the model", action="store_true")
    group.add_argument(
        "--benchmark",
        action="store_true",
        help="Record training metrics and deployment profiling beside the checkpoint",
    )
    # Experiment tracking
    group = parser.add_argument_group("Experiment tracking")
    group.add_argument("--wb", action="store_true", help="Log to Weights & Biases")
    group.add_argument("--name", type=str, default=None, help="Name of your training experiment")

    return parser


if __name__ == "__main__":
    from codecarbon import track_emissions

    args = get_parser().parse_args()
    _train = track_emissions()(_train)
    main(args)
