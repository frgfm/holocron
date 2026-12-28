import json
import math
import pickle  # noqa: S403
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from holocron.models.detection import yolo26n
from holocron.optim import AdamP, MuSGD
from holocron.trainer import ClassificationTrainer, DetectionTrainer, SegmentationTrainer, Trainer, resolve_device
from holocron.utils import CTCCodec
from holocron.utils.data import Mixup
from references._common import create_loader, create_optimizer  # noqa: PLC2701
from references.classification import _benchmark as benchmark  # noqa: PLC2701
from references.clean_checkpoint import main as clean_checkpoint
from references.recognition.train import ctc_loss

DEVICES = [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")),
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
]


def test_clean_checkpoint_uses_restricted_loading(monkeypatch, tmp_path):
    checkpoint, output = tmp_path / "checkpoint.pth", tmp_path / "weights.pth"
    weights = {"weight": torch.ones(2)}
    torch.save({"model": weights}, checkpoint)
    torch_load = torch.load

    def restricted_load(path, **kwargs):
        assert kwargs["weights_only"] is True
        return torch_load(path, **kwargs)

    monkeypatch.setattr(torch, "load", restricted_load)
    clean_checkpoint(Namespace(checkpoint=str(checkpoint), outfile=str(output)))
    assert torch.equal(torch_load(output, weights_only=True)["weight"], weights["weight"])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("amp", [False, True])
def test_classification_training_device(device, amp, tmp_path):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 5))
    loader = DataLoader(TensorDataset(torch.randn(8, 3, 8, 8), torch.arange(8) % 5), batch_size=2)
    criterion = nn.CrossEntropyLoss(weight=torch.ones(5))
    learner = ClassificationTrainer(
        model,
        loader,
        loader,
        criterion,
        torch.optim.SGD(model.parameters(), lr=0.01),
        device=device,
        amp=amp,
        gradient_acc=2,
        output_file=str(tmp_path / "weights.pth"),
    )
    before = model[0].weight.detach().cpu().clone()
    learner.fit_n_epochs(1, 0.01, sched_type="cosine")
    assert next(model.parameters()).device.type == torch.device(device).type
    assert criterion.weight.device.type == torch.device(device).type
    assert not torch.equal(before, model[0].weight.detach().cpu())
    assert all(math.isfinite(value) for value in learner.evaluate().values())
    if amp:
        assert learner.scaler.is_enabled() == (torch.device(device).type != "cpu")
    loaded = torch.load(tmp_path / "weights.pth", map_location="cpu", weights_only=True)
    assert all(value.device.type == "cpu" for value in loaded["model"].values())


@pytest.mark.parametrize("device", DEVICES)
def test_segmentation_training_device(device, tmp_path):
    model = nn.Conv2d(3, 2, 1)
    targets = torch.randint(2, (4, 8, 8))
    targets[:, 0] = 255
    loader = DataLoader(TensorDataset(torch.randn(4, 3, 8, 8), targets), batch_size=2)
    learner = SegmentationTrainer(
        model,
        loader,
        loader,
        nn.CrossEntropyLoss(ignore_index=255),
        torch.optim.SGD(model.parameters(), lr=0.01),
        device=device,
        num_classes=2,
        output_file=str(tmp_path / "weights.pth"),
    )
    learner.fit_n_epochs(1, 0.01, sched_type="cosine")
    assert all(math.isfinite(value) for value in learner.evaluate().values())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("trainer_cls", [Trainer, DetectionTrainer])
def test_detection_target_device(device, trainer_cls):
    model = nn.Linear(1, 1)
    learner = trainer_cls(model, None, None, None, torch.optim.SGD(model.parameters(), lr=0.01), device=device)
    images, targets = learner.to_device(
        [torch.zeros(3, 8, 8)] if trainer_cls is DetectionTrainer else torch.zeros(1, 3, 8, 8),
        [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}],
    )
    assert images[0].device.type == torch.device(device).type
    assert all(value.device.type == torch.device(device).type for value in targets[0].values())
    torch.testing.assert_close(learner.to_cuda(images, targets), (images, targets))


def test_batch_normalization():
    from references.classification import train  # noqa: PLC0415

    pixels = torch.arange(256, dtype=torch.uint8).view(2, 1, 8, 16)
    normalize = train.T.Normalize([0.4], [0.2], inplace=True)
    loader = train._TrainLoader(
        TensorDataset(pixels, torch.arange(2)), batch_size=2, normalize=normalize, mixup=None, device="cpu"
    )
    images, _ = next(iter(loader))
    expected = torch.stack([normalize(train.T.ConvertImageDtype(torch.float32)(x)) for x in pixels])
    torch.testing.assert_close(images, expected, rtol=0, atol=0)


def test_device_selection_and_legacy_cuda_indices(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device("auto") == torch.device("cuda:0")
    assert resolve_device("cuda") == torch.device("cuda:0")
    assert resolve_device(1) == resolve_device("1") == resolve_device("cuda:1")
    with pytest.raises(ValueError, match="Invalid device index"):
        resolve_device(2)
    with pytest.raises(ValueError, match="Invalid device index"):
        resolve_device(-1)
    for invalid in ("-1", "cuda:-1", ""):
        with pytest.raises(ValueError):
            resolve_device(invalid)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto") == resolve_device(None) == torch.device("cpu")
    with pytest.raises(ValueError, match="not available"):
        resolve_device("mps")
    with pytest.raises(AssertionError, match="cannot access"):
        resolve_device("cuda")
    with pytest.raises(ValueError, match="Device must be"):
        resolve_device("meta")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(ValueError, match="Invalid MPS"):
        resolve_device("mps:1")
    model = nn.Linear(1, 1)
    with pytest.raises(ValueError, match="either gpu or device"):
        ClassificationTrainer(model, None, None, None, torch.optim.SGD(model.parameters(), lr=0.1), gpu=0, device="cpu")


@pytest.mark.parametrize(
    ("budget", "hits", "workers"), [(0, 0, 0), (96, 1 if torch.cuda.is_available() else 2, 0), (144, 3, 0), (96, 2, 1)]
)
def test_validation_cache(budget, hits, workers):
    from references.classification import train  # noqa: PLC0415

    # Each full batch holds two 24-byte tensors, rounded to 32 bytes each when pinned.
    data = torch.arange(7).share_memory_()
    args = Namespace(batch_size=3, workers=workers, device="cpu" if workers else "auto")
    loader = create_loader(TensorDataset(data, data), args, training=False)
    cached = train._CachedValidation(loader, budget)
    first = list(cached)
    data.add_(7)  # Only uncached samples should change.
    with torch.random.fork_rng(devices=[]):
        expected = first[:hits] + list(loader)[hits:], torch.rand(1)
    batches = list(cached)
    assert len(cached) == 3
    assert all(not t.is_shared() for batch in batches[:hits] for t in batch)
    torch.testing.assert_close((batches, torch.rand(1)), expected)


def test_mixup_loader_works_with_spawn():
    dataset = TensorDataset(torch.randn(4, 3, 8, 8), torch.arange(4) % 2)
    args = Namespace(batch_size=2, workers=1, device="cpu")
    loader = create_loader(
        dataset,
        args,
        training=True,
        collate_fn=Mixup(2).collate,
        multiprocessing_context="spawn",
    )
    images, targets = next(iter(loader))
    assert images.shape == (2, 3, 8, 8)
    assert targets.shape == (2, 2)
    torch.testing.assert_close(targets.sum(1), torch.ones(2))
    assert not loader.pin_memory


def test_classifier_transfer(monkeypatch):
    from references.classification import train  # noqa: PLC0415

    monkeypatch.setattr("holocron.models.utils.load_pretrained_params", lambda *_args, **_kwargs: None)
    args = Namespace(arch="rexnet1_0x", test_only=False)
    with torch.device("meta"):
        model = train._classifier(args, train.IMAGENETTE.classes)
        assert model.default_cfg.meta.categories == train.IMAGENETTE.classes
        assert train._classifier(args, ["a", "b"]).head[-1].out_features == 2
        args.test_only = True
        with pytest.raises(ValueError, match="classes"):
            train._classifier(args, [str(i) for i in range(1000)])
        with pytest.raises(ValueError, match="classes"):
            train._classifier(args, ["a", "b"])


def test_reference_optimizer_options():
    model = nn.Linear(1, 1)
    args = Namespace(opt="adan", lr=0.001, weight_decay=0)
    assert create_optimizer(model, args).defaults["betas"] == (0.98, 0.92, 0.99)
    args.opt_fused = True
    with pytest.raises(ValueError, match="opt-fused"):
        create_optimizer(model, args)
    args.opt = "adamw"
    assert create_optimizer(model, args).defaults["fused"]
    args.opt = "adamp"
    opt = create_optimizer(model, args)
    assert opt.mps_fused


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("delta", [0.0, 10.0])
def test_adamp_device_projection_matches_reference(device, delta):
    value = torch.tensor([[1.0, 2.0]])
    gradient = torch.tensor([[3.0, 4.0]])
    update = gradient / (gradient.abs() + 1e-8)
    if delta:
        normalized = value / (value.norm() + 1e-8)
        update -= (normalized * update).sum() * normalized
    parameter = nn.Parameter(value.to(device).clone())
    parameter.grad = gradient.to(device)
    optimizer = AdamP([parameter], lr=0.1, betas=(0.0, 0.0), delta=delta)
    optimizer.step()
    torch.testing.assert_close(parameter.detach().cpu(), value - 0.1 * update)


@pytest.mark.parametrize("device", DEVICES)
def test_ctc_loss_preserves_accelerator_gradients(device):
    probabilities = torch.randn(5, 1, 3, device=device).log_softmax(-1).detach().requires_grad_()
    loss = ctc_loss(probabilities, torch.tensor([5]), ["AB"], CTCCodec("AB"))
    loss.backward()
    assert torch.isfinite(loss)
    assert probabilities.grad is not None
    assert probabilities.grad.device == probabilities.device
    assert torch.isfinite(probabilities.grad).all()


def test_benchmark_macs_count_convolution_and_linear():
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 5)).eval()
    assert benchmark.count_macs(model) == 222 * 222 * 4 * 3 * 3 * 3 + 5 * 4
    assert not model[0]._forward_hooks


def test_benchmark_json_preserves_last_record_on_nonfinite_result(tmp_path):
    path = tmp_path / "results.json"
    benchmark.write_json(path, {"accuracy": 0.9})
    original = path.read_bytes()
    with pytest.raises(ValueError):
        benchmark.write_json(path, {"accuracy": float("nan")})
    assert path.read_bytes() == original
    assert not path.with_suffix(".tmp").exists()


def test_benchmark_cli_writes_real_results_and_rejects_overwrite(tmp_path, monkeypatch):
    # Energy tracking is outside this integration check and is an optional training extra.
    monkeypatch.setitem(sys.modules, "codecarbon", SimpleNamespace(track_emissions=lambda: lambda function: function))
    from references.classification import train  # noqa: PLC0415

    data = tmp_path / "images"
    for split, copies in [("train", 4), ("val", 1)]:
        for label in range(10):
            folder = data / split / str(label)
            folder.mkdir(parents=True)
            for index in range(copies):
                Image.new("RGB", (64, 64), (label * 20, index * 20, 100)).save(folder / f"{index}.png")
    original_loader = train.create_loader

    def checked_loader(dataset, *args, **kwargs):
        normalize = kwargs.get("normalize") or next(
            op for op in dataset.transform.transforms if isinstance(op, train.T.Compose)
        )
        image = torch.arange(192, dtype=torch.float32).reshape(8, 8, 3).permute(2, 0, 1) / 255
        # Only deserialize the transform created by this test.
        actual = pickle.loads(pickle.dumps(normalize))(image)  # noqa: S301 # nosec B301
        assert actual.is_contiguous()
        expected = train.T.Normalize(train.IMAGENETTE.mean, train.IMAGENETTE.std)(image)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return original_loader(dataset, *args, **kwargs)

    monkeypatch.setattr(train, "create_loader", checked_loader)
    original_measure = benchmark.measure
    monkeypatch.setattr(
        benchmark,
        "measure",
        lambda function, batch_size, _iterations, _warmup, **kwargs: original_measure(
            function, batch_size, 3, 1, **kwargs
        ),
    )
    args = train.get_parser().parse_args([str(data), "--benchmark", "--no-amp"])
    vars(args).update(
        arch="repvit_m0_9",
        output_file=str(tmp_path / "results" / "weights.json"),
        device="cpu",
        epochs=1,
        workers=0,
        threads=2,
        seed=0,
        batch_size=8,
        grad_acc=4,
        train_crop_size=32,
        val_crop_size=32,
        val_resize_size=36,
    )
    args.find_lr = True
    with pytest.raises(ValueError, match="fresh training"):
        train.main(args)
    assert not Path(args.output_file).exists()
    args.find_lr = False
    train.main(args)
    path = Path(args.output_file + ".json")
    report = json.loads(path.read_text(encoding="utf-8"))
    result = report["models"][0]
    assert report["runtime"]["device"] == "cpu"
    assert report["recipe"]["train_crop_size"] == 32
    assert report["recipe"]["effective_batch_size"] == 32
    assert result["input_shape"] == [1, 3, 32, 32]
    assert report["dataset"]["train_samples"] == 40
    assert report["dataset"]["validation_samples"] == 10
    assert result["selected_epoch"] == 1
    assert torch.load(args.output_file, map_location="cpu", weights_only=True)["epoch"] == 1
    assert result["checkpoint_sha256"]
    assert 0 <= result["selected_metrics"]["acc1"] <= 1
    assert 0 <= result["deployment_metrics"]["acc1"] <= 1
    assert result["parameters"]["deployment"] < result["parameters"]["training"]
    assert result["macs"]["deployment"] > 0
    assert result["deployment_latency"]["median_ms"] > 0
    previous = path.read_bytes()
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        train.main(args)
    assert path.read_bytes() == previous
    args.benchmark = False
    monkeypatch.setattr(train, "_train", lambda options: options)
    assert train.main(args) is args


def test_muon_trainer_routing():
    embedding = nn.Embedding(2, 2).requires_grad_(False)
    model = nn.Sequential(nn.Conv2d(3, 2, 1), nn.BatchNorm2d(2), nn.Conv2d(2, 2, 1), embedding, nn.Linear(2, 2))
    opt = create_optimizer(model, Namespace(opt="muon", lr=0.01, weight_decay=0.1))
    opt.load_state_dict(opt.state_dict())
    learner = Trainer(model, None, None, None, opt)
    model[0].requires_grad_(False)
    embedding.requires_grad_(True)
    learner._reset_opt(0.01, norm_weight_decay=0)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    assert model[0].weight not in opt.state
    assert "exp_avg" in opt.state[embedding.weight]
    assert "exp_avg" in opt.state[model[-1].weight]
    assert "momentum_buffer" in opt.state[model[2].weight]
    assert opt.param_groups[0]["weight_decay"] == 0


def test_muon_detection_heads():
    with torch.device("meta"):
        model = yolo26n(num_classes=2)
    opt = create_optimizer(model, Namespace(opt="muon", lr=0.01, weight_decay=0))
    fallback = {p for g in opt.param_groups if g["use_muon"] is False for p in g["params"]}
    for head in (model.one_to_one, model.one_to_many):
        assert all(branch[-1].weight in fallback for branch in (*head.boxes, *head.classes))


def test_musgd_group_mix():
    model = nn.Linear(2, 2)
    opt = MuSGD([{"params": [model.weight], "muon": 0, "sgd": 1}, {"params": [model.bias]}])
    Trainer(model, None, None, None, opt)
    assert [(g["muon"], g["sgd"]) for g in opt.param_groups] == [(0, 1), (0.5, 0.5)]


def test_schedulefree_trainer(tmp_path):
    model = nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 2))
    loader = [(torch.eye(2), torch.arange(2))] * 2
    opt = create_optimizer(model, Namespace(opt="schedulefree", lr=0.01, weight_decay=0))
    path = tmp_path / "model.pth"
    learner = ClassificationTrainer(model, loader, loader, nn.CrossEntropyLoss(), opt, output_file=str(path))
    learner.fit_n_epochs(2, 0.01, bn_update_steps=1)
    assert learner.scheduler is None
    assert opt.param_groups[0]["step"] == 4
    assert not opt.param_groups[0]["train_mode"]
    assert model[0].num_batches_tracked == 6
    saved = torch.load(path, weights_only=True)
    assert saved["model"]["0.num_batches_tracked"] == 3 * saved["epoch"]
