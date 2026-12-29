import copy
import os
import platform
import shutil
import subprocess  # noqa: S404
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from holocron import models
from holocron.models.coreml import _check_prediction, export_coreml  # noqa: PLC2701


@pytest.fixture(scope="module")
def coreml():
    required = os.environ.get("HOLOCRON_REQUIRE_COREML_RUNTIME") == "1"
    if required:
        assert platform.system() == "Darwin", "macOS runtime is required"
        assert platform.machine() == "arm64", "Apple Silicon runtime is required"
        import coremltools as ct  # noqa: PLC0415
    else:
        ct = pytest.importorskip("coremltools")
    return ct


@pytest.mark.parametrize(
    ("arch", "reparameterized", "trainer_checkpoint", "precision", "compute_units"),
    [
        ("resnet18", False, False, "fp32", "cpu_only"),
        ("mobileone_s0", False, True, "fp32", "cpu_only"),
        ("mobileone_s0", True, False, "fp32", "cpu_only"),
        ("resnet18", False, True, "fp16", "all"),
        ("mobileone_s0", True, False, "fp16", "cpu_only"),
        ("mobileone_s0", True, False, "fp16", "cpu_and_ne"),
    ],
)
def test_coreml_classifier(arch, reparameterized, trainer_checkpoint, precision, compute_units, coreml, tmp_path):  # noqa: PLR0915
    torch.manual_seed(42)
    model = models.get_model(arch, num_classes=3).eval()
    images = torch.rand(1, 3, 64, 64)
    samples = (images, torch.zeros_like(images), torch.rand(images.shape, generator=torch.Generator().manual_seed(0)))
    with torch.no_grad():
        if arch == "mobileone_s0" and precision == "fp16":
            # Fresh normalization stats amplify this synthetic model enough to overflow FP16 CPU inference.
            model.train()(torch.cat((images, torch.zeros_like(images))))
            model.eval()
        if reparameterized:
            model.reparametrize()
        references = [model(sample) for sample in samples]
    for index, expected in enumerate(references):
        assert torch.isfinite(expected).all()
        assert not torch.allclose(expected, references[(index + 1) % 3], rtol=1e-3, atol=3e-5)
    checkpoint = tmp_path / "model.pth"
    torch.save({"model": model.state_dict(), "epoch": 1} if trainer_checkpoint else model.state_dict(), checkpoint)
    path = tmp_path / "model.mlpackage"
    verify = platform.system() == "Darwin" and platform.machine() == "arm64"
    command = [sys.executable, "scripts/export_to_coreml.py", arch]
    command += ["--checkpoint", str(checkpoint), "--path", str(path)]
    command += ["--num-classes", "3", "--height", "64", "--width", "64"]
    command += ["--precision", precision, "--compute-units", compute_units]
    if reparameterized:
        command.append("--reparameterized")
    if not verify:
        command.append("--unverified")
    result = subprocess.run(command, cwd=Path(__file__).parents[1], capture_output=True, text=True, check=False)  # noqa: S603
    assert result.returncode == 0, result.stderr
    assert ("match PyTorch" if verify else "NOT checked") in result.stdout
    if arch == "resnet18":
        command[command.index("--num-classes") + 1] = "4"
        rejected = subprocess.run(command, cwd=Path(__file__).parents[1], capture_output=True, text=True, check=False)  # noqa: S603
        assert rejected.returncode != 0
        assert "size mismatch" in rejected.stderr
    shutil.rmtree(path)
    original = copy.deepcopy(model.state_dict())
    architecture = repr(model)
    model.train()
    for iteration in range(2 if reparameterized else 1):
        export_coreml(model, images, path, verify=verify, precision=precision, compute_units=compute_units)
        assert all(module.training for module in model.modules())
        assert repr(model) == architecture
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, original[key], rtol=0, atol=0)
        if reparameterized and iteration == 0:
            shutil.rmtree(path)
    package = coreml.models.MLModel(
        str(path), skip_model_load=not verify, compute_units=coreml.ComputeUnit[compute_units.upper()]
    )
    spec = package.get_spec()
    assert spec.WhichOneof("Type") == "mlProgram"
    assert any(
        output.type.tensorType.dataType == coreml.proto.MIL_pb2.FLOAT16
        for function in spec.mlProgram.functions.values()
        for block in function.block_specializations.values()
        for operation in block.operations
        for output in operation.outputs
    ) == (precision == "fp16")
    assert list(spec.description.input[0].type.multiArrayType.shape) == list(images.shape)
    for feature in (*spec.description.input, *spec.description.output):
        assert feature.type.multiArrayType.dataType == coreml.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32
    if verify:
        with torch.no_grad():
            for index, (sample, expected) in enumerate(zip(samples, references, strict=True)):
                actual = torch.from_numpy(package.predict({"images": sample.numpy()})["logits"])
                _check_prediction(actual, expected, "Test", index, fp16=precision == "fp16")
    shutil.rmtree(path)


@pytest.mark.parametrize("mode", ["branch", "frozen", "nonfinite"])
def test_coreml_rejects_incorrect_trace(mode, coreml, tmp_path):  # noqa: ARG001
    class BrokenClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("logits", torch.zeros(1, 3))

        def forward(self, images):
            if mode == "nonfinite":
                return images.mean(dim=(2, 3)) / 0
            if mode == "frozen":
                if torch.jit.is_tracing():
                    return self.logits.clone() + images.mean(dim=(2, 3)) * 0
                return self.logits.copy_(images.mean(dim=(2, 3)))
            return images.mean(dim=(2, 3)) + (1 if images.sum() > 0 else 0)

    with (
        pytest.warns(UserWarning, match="inference was not checked"),
        pytest.raises(RuntimeError, match="non-finite logits" if mode == "nonfinite" else "Tracing verification input"),
    ):
        export_coreml(BrokenClassifier(), torch.ones(1, 3, 4, 4), tmp_path / "model.mlpackage", verify=False)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("model", "images", "filename", "message"),
    [
        (nn.Identity(), torch.ones(2, 3, 4, 4), "model.mlpackage", "fixed shape"),
        (nn.Identity(), torch.ones(1, 3, 4, 4).double(), "model.mlpackage", "finite FP32"),
        (nn.Identity(), torch.full((1, 3, 4, 4), float("nan")), "model.mlpackage", "finite FP32"),
        (nn.Linear(4, 3).double(), torch.ones(1, 3, 4, 4), "model.mlpackage", "FP32 model"),
        (nn.Identity(), torch.ones(1, 3, 4, 4), "model.mlmodel", "end in"),
        (nn.Identity(), torch.ones(1, 3, 4, 4), "model.mlpackage", "FP32 logits"),
    ],
)
def test_coreml_rejects_invalid_contract(model, images, filename, message, coreml, tmp_path):  # noqa: ARG001
    with pytest.raises(ValueError, match=message):
        export_coreml(model, images, tmp_path / filename, verify=False)


def test_coreml_failures_preserve_destination(coreml, monkeypatch, tmp_path):
    path = tmp_path / "model.mlpackage"
    path.mkdir()
    marker = path / "weights"
    marker.write_bytes(b"existing package")
    images = torch.ones(1, 3, 4, 4)
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        export_coreml(model, images, path)
    assert marker.read_bytes() == b"existing package"
    shutil.rmtree(path)

    def fail(*_args, **_kwargs):
        raise ValueError("unsupported operation")

    monkeypatch.setattr(coreml, "convert", fail)
    # A non-CPU default must not change the export's verification device.
    with (
        torch.device("meta"),
        pytest.warns(UserWarning, match="inference was not checked"),
        pytest.raises(RuntimeError, match="conversion failed: unsupported"),
    ):
        export_coreml(model, images, path, verify=False)
    assert not list(tmp_path.iterdir())


def test_coreml_unavailable(monkeypatch, tmp_path):
    images, path = torch.ones(1, 3, 4, 4), tmp_path / "model.mlpackage"
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    with pytest.raises(RuntimeError, match=r"requires Apple Silicon.*verify=False"):
        export_coreml(nn.Identity(), images, path)
    monkeypatch.setitem(sys.modules, "coremltools", None)
    with (
        pytest.warns(UserWarning, match="inference was not checked"),
        pytest.raises(ImportError, match="optional Core ML dependencies"),
    ):
        export_coreml(nn.Identity(), images, path, verify=False)


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_coreml_rejects_wrong_runtime(precision, coreml, monkeypatch, tmp_path):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        pytest.skip("Actual Core ML runtime test requires Apple Silicon")
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
    images = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1).expand(1, 3, 4, 4).contiguous()
    convert = coreml.convert

    def incorrect(_traced, **kwargs):
        wrong = nn.Sequential(model, nn.Linear(3, 3, bias=False))
        with torch.no_grad():
            wrong[1].weight.copy_(-torch.eye(3))
        return convert(torch.jit.trace(wrong, images), **kwargs)

    monkeypatch.setattr(coreml, "convert", incorrect)
    with pytest.raises(RuntimeError, match="Core ML CPU_ONLY verification input 0"):
        export_coreml(model, images, tmp_path / "model.mlpackage", precision=precision)
    assert not list(tmp_path.iterdir())


def test_coreml_folds_before_fp16_conversion(coreml, tmp_path):
    model = models.RepVGG([1, 1], [4, 8], 1, 1).eval()
    with pytest.warns(UserWarning, match="inference was not checked"):
        path = export_coreml(model, torch.rand(1, 3, 32, 32), tmp_path / "m.mlpackage", precision="fp16", verify=False)
    spec = coreml.utils.load_spec(str(path))
    block = next(iter(spec.mlProgram.functions["main"].block_specializations.values()))
    assert sum(op.type == "conv" for op in block.operations) == 4


@pytest.mark.parametrize("actual", [[[1.0, 1.001]], [[1.1, 1.0]], [[float("inf"), 0.0]]])
def test_coreml_fp16_rejects_invalid_prediction(actual):
    expected = torch.tensor([[1.001, 1.0]])
    for folded in (False, True):
        with pytest.raises(RuntimeError, match="FP16 verification"):
            _check_prediction(torch.tensor(actual), expected, "FP16", 0, fp16=True, folded=folded)


def test_coreml_fp16_folded_tolerance():
    logits, expected = torch.tensor([[0.03, 0.0]]), torch.zeros(1, 2)
    _check_prediction(logits, expected, "FP16", 0, fp16=True, folded=True)
    with pytest.raises(RuntimeError, match="FP16 verification"):
        _check_prediction(logits, expected, "FP16", 0, fp16=True)


@pytest.mark.parametrize("options", [{"precision": "int4"}, {"compute_units": "neural_engine"}])
def test_coreml_rejects_invalid_options(options, tmp_path):
    with pytest.raises(ValueError, match=r"Core ML (precision|compute_units) must"):
        export_coreml(nn.Identity(), torch.ones(1, 3, 4, 4), tmp_path / "model.mlpackage", verify=False, **options)


@pytest.mark.parametrize("precision", ["int8", "mixed"])
def test_coreml_weight_storage(precision, coreml, tmp_path):
    model = nn.Sequential(nn.Conv2d(3, 24, 3), nn.ReLU(), nn.Conv2d(24, 33, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    x = torch.rand(1, 3, 8, 8)
    verify = (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and int(platform.mac_ver()[0].split(".")[0]) >= 15
    )
    path = export_coreml(model, x, tmp_path / "model.mlpackage", verify=verify, precision=precision)
    spec = coreml.utils.load_spec(str(path))
    block = next(iter(spec.mlProgram.functions["main"].block_specializations.values()))
    types = coreml.proto.MIL_pb2
    ops = [op for op in block.operations if op.type == "constexpr_blockwise_shift_scale"]
    storage = [op.inputs["data"].arguments[0].value.type.tensorType.dataType for op in ops]
    assert storage == [types.INT8, types.INT4 if precision == "mixed" else types.INT8]
    if precision == "mixed":
        assert ops[1].inputs["offset"].arguments[0].value.immediateValue.tensor.bytes.values == bytes(17)


def test_binary_prediction():
    logit = torch.tensor([[6.0]])
    with pytest.raises(RuntimeError, match="verification"):
        _check_prediction(-logit, logit, "Core ML", 0, compressed=True)
    with pytest.raises(RuntimeError, match="class changed"):
        _check_prediction(torch.tensor([[-0.005]]), torch.zeros(1, 1), "Core ML", 0, fp16=True)


def test_compressed_distribution():
    logits = torch.tensor([[2.0, -2.0]]).repeat(1, 500)
    with pytest.raises(RuntimeError, match="Total variation"):
        _check_prediction(torch.zeros_like(logits), logits, "Core ML", 0, compressed=True)
