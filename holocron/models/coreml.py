# Copyright (C) 2026-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import copy
import platform
import warnings
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import numpy as np
import torch
from torch import nn

from .utils import _can_fold, _check_probabilities

__all__ = ["export_coreml"]

_RTOL, _ATOL = 1e-3, 3e-5


def _check_prediction(
    actual: torch.Tensor,
    expected: torch.Tensor,
    stage: str,
    index: int,
    *,
    fp16: bool = False,
    folded: bool = False,
    compressed: bool = False,
) -> None:
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise RuntimeError(f"{stage} verification input {index}: non-finite logits")
    if fp16:
        labels = [x >= 0 if x.shape[-1] == 1 else x.argmax(-1) for x in (actual, expected)]
        if not torch.equal(*labels):
            raise RuntimeError(f"{stage} verification input {index}: top-1 class changed")
    try:
        if fp16 or compressed:
            tolerance = 0.05 if compressed else 0.01 if folded else 0.005
            _check_probabilities(actual, expected, tolerance, per_class=fp16)
        else:
            torch.testing.assert_close(actual, expected, rtol=_RTOL, atol=_ATOL)
    except AssertionError as exc:
        raise RuntimeError(f"{stage} verification input {index}: {exc}") from exc


def _check_input(
    model: nn.Module, example_input: torch.Tensor, path: Path, verify: bool, precision: str, compute_units: str
) -> None:
    if precision not in {"fp32", "fp16", "int8", "mixed"}:
        raise ValueError("Core ML precision must be fp32, fp16, int8 or mixed")
    if compute_units not in {"cpu_only", "cpu_and_gpu", "cpu_and_ne", "all"}:
        raise ValueError("Core ML compute_units must be cpu_only, cpu_and_gpu, cpu_and_ne, or all")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite Core ML destination: {path}")
    if path.suffix != ".mlpackage":
        raise ValueError("Core ML destination must end in .mlpackage")
    if example_input.ndim != 4 or example_input.shape[0] != 1 or min(example_input.shape) < 1:
        raise ValueError("Core ML input must have fixed shape (1, channels, height, width)")
    if example_input.dtype != torch.float32 or not torch.isfinite(example_input).all():
        raise ValueError("Core ML input must contain finite FP32 values")
    minimum = 15 if precision in {"int8", "mixed"} else 12
    if verify and (
        platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or int(platform.mac_ver()[0].split(".")[0]) < minimum
    ):
        raise RuntimeError(
            f"Core ML verification requires Apple Silicon macOS {minimum}+; use verify=False for unverified export"
        )
    if any(
        tensor.is_floating_point() and tensor.dtype != torch.float32
        for tensor in (*model.parameters(), *model.buffers())
    ):
        raise ValueError("Core ML export requires FP32 model parameters and buffers")
    if not verify:
        warnings.warn("Core ML inference was not checked (verify=False). Only tracing is verified.", stacklevel=3)


def _save_package(ct: ModuleType, model: Any, path: Path, precision: str) -> None:
    if precision in {"fp32", "fp16"}:
        model.save(str(path))
        return
    mixed = precision == "mixed"
    opt = ct.optimize.coreml
    config = opt.OpLinearQuantizerConfig(dtype="int8", weight_threshold=512)
    overrides = {}
    if mixed:
        weights = opt.get_weights_metadata(model, weight_threshold=512)
        # Keep small filters at 8 bits, especially MobileOne's depthwise convolutions.
        cutoff = min(500_000, max((w.val.size for w in weights.values()), default=0))
        four = opt.OpLinearQuantizerConfig(dtype="int4", weight_threshold=512)
        overrides = {name: four for name, w in weights.items() if w.val.size >= cutoff}
    result = opt.linear_quantize_weights(model, opt.OptimizationConfig(global_config=config, op_name_configs=overrides))
    spec = result.get_spec()
    block = next(iter(spec.mlProgram.functions["main"].block_specializations.values()))
    types = set()
    for op in block.operations:
        if op.type != "constexpr_blockwise_shift_scale":
            continue
        dtype = op.inputs["data"].arguments[0].value.type.tensorType.dataType
        types.add(dtype)
        if dtype == ct.proto.MIL_pb2.INT4 and "offset" not in op.inputs:
            # An explicit zero keeps INT4 convolutions on the fast CPU path on macOS 15.
            offset = op.inputs["offset"].arguments.add().value
            offset.type.CopyFrom(op.inputs["scale"].arguments[0].value.type)
            tensor = offset.type.tensorType
            tensor.dataType = dtype
            count = prod(dim.constant.size for dim in tensor.dimensions)
            offset.immediateValue.tensor.bytes.values = bytes((count + 1) // 2)
    if ct.proto.MIL_pb2.INT8 not in types or (mixed and ct.proto.MIL_pb2.INT4 not in types):
        raise ValueError("No eligible weights for the requested compression")
    ct.utils.save_spec(spec, str(path), weights_dir=result.weights_dir)


@torch.no_grad()
def export_coreml(
    model: nn.Module,
    example_input: torch.Tensor,
    path: str | Path,
    *,
    verify: bool = True,
    precision: str = "fp32",
    compute_units: str = "cpu_only",
) -> Path:
    """Save a new ML Program package from a batch-one, FP32 NCHW tensor.

    The model must return FP32 logits shaped (1, classes). Uses an independent CPU
    evaluation copy; the caller's model and input are untouched. Checks tracing on
    the example, zeros and deterministic random input. By default, also requires
    actual Core ML prediction parity on Apple Silicon macOS 12+. FP32 uses strict
    logit tolerances. FP16 requires the same top-1 class and bounds absolute softmax
    error at 0.01 for folded models and 0.005 otherwise. Supported branches are folded
    in FP32 before conversion. Inputs and outputs remain FP32. compute_units selects
    the verification runtime: cpu_only, cpu_and_gpu, cpu_and_ne (macOS 13+), or all.
    On macOS 15+ or iOS 18+, int8 and mixed store eligible weights at 8 or 4/8 bits
    with FP16 computation. They bound total variation at 0.05 per input.
    verify=False explicitly permits unverified conversion. The destination must end in .mlpackage
    and its parent must exist. Existing paths are refused; failures leave them intact.

    Validated architectures: ResNet18 and MobileOne-S0, including reparameterized models.

    Returns:
        The saved package path.

    Raises:
        ValueError: Incompatible input, model or output.
        ImportError: Missing coremltools.
        FileExistsError: Existing destination.
        RuntimeError: Tracing/conversion/verification failure or unavailable runtime.
    """
    path = Path(path)
    _check_input(model, example_input, path, verify, precision, compute_units)
    try:
        import coremltools as ct  # ty: ignore[import-not-found]  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Install the optional Core ML dependencies: pip install 'pylocron[coreml]' (Python 3.11-3.13)"
        ) from exc

    model = copy.deepcopy(model).cpu().eval()
    images = example_input.detach().cpu().clone()
    samples = (
        images,
        torch.zeros_like(images),
        torch.rand(images.shape, dtype=torch.float32, device="cpu", generator=torch.Generator().manual_seed(0)),
    )
    references = []
    for sample in samples:
        output = model(sample.clone())
        if (
            not isinstance(output, torch.Tensor)
            or output.ndim != 2
            or output.shape[0] != 1
            or output.shape[1] < 1
            or output.dtype != torch.float32
        ):
            raise ValueError("Core ML classifier must return FP32 logits with shape (1, classes)")
        references.append(output.detach().clone())
    if folded := _can_fold(model):
        model.reparametrize()
    try:
        traced = torch.jit.trace(model, images.clone(), check_trace=False)
        for index, (sample, expected) in enumerate(zip(samples, references, strict=True)):
            _check_prediction(traced(sample.clone()), expected, "Tracing", index)
    except Exception as exc:
        raise RuntimeError(f"Core ML tracing failed: {exc}") from exc
    compressed = precision in {"int8", "mixed"}
    with TemporaryDirectory(dir=path.parent) as directory:
        candidate = Path(directory) / path.name
        try:
            converted = ct.convert(
                traced,
                source="pytorch",
                convert_to="mlprogram",
                inputs=[ct.TensorType(name="images", shape=tuple(images.shape), dtype=np.float32)],
                outputs=[ct.TensorType(name="logits", dtype=np.float32)],
                compute_precision=ct.precision.FLOAT32 if precision == "fp32" else ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_ONLY,
                minimum_deployment_target=ct.target.iOS18 if compressed else ct.target.iOS15,
                skip_model_load=True,
            )
            _save_package(ct, converted, candidate, precision)
        except Exception as exc:
            raise RuntimeError(f"Core ML conversion failed: {exc}") from exc
        if verify:
            try:
                stage = f"Core ML {compute_units.upper()}"
                runtime = ct.models.MLModel(str(candidate), compute_units=ct.ComputeUnit[compute_units.upper()])
                for index, (sample, expected) in enumerate(zip(samples, references, strict=True)):
                    actual = torch.from_numpy(runtime.predict({"images": sample.numpy()})["logits"])
                    _check_prediction(
                        actual, expected, stage, index, fp16=precision == "fp16", folded=folded, compressed=compressed
                    )
            except Exception as exc:
                raise RuntimeError(f"Core ML runtime verification failed: {exc}") from exc
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite Core ML destination: {path}")
        candidate.rename(path)
    return path
