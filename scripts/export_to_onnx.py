# Copyright (C) 2022-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""
Holocron model ONNX export
"""

import argparse
import inspect
import os
from copy import deepcopy
from itertools import chain, islice, starmap, zip_longest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torchvision.datasets.folder import IMG_EXTENSIONS

from holocron import models
from holocron.experiments import evaluation_transform
from holocron.models.checkpoints import Checkpoint
from holocron.models.utils import _can_fold, _check_probabilities  # noqa: PLC2701

_RTOL, _ATOL = 1e-3, 3e-5


def _outputs(prediction):
    if isinstance(prediction, torch.Tensor):
        return {"logits": prediction}
    return {f"{key}_{idx}": value for idx, detection in enumerate(prediction) for key, value in detection.items()}


def _detection_order(actual, expected, labels, expected_labels):
    order, owners = [-1] * len(actual), [-1] * len(expected)
    for idx in range(len(actual)):
        # Revisit ambiguous matches rather than consuming a later record's only match.
        pending, parents = [idx], {}
        for candidate in pending:
            distance = ((expected - actual[candidate]).abs() / (_ATOL + _RTOL * expected.abs())).amax(dim=1)
            matches = ((distance <= 1) & (expected_labels == labels[candidate])).nonzero()
            for match in sorted(matches.flatten().tolist(), key=lambda match: owners[match] >= 0):
                if match in parents:
                    continue
                parents[match] = candidate
                if owners[match] < 0:
                    current = match
                    while current >= 0:
                        record = parents[current]
                        previous = order[record]
                        order[record] = current
                        owners[current] = record
                        current = previous
                    break
                pending.append(owners[match])
            else:
                continue
            break
        else:
            raise AssertionError("No matching box/score/label record")
    return torch.tensor(order, dtype=torch.long)


def _match_detections(outputs, reference):
    # Match complete records: tied scores and coordinate round-off can change their order.
    for name, boxes in list(outputs.items()):
        if not name.startswith("boxes_"):
            continue
        if boxes.shape != reference[name].shape:
            raise AssertionError(f"Detection counts differ for {name!r}")
        fields = [key + name[5:] for key in ("boxes", "scores", "labels")]
        expected = torch.cat((reference[name], reference[fields[1]][:, None]), dim=1)
        actual = torch.cat((boxes, outputs[fields[1]][:, None]), dim=1)
        indices = _detection_order(actual, expected, outputs[fields[2]], reference[fields[2]])
        for field in fields:
            reference[field] = reference[field][indices]


def calibration_subset(groups):
    # Interleave directories so one class cannot fill the whole calibration set.
    rng = Random(663)  # noqa: S311 -- reproducible calibration subset

    def sample(key, items):
        group = list(items)
        rng.shuffle(group)
        return [(key, item) for item in group[:100]]

    groups = list(starmap(sample, groups))
    rng.shuffle(groups)
    return islice((item for row in zip_longest(*groups) for item in row if item is not None), 100)


def _calibration(root, size, config=None):
    root = Path(root)
    if root.suffix.lower() == ".npy":
        yield from (torch.from_numpy(image[None]) for image in np.load(root, mmap_mode="c"))
        return
    # Flat class directories can themselves be named train, val or test.
    train = root / "train"
    split = train.is_dir() and any((root / name).is_dir() for name in ("val", "validation", "test"))
    if split and not any(path.is_dir() for path in train.iterdir()):
        if not any(path.name.lower().endswith(IMG_EXTENSIONS) for path in train.iterdir()):
            raise ValueError("Empty calibration training split")
        print("Treating flat folders as classes. For separate splits, pass the training directory itself.")
        split = False
    if split:
        root = root.resolve() / "train"
    if isinstance(config, Checkpoint):
        transform = config.transforms()
    else:
        print("Assuming Imagenette normalization. For custom preprocessing, pass an FP32 NCHW .npy file.")
        transform = evaluation_transform(max(size) + 8, size)

    def fail(error):
        raise error

    def groups():
        seen = set()
        for parent, dirs, names in os.walk(root, onerror=fail, followlinks=True):
            folder = Path(parent).resolve(strict=True)
            if split and not folder.is_relative_to(root):
                raise ValueError(f"Directory escapes training split: {parent}")
            if folder in seen:
                dirs.clear()
                continue
            seen.add(folder)
            dirs.sort()
            files = sorted(name for name in names if name.lower().endswith(IMG_EXTENSIONS))
            if files:
                yield folder, files

    for folder, name in calibration_subset(groups()):
        path = folder / name
        if split and not path.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"Image escapes training split: {path}")
        with Image.open(path) as image:
            yield transform(image.convert("RGB")).unsqueeze(0)


def _batches(calibration, shape):
    for batch in calibration:
        if (
            not isinstance(batch, torch.Tensor)
            or batch.shape != shape
            or batch.device.type != "cpu"
            or batch.dtype != torch.float32
            or not torch.isfinite(batch).all()
        ):
            raise ValueError(f"Expected finite FP32 CPU calibration batches of shape {tuple(shape)}")
        yield batch


def _quantize(source, calibration, target):
    import onnx  # noqa: PLC0415
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static  # noqa: PLC0415

    class Reader(CalibrationDataReader):
        feeds = ({"images": batch.numpy()} for batch in calibration)

        def get_next(self):
            return next(self.feeds, None)

    result = source.with_name("int8.onnx")
    x86 = target == "x86_64"
    quantize_static(
        source,
        result,
        Reader(),
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=x86,
        activation_type=QuantType.QUInt8 if x86 else QuantType.QInt8,
        op_types_to_quantize=["Conv", "Gemm", "MatMul", "Add", "Relu", "GlobalAveragePool", "MaxPool"],
    )
    graph = onnx.load(result).graph
    if not any(w.data_type == onnx.TensorProto.INT8 and len(w.dims) > 1 for w in graph.initializer) or not any(
        node.op_type == "QuantizeLinear" for node in graph.node
    ):
        raise ValueError("No static INT8 weights and activations were produced")
    return result


def _verify(candidate, samples, references, *, int8=False):
    import onnx  # noqa: PLC0415
    import onnxruntime  # noqa: PLC0415

    onnx.checker.check_model(str(candidate))
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(candidate), sess_options=options, providers=["CPUExecutionProvider"])
    for idx, (sample, reference) in enumerate(zip(samples, references, strict=True)):
        outputs = dict(
            zip(reference, map(torch.from_numpy, session.run(None, {"images": sample.numpy()})), strict=True)
        )
        _match_detections(outputs, reference)
        for name, expected in reference.items():
            actual = outputs[name]
            if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
                raise ValueError(f"Non-finite values in output {name!r} on verification input {idx}")
            if int8:
                _check_probabilities(actual, expected, 0.15)
                continue
            floating = expected.is_floating_point()
            torch.testing.assert_close(
                actual,
                expected,
                rtol=_RTOL if floating else 0,
                atol=_ATOL if floating else 0,
                msg=lambda message, name=name, idx=idx: f"Output {name!r}, verification input {idx}: {message}",
            )


def export_model(model, images, path, *, precision="fp32", target=None, calibration=None):
    """Export a fixed-shape CPU model and check ONNX Runtime predictions.

    INT8 requires a classifier, a target CPU and an iterable of preprocessed FP32
    CPU batches matching images. Inputs and outputs remain FP32. Checks the
    FP32 graph first, then limits total variation to 0.15 on up to three calibration batches.
    Incompatible options and non-finite outputs raise ValueError.
    """
    with TemporaryDirectory(dir=Path(path).parent) as directory:
        export_graphs(model, images, Path(directory), precision, target, calibration).replace(path)


@torch.inference_mode()
def export_graphs(model, images, directory, precision, target, calibration):
    # Keep the verified FP32 baseline when building a deployment bundle.
    probes = ()
    if precision == "int8":
        if target not in {"arm64", "x86_64"} or calibration is None:
            raise ValueError("INT8 requires calibration data and an arm64 or x86_64 target")
        if images.dtype != torch.float32 or images.device.type != "cpu" or not torch.isfinite(images).all():
            raise ValueError("INT8 export expects finite FP32 CPU inputs")
        batches = _batches(calibration, images.shape)
        # Snapshot before advancing a reader that may reuse its storage.
        probes = tuple(batch.clone() for batch in islice(batches, 3))
        if not probes:
            raise ValueError("Expected at least one calibration batch")
    elif precision != "fp32" or target is not None or calibration is not None:
        raise ValueError("Use fp32 without calibration or int8 with calibration and a target")
    if fold := _can_fold(model):
        model = deepcopy(model)
    model.eval()
    noise = torch.rand(images.shape, dtype=images.dtype, device="cpu", generator=torch.Generator().manual_seed(0))
    samples = (images, torch.zeros_like(images), noise, *probes)
    references = [_outputs(model(sample)) for sample in samples]
    if precision == "int8":
        logits = references[0].get("logits")
        if logits is None or logits.ndim != 2 or logits.dtype != torch.float32:
            raise ValueError("INT8 export expects FP32 classification logits")
    if hasattr(model, "to_deploy"):
        model = model.to_deploy()
    elif fold:
        model.reparametrize()
    candidate = directory / "model.onnx"
    torch.onnx.export(
        model,
        images,
        candidate,
        export_params=True,
        opset_version=20,
        dynamo=False,
        input_names=["images"],
        output_names=list(references[0]),
    )
    _verify(candidate, samples, references)
    if probes:
        candidate = _quantize(candidate, chain(probes, batches), target)
        _verify(candidate, probes, references[-len(probes) :], int8=True)
    return candidate


def main(args):
    info = models.get_model_info(args.arch)
    task = info.task
    precision = getattr(args, "precision", "fp32")
    calibration = getattr(args, "calibration", None)
    if precision == "int8" and (task != "classification" or args.batch_size != 1):
        raise ValueError("INT8 image calibration requires a batch-one classifier")
    factory = getattr(getattr(models, task), args.arch)
    kwargs = {} if args.in_channels == 3 else {"in_channels": args.in_channels}
    if "pretrained_backbone" in inspect.signature(factory).parameters:
        kwargs["pretrained_backbone"] = False
    if args.num_classes is not None:
        kwargs["num_classes"] = args.num_classes
    pretrained = args.pretrained and args.checkpoint is None
    if pretrained and task == "classification":
        if not info.pretrained:
            raise ValueError(f"No pretrained weights available for {args.arch}")
        if args.num_classes is not None and (weights := models.list_checkpoints(args.arch)):
            matches = [c for c in weights if len(c.meta.categories) == args.num_classes]
            if len(matches) != 1:
                raise ValueError("No unique pretrained checkpoint for this class count")
            kwargs["checkpoint"] = matches[0]
    model = models.get_model(args.arch, pretrained=pretrained, **kwargs).eval()
    if args.checkpoint is not None:
        state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict.get("model", state_dict), strict=True)
    shape = (args.batch_size, args.in_channels, args.height, args.width)
    if precision == "int8" and calibration is not None:
        config = getattr(model, "default_cfg", None) if pretrained else None
        calibration = _calibration(calibration, shape[-2:], config)
    images = torch.rand(shape)
    export_model(
        model, images, args.path, precision=precision, target=getattr(args, "target", None), calibration=calibration
    )
    check = "calibration checks passed" if precision == "int8" else "outputs match PyTorch on three inputs"
    print(f"Exported {args.path} ({precision}). ONNX Runtime CPU {check}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Holocron model ONNX export", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("arch", choices=models.list_models(), help="Architecture to use")
    parser.add_argument("--precision", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--target", choices=("arm64", "x86_64"), help="INT8 CPU target")
    parser.add_argument(
        "--calibration",
        type=Path,
        help="INT8 calibration from a train/val dataset, RGB directory (up to 100 images) or FP32 NCHW .npy file",
    )
    parser.add_argument("--height", type=int, default=224, help="The height of the input image")
    parser.add_argument("--width", type=int, default=224, help="The width of the input image")
    parser.add_argument("--in-channels", type=int, default=3, help="The number of channels of the input image")
    parser.add_argument("--batch-size", type=int, default=1, help="The batch size used for the model")
    parser.add_argument("--num-classes", type=int, default=None, help="Override the model's number of output classes")
    parser.add_argument("--path", type=str, default="./model.onnx", help="The path of the output file")
    parser.add_argument("--checkpoint", type=str, default=None, help="The checkpoint to restore")
    parser.add_argument(
        "--pretrained", dest="pretrained", help="Use pre-trained models from the modelzoo", action="store_true"
    )
    args = parser.parse_args()

    main(args)
