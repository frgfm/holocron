# Copyright (C) 2026-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Export a completed classification trial into a frozen deployment bundle."""

import argparse
import hashlib
import io
import json
import shutil
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from holocron.experiments import evaluation_preprocessing, evaluation_transform, sha256, write_json
from holocron.models import get_model
from holocron.models.coreml import export_coreml

if __package__:
    from .eval_deployment import preprocess, safe_path
    from .export_to_onnx import calibration_subset, export_graphs
    from .prepare_deployment import freeze_bundle, stage_bundle
else:
    from eval_deployment import preprocess, safe_path
    from export_to_onnx import calibration_subset, export_graphs
    from prepare_deployment import freeze_bundle, stage_bundle


def split_samples(records, name):
    split = records["data"]["splits"][name]
    samples = split["samples"]
    identity = hashlib.sha256(json.dumps(samples, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if not samples or any(
        expected != identity
        for expected in (split["sha256"], records["provenance"]["data"][name], records["result"]["dataset"][name])
    ):
        raise ValueError(f"{name.capitalize()} membership hash mismatch or empty split")
    if len({sample["path"] for sample in samples}) != len(samples):
        raise ValueError(f"Duplicate sample ID in {name}")
    return samples


def snapshot(root, records, name):
    samples = split_samples(records, name)
    splits = records["data"]["splits"]
    folder = "calibration" if name == "train" else name
    if name == "train":
        held_out = {s["sha256"] for key in splits if key != name for s in split_samples(records, key)}
        if any(s["sha256"] in held_out for s in samples):
            raise ValueError("Calibration split overlaps validation or test")
        # ImageFolder records classes in index order.
        samples = (s for _, s in calibration_subset(groupby(samples, itemgetter("class_index"))))
    directory = Path(splits[name]["root"])
    (root / folder).mkdir()
    for index, sample in enumerate(samples):
        source = safe_path(directory, sample["path"])
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sample["sha256"]:
            raise ValueError(f"{folder.capitalize()} image hash mismatch: {source}")
        stored = f"{folder}/{index:04d}{source.suffix}"
        (root / stored).write_bytes(raw)
        yield {"id": sample["path"], "path": stored, "label": sample["class_index"], "sha256": sample["sha256"]}, raw


@torch.inference_mode()
def export_trial(trial, destination, *, model=None, target=None, coreml=None):  # noqa: PLR0912, PLR0915 -- one verified handoff
    """Freeze the selected weights and validation membership; optionally supply an ordinary nn.Module.

    Returns:
        The completed deployment bundle directory.

    Raises:
        FileExistsError: If the destination already exists.
        ValueError: If trial records, hashes or evaluation preprocessing are unsupported or inconsistent.
    """
    trial, destination = Path(trial).resolve(), Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    records = {
        name: json.loads((trial / f"{name}.json").read_text()) for name in ("config", "data", "provenance", "result")
    }
    if any(record.get("schema_version") != 1 for record in records.values()):
        raise ValueError("Unsupported trial record version")
    config, data, provenance, result = (records[name] for name in ("config", "data", "provenance", "result"))
    if result["state"] != "completed" or result["exit_code"] != 0 or len(result["models"]) != 1:
        raise ValueError("Export requires a completed trial with one selected model")
    selected = result["models"][0]
    if selected["architecture"] != config["recipe"]["arch"]:
        raise ValueError("Trial architecture records differ")
    mapping = data["class_to_idx"]
    categories = sorted(mapping, key=mapping.get)
    if [mapping[name] for name in categories] != list(range(len(categories))) or mapping != result["dataset"][
        "class_to_index"
    ]:
        raise ValueError("Trial class mappings differ or are not contiguous")
    if target and coreml:
        raise ValueError("Choose either an ONNX target or Core ML compute units")
    prep = provenance.get("evaluation_preprocessing")
    if prep is None:
        raise ValueError(
            "Unsupported or ambiguous evaluation preprocessing; record a new trial with supported transforms"
        )
    transform = evaluation_transform(config["recipe"]["val_resize_size"], config["recipe"]["val_crop_size"])
    if evaluation_preprocessing(transform) != prep or selected["input_shape"] != prep["input_shape"]:
        raise ValueError("Unsupported or inconsistent evaluation preprocessing")

    with stage_bundle(destination) as root:
        checkpoint = root / "checkpoint.pth"
        shutil.copyfile(safe_path(trial, selected["checkpoint"]), checkpoint)
        if sha256(checkpoint) != selected["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint hash mismatch")
        # Keep the caller's parameters and buffers usable for autograd.
        with torch.inference_mode(False), torch.no_grad():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["epoch"] != selected["selected_epoch"]:
                raise ValueError("Selected checkpoint epoch mismatch")
            if model is None:
                model = get_model(selected["architecture"], pretrained=False, num_classes=len(categories))
            model = model.cpu().float().eval()
            model.load_state_dict(state["model"], strict=True)
        del state

        calibration = [s for s, _ in snapshot(root, records, "train")] if target else []
        samples = []
        reference = np.empty((len(data["splits"]["validation"]["samples"]), len(categories)), dtype=np.float32)
        for index, (sample, raw) in enumerate(snapshot(root, records, "validation")):
            with Image.open(io.BytesIO(raw)) as image:
                rgb = image.convert("RGB")
            images = transform(rgb).unsqueeze(0)
            if not np.array_equal(images.numpy(), preprocess(rgb, prep)):
                raise ValueError(f"Evaluation preprocessing differs from bundle replay: {sample['id']}")
            logits = model(images)
            if (
                not isinstance(logits, torch.Tensor)
                or logits.shape != (1, len(categories))
                or logits.dtype != torch.float32
            ):
                raise ValueError("Expected FP32 classification logits with shape (1, classes)")
            reference[index] = logits.numpy()[0]
            samples.append(sample)
            if index == 0:
                example = images

        if not np.isfinite(reference).all():
            raise ValueError("Reference logits must be finite")
        if coreml:
            cases = {}
            for precision in ("fp16", "int8", "mixed"):
                path = export_coreml(
                    model, example, root / f"{precision}.mlpackage", precision=precision, compute_units=coreml
                )
                cases[f"coreml-{precision}"] = {
                    "backend": "coreml",
                    "artifact": path.name,
                    "requested_precision": precision,
                    "compute_units": coreml.upper(),
                }
        else:
            batches = (torch.from_numpy(preprocess((root / s["path"]).read_bytes(), prep)) for s in calibration)
            export_graphs(model, example, root, "int8" if target else "fp32", target, batches if target else None)
            cases = {
                "onnx-fp32": {"backend": "onnx", "artifact": "model.onnx", "requested_precision": "fp32", "threads": 1}
            }
            if target:
                cases["onnx-int8"] = {
                    **cases["onnx-fp32"],
                    "artifact": "int8.onnx",
                    "requested_precision": "int8",
                    "reduce_range": target == "x86_64",
                }
        write_json(root / "trial.json", records)
        freeze_bundle(
            root,
            {**prep, "categories": categories, "samples": samples},
            cases,
            reference,
            {"checkpoint": checkpoint.name, "provenance": "trial.json"},
            calibration=calibration,
            baseline="coreml-fp16" if coreml else "onnx-fp32" if target else None,
        )
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="Completed classification trial directory")
    parser.add_argument("output", type=Path, help="New bundle directory; never overwritten")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--target", choices=("arm64", "x86_64"), help="Add INT8 using the recorded training split")
    group.add_argument(
        "--coreml",
        choices=("all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"),
        help="Compare FP16, INT8 and mixed Core ML weights",
    )
    args = parser.parse_args()
    print(export_trial(args.trial, args.output, target=args.target, coreml=args.coreml))
