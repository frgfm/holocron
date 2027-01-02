# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Export the compact document checkpoint to a CPU ONNX bundle."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from references.classification._fonts import _sha256
from references.recognition.ocr import DocumentOCR
from references.recognition.page_detection import detector_sample, patch
from references.recognition.runtime import fit, ink, rectified_strip
from synthetic.documents.corpus import Corpus


class _Samples(CalibrationDataReader):
    def __init__(self, examples):
        self.items = iter(examples)

    def get_next(self):
        return next(self.items, None)


def _compact_names(path):
    # Export adds the full module path to each internal edge. Preserve the
    # input and output contracts, which are the only names the runtime uses.
    model = onnx.load(path)
    graph = model.graph
    names = {t.name: t.name for t in (*graph.input, *graph.output)}

    def short(key):
        return names.setdefault(key, f"t{len(names)}") if key else ""

    for node in graph.node:
        node.ClearField("name")
        node.input[:] = [short(k) for k in node.input]
        node.output[:] = [short(k) for k in node.output]
    for tensor in (*graph.initializer, *graph.value_info):
        tensor.name = short(tensor.name)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def calibration(corpus):
    rng = random.Random(127)  # noqa: S311
    pages = next(corpus.windows(rng))
    detector, reader = [], []
    for page in pages:
        sample = detector_sample(page, 1280)
        detector.append({"images": np.stack([patch(sample, rng)[:1] for _ in range(6)])})
        for quad in rng.choices(page.quads, k=6):
            a = fit(ink(rectified_strip(page.image, quad)))[0]
            reader.append({
                "images": 1 - a[None, None].astype(np.float32) / 127.5,
                "lengths": np.array([a.shape[1] // 4], np.int64),
            })
    return {"detector": detector, "reader": reader}


def export(checkpoint, output, corpus=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    net = DocumentOCR(checkpoint)
    if net.metadata["format"] >= 3 and corpus is not None:
        raise ValueError("export the mixed detector in full precision without --corpus")
    samples = {}
    if corpus is not None:
        data = Corpus(corpus)
        if net.metadata["corpus_sha256"] != data.recipe["pages_sha256"]:
            raise ValueError("calibrate on the original synthetic training corpus")
        samples = calibration(data)
    output.parent.mkdir(exist_ok=True, parents=True)
    inputs = {
        "detector": ({"images": torch.zeros(1, 1, 160, 320)}, {"images": {0: "batch", 2: "height", 3: "width"}}),
        "reader": (
            {"images": torch.ones(2, 1, 32, 256), "lengths": torch.tensor([64, 40])},
            {"images": {0: "batch", 3: "width"}, "lengths": {0: "batch"}},
        ),
        "layout": ({"lines": torch.zeros(3, 10)}, {"lines": {0: "count"}}),
    }
    if net.metadata["format"] >= 3:
        inputs["direction"] = ({"images": torch.zeros(2, 1, 16, 96)}, {"images": {0: "batch"}})
    if net.metadata.get("router"):
        inputs["router"] = ({"images": torch.zeros(1, 1, 128, 128), "aspect": torch.zeros(1)}, {})
    if net.metadata["format"] >= 5:
        inputs["reader"][0]["profile"] = torch.ones(3 if net.metadata["format"] == 6 else 1)
    with TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        for name, (example, axes) in inputs.items():
            dest = bundle / (name + ".onnx")
            path = Path(tmp) / dest.name if name in samples else dest
            torch.onnx.export(
                getattr(net, name),
                tuple(example.values()),
                path,
                dynamo=False,
                opset_version=20,
                input_names=list(example),
                output_names=["regions", "oriented", "codes"]
                if name == "detector" and net.metadata["format"] >= 4
                else None,
                dynamic_axes=axes,
            )
            if name in samples:
                quantize_static(
                    path,
                    dest,
                    _Samples(samples[name]),
                    quant_format=QuantFormat.QOperator,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                )
            _compact_names(dest)
        meta = {key: net.metadata[key] for key in ("format", "alphabet", "roles", "parameters", "external_groups")}
        meta["checkpoint_sha256"] = _sha256(checkpoint)
        if "scene_order" in net.metadata:
            meta["scene_order"] = net.metadata["scene_order"]
        meta.update({
            key: True for key in ("register", "signs", "rectify", "router", "fine_print") if net.metadata.get(key)
        })
        (bundle / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, help="calibrate int8 convolutions using the training pages.jsonl")
    args = parser.parse_args()
    torch.set_num_threads(1)
    export(args.checkpoint, args.output, args.corpus)
