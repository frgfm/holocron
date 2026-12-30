# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Export an upright or mixed-direction OCR checkpoint as flexible Core ML programs."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from references.classification._fonts import _sha256
from references.recognition.ocr import DocumentOCR
from references.recognition.page_detection import MixedDetector


class AlignedUp(torch.nn.Module):
    """Join aligned detector features without tracing the U-Net's dynamic crop."""

    def __init__(self, stage):
        super().__init__()
        self.upsample = stage.upsample
        self.block = stage.block

    def forward(self, skip, features):
        return self.block(torch.cat((skip, self.upsample(features)), dim=1))


class SceneDetector(torch.nn.Module):
    """Share the encoder and run only the required text branches."""

    def __init__(self, model, image):
        super().__init__()
        first, second, features, _ = model.shared(image)
        self.net = torch.jit.trace_module(model, {"shared": image, "upright": (first, second)}, check_trace=False)
        self.angles = torch.jit.trace(model.oriented, features, check_trace=False)

    def forward(self, images: torch.Tensor, skip: torch.Tensor):
        first, second, features, codes = self.net.shared(images)
        # -1 upright, 0 both, 1 rotated, 2 codes only. Keep the output names stable.
        angles = self.angles(features) if torch.abs(skip[0] - 0.5) < 1 else codes * 0
        normal = self.net.upright(first, second) if skip[0] < 0.5 else codes[:, :3] * 0
        return normal, angles, codes


class Street(torch.nn.Module):
    """Trace the camera branches without the page, plate and receipt paths."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, images, lengths=None):
        return self.net.detect(images)[2:] if lengths is None else self.net(images, lengths, (0, 3.55, 0))


class Paper(Street):
    """Specialize the same detector for upright pages without computing the angle map."""

    def forward(self, images):
        first, second, _, codes = self.net.shared(images)
        return self.net.upright(first, second), codes


def align_decoder(detector):
    """Skip dynamic cropping for inputs padded to multiples of eight."""
    # Pixel unshuffle and two pools divide the dimensions by eight, so each
    # 2x upsample already matches its skip, including at the band edges.
    branches = (detector.base[1], detector.oriented) if isinstance(detector, MixedDetector) else (detector[1],)
    for unet in branches:
        unet.decoder = torch.nn.ModuleList(AlignedUp(stage) for stage in unet.decoder).eval()


def pack_reader(reader, threshold):
    """Run compatible base and low-rank projections in one convolution.

    Returns:
        An inference copy with all recognition profiles.
    """
    reader = deepcopy(reader)
    base = reader.base
    layers = iter(reader.adjust)

    def pack(conv):
        correction = next(layers)
        down = correction.down
        plate = getattr(correction, "plate", None)
        if plate and correction.up.weight.numel() + plate.up.weight.numel() < threshold:
            correction.register_buffer("joint", torch.cat((correction.up.weight, plate.up.weight), 1))
        # Preserve the quantization decision for the existing print and receipt filters.
        n, m = conv.weight.numel(), down.weight.numel()
        if n + m >= threshold and min(n, m) < threshold:
            return conv
        if plate:
            down.weight = torch.nn.Parameter(torch.cat((down.weight, plate.down.weight)))
            down.out_channels += plate.down.out_channels
            plate.down = None
        conv.weight = torch.nn.Parameter(torch.cat((conv.weight, down.weight)))
        conv.bias = torch.nn.Parameter(torch.nn.functional.pad(conv.bias, (0, down.out_channels)))
        conv.out_channels += down.out_channels
        correction.down = None
        return conv

    for block in (base.encoder, *base.context):
        for i in range(0, len(block), 3):
            block[i] = pack(torch.nn.utils.fuse_conv_bn_eval(block[i], block[i + 1]))
            block[i + 1] = torch.nn.Identity()
    base.head = pack(base.head)
    return reader


@torch.inference_mode()
def export(checkpoint: Path, output: Path, *, ios18: bool = False) -> None:
    import coremltools as ct  # ty: ignore[import-not-found]  # noqa: PLC0415
    import coremltools.optimize.coreml as opt  # ty: ignore[import-not-found]  # noqa: PLC0415

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    net = DocumentOCR(checkpoint)
    version = net.metadata["format"]
    if ios18 and not net.metadata.get("signs"):
        raise ValueError("--ios18 needs a sign checkpoint")
    align_decoder(net.detector)

    batch = ct.RangeDim(1, 16, default=1)
    rng = torch.Generator().manual_seed(610)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "Models"
        folder.mkdir()

        def convert(name, inputs, outputs, examples):
            source = {"camera": "detector", "paper": "detector", "short": "reader"}.get(name, name)
            model = getattr(net, source)
            deployed = pack_reader(model, 512) if source == "reader" and version >= 5 else model
            if source != name:
                branch = Paper if name == "paper" else Street
                model, deployed = branch(model), branch(deployed)
            if name == "router":
                # Fold the non-affine norms explicitly. Tracing them directly
                # can change the decision even on uniformly white inputs.
                deployed = deepcopy(model)
                layers = deployed.features
                for i in (0, 4):
                    layers[i] = torch.nn.utils.fuse_conv_bn_eval(layers[i], layers[i + 1])
                    layers[i + 1] = torch.nn.Identity()
            # Keep the small decision graphs in FP32. Reduced precision can
            # give the router a large score on a uniformly white thumbnail.
            full = name in {"layout", "router"}
            if name == "detector" and net.metadata.get("signs"):
                traced = torch.jit.script(SceneDetector(model, examples[0][0]))
                inputs.append(ct.TensorType("skip", shape=(1,), dtype=np.float32))
                examples = [(*args, torch.tensor([flag])) for args in examples for flag in (-1.0, 0.0, 1.0, 2.0)]
            else:
                traced = torch.jit.trace(deployed, examples[0], check_trace=False)
            program = ct.convert(
                traced,
                inputs=inputs,
                outputs=[ct.TensorType(key, dtype=np.float32) for key in outputs],
                minimum_deployment_target=ct.target.iOS17,
                compute_precision=ct.precision.FLOAT32 if full else ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_ONLY,
            )
            if not full:
                # Keep small sign projections in FP16 without changing fusion.
                threshold = 8192 if source == "reader" and net.metadata.get("signs") else 512
                quantizer = opt.OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=threshold)
                program = opt.linear_quantize_weights(program, config=opt.OptimizationConfig(global_config=quantizer))
            destination = Path(tmp) if ios18 and source == "reader" else folder
            path = destination / f"{name}.mlpackage"
            program.save(str(path))
            saved = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
            for args in examples:
                results = saved.predict({i.name: a.numpy() for i, a in zip(inputs, args, strict=True)})
                expected = model(*args[:1]) if name == "detector" else model(*args)
                if name == "detector" and len(args) == 2:
                    flag = args[1].item()
                    normal, angles, codes = expected
                    expected = normal if flag <= 0 else codes[:, :3] * 0, angles if flag in {0, 1} else codes * 0, codes
                for key, tensor in zip(outputs, expected if isinstance(expected, tuple) else (expected,), strict=True):
                    value = results[key]
                    if value.shape != tuple(tensor.shape) or not np.isfinite(value).all():
                        raise ValueError(f"invalid {name} output {key}")
                    error = np.abs(value - tensor.numpy()).mean()
                    if error > (0.001 if full else 0.25):
                        raise ValueError(f"{name} mean absolute error {error}")
                    print(name, key, value.shape, float(error))

        convert(
            "detector",
            [
                ct.TensorType(
                    "images", shape=(1, 1, ct.RangeDim(8, 1536, default=256), ct.RangeDim(8, 1536, default=320))
                )
            ],
            ["regions", "oriented", "codes"][: version - 1],
            [(torch.rand(1, 1, h, w, generator=rng),) for h, w in [(256, 320), (320, 192)]],
        )
        if version >= 3:
            convert(
                "direction",
                [ct.TensorType("images", shape=(ct.RangeDim(1, 128, default=16), 1, 16, 96))],
                ["logits"],
                [(torch.rand(n, 1, 16, 96, generator=rng),) for n in (16, 1, 53)],
            )
        profiles = 3 if version == 6 else int(version == 5)
        lengths = [[128], [93, 80, 40]]
        modes = list(torch.eye(profiles + 1)[:, :profiles])
        if version == 6:
            lengths += [[40], [46, 31]]
            if net.metadata.get("signs"):
                lengths.extend(([36, 27], [28, 20]))
                modes.extend(torch.tensor([0.0, strength, 0.0]) for strength in (4.0, 3.55))
            if net.metadata.get("keys"):
                lengths.extend(([12, 8], [12]))
                modes.extend(torch.tensor([0.0, 0.0, gain]) for gain in (-0.62, -0.7))

        def reader(name, width, rows, profiles=0):
            inputs = [
                ct.TensorType("images", shape=(batch, 1, 32, ct.RangeDim(4, 4104, default=width))),
                ct.TensorType("lengths", shape=(batch,), dtype=np.int32),
            ]
            samples = [
                (torch.rand(len(row), 1, 32, row[0] * 4, generator=rng) * 2 - 1, torch.tensor(row, dtype=torch.int32))
                for row in rows
            ]
            if profiles:
                inputs.append(ct.TensorType("profile", shape=(profiles,), dtype=np.float32))
                samples = [(*args, mode) for args, mode in zip(samples, modes, strict=True)]
            convert(name, inputs, ["logp"], samples)

        reader("reader", 512, lengths, profiles)
        convert(
            "layout",
            [ct.TensorType("lines", shape=(ct.RangeDim(1, 512, default=5), 10))],
            ["roles", "scores"],
            [(torch.rand(n, 10, generator=rng),) for n in (5, 1, 29)],
        )
        if net.metadata.get("router"):
            convert(
                "router",
                [ct.TensorType("images", shape=(1, 1, 128, 128)), ct.TensorType("aspect", shape=(1,))],
                ["score"],
                [
                    (torch.ones(1, 1, 128, 128), torch.zeros(1)),
                    (torch.rand(1, 1, 128, 128, generator=rng), torch.tensor([0.6])),
                ],
            )
        info = {key: net.metadata[key] for key in ("alphabet", "roles", "parameters")}
        if version >= 3:
            info.update(format=version, scene_order=net.metadata["scene_order"])
        if "sign_votes" in net.metadata:
            info["sign_votes"] = net.metadata["sign_votes"]
        info.update({
            key: True
            for key in ("register", "signs", "rectify", "router", "keys", "scored", "glyph_scores", "fine_print")
            if net.metadata.get(key)
        })
        if ios18:

            def specialize(name, sizes, examples, plane):
                shapes = [(1, 1, h, w) for w, h in sorted(sizes)]
                samples = [(torch.rand(1, 1, h, w, generator=rng),) for w, h in examples]
                shape = ct.EnumeratedShapes(shapes, default=samples[0][0].shape)
                convert(name, [ct.TensorType("images", shape=shape)], [plane, "codes"], samples)

            # Compile common photo and video aspect ratios. The original detector
            # remains available for arbitrary sizes, mixed pages and receipts.
            sizes = {(1280, n) for n in (136, 240, 304, 384, 432, 480)}
            for side in (1280, 992, 688, 448):
                for ratio in (1, 3 / 4, 9 / 16, 2 / 3, 1 / 2):
                    other = (round(side * ratio) + 7) // 8 * 8
                    sizes.update(((side, other), (other, side)))
            specialize("camera", sizes, [(1280, 432), (448, 256)], "oriented")
            # Share the reader's convolution weights. The short function needs
            # neither receipt nor plate projections on street words.
            reader("short", 96, [[24] * 16, [24]])
            desc = ct.utils.MultiFunctionDescriptor()
            for name in ("reader", "short"):
                desc.add_function(str(Path(tmp) / f"{name}.mlpackage"), "main", "main" if name == "reader" else name)
            desc.default_function_name = "main"
            ct.utils.save_multifunction(desc, str(folder / "reader.mlpackage"))
            if info.get("fine_print"):
                sizes = {(w, 1152) for w in range(256, 1025, 64)}
                sizes.update((448, h) for h in range(640, 1152, 128))
                sizes.update((w, h) for w in range(512, 705, 64) for h in (640, 768))
                specialize("paper", sizes, [(448, 896), (768, 1152)], "regions")
                info["paper"] = True
            info["accelerated"] = True
        info["checkpoint_sha256"] = _sha256(checkpoint)
        (folder / "ocr.json").write_text(json.dumps(info, ensure_ascii=False) + "\n", encoding="utf-8")
        folder.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--ios18", action="store_true", help="specialize the sign paths for iOS 18 or macOS 15 and later"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    export(args.checkpoint, args.output, ios18=args.ios18)
