# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Learn when to apply the thermal receipt reader."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from holocron.trainer import resolve_device
from references.classification._fonts import _sha256
from references.recognition.page_detection import ReceiptRouter
from synthetic.documents.corpus import Corpus


def _examples(corpora):
    for corpus in corpora:
        for page in map(corpus._read, corpus.offsets):
            thumb = page.image.resize((256, 256), Image.Resampling.BILINEAR)
            yield np.asarray(thumb), page.image.size, page.layout in {"receipt", "register"}


def _fit(images, sizes, labels, device, steps, seed):
    if not labels.any() or labels.all():
        raise ValueError("include receipts and non-receipt pages")
    torch.manual_seed(seed)
    model = ReceiptRouter().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.019, weight_decay=0.002, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.001)
    # Keep one small thumbnail per page. Convert to float a chunk at a time.
    x = torch.empty((len(images), 1, 128, 128), device=device)
    for dest, src in zip(x.split(128), torch.from_numpy(images[:, None]).split(128), strict=True):
        dest.copy_(F.avg_pool2d(src.float(), 2).div_(255))
    aspect = torch.from_numpy(np.log(sizes[:, 1] / sizes[:, 0]).astype("f")).to(device)
    y = torch.from_numpy(labels).float().to(device)
    for _ in range(steps):
        ids = torch.randint(len(y), (64,), device=device)
        patch = x[ids]
        # Vary sampling sharpness and exposure without changing the layout.
        noise, sharpen, gain, bias, mirror, flip, jitter = torch.rand(7, 64, 1, 1, 1, device=device)
        smooth = F.avg_pool2d(patch, 3, 1, 1, count_include_pad=False)
        patch += (patch - smooth) * (sharpen - 0.46)
        patch = patch * (0.77 + 0.39 * gain) + 0.23 * (bias - 0.5) + torch.randn_like(patch) * 0.022 * noise
        patch = torch.where(mirror < 0.38, patch.flip(3), patch)
        patch = torch.where(flip < 0.25, patch.flip(2), patch)
        scores = model(patch.clamp(0, 1), aspect[ids] + 0.065 * (jitter.flatten() - 0.5))
        loss = F.binary_cross_entropy_with_logits(scores, y[ids], weight=torch.where(y[ids] == 1, 1.0, 2.26))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite router loss")
    return model.cpu().eval()


@torch.no_grad()
def _attach(checkpoint, router):
    if checkpoint.get("format") != 6 or "router" in checkpoint:
        raise ValueError("expected a format 6 model without a router")
    # Each pair of node biases is broadcast and added. Absorb those sums
    # into the two edge projections, compensating for geometry being reused.
    state = checkpoint["layout"]
    offset = sum(state.pop("local.bias").chunk(2))
    state["geometry.bias"] += offset
    state["global_edges.bias"] += sum(state.pop("global_nodes.bias").chunk(2)) - offset
    router.head.bias.sub_(1.1)  # Require about 75% confidence before switching.
    checkpoint["router"] = router.state_dict()
    checkpoint["parameters"].update(
        layout=sum(t.numel() for t in state.values()), router=sum(p.numel() for p in router.parameters())
    )
    if sum(checkpoint["parameters"].values()) >= 350000:
        raise ValueError("receipt router exceeds the parameter budget")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pages", nargs="+", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=9742)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.output.exists():
        parser.error("choose a new output file")
    base = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    corpora = [Corpus(path) for path in args.pages]
    held = set(base["held_out"]).union(*(c.recipe["configuration"]["held_out"] for c in corpora))
    if any(f["family"] in held for group in (base, *(c.recipe for c in corpora)) for f in group["fonts"]):
        parser.error("a training font belongs to the held-out split")
    pages = np.fromiter(
        _examples(corpora),
        [("images", "u1", (256, 256)), ("sizes", "i4", 2), ("labels", "?")],
        count=sum(len(c.offsets) for c in corpora),
    )
    router = _fit(pages["images"], pages["sizes"], pages["labels"], resolve_device(args.device), args.steps, args.seed)
    _attach(base, router)
    base["held_out"] = sorted(held)
    base["external_groups"] = sorted(set(base["external_groups"]).union(*(c.sources for c in corpora)))
    base["router_training"] = {
        "checkpoint": _sha256(args.checkpoint),
        "seed": args.seed,
        "steps": args.steps,
        "sources": [c.recipe["pages_sha256"] for c in corpora],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as file:
        torch.save(base, file)
