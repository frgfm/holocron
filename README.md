# Holocron

<p align="center">
  <img src="https://github.com/frgfm/Holocron/releases/download/v0.1.3/holocron_logo_text.png" width="40%" alt="Holocron logo">
</p>

<p align="center">
  <a href="https://github.com/frgfm/Holocron/actions/workflows/package.yml">
    <img alt="CI Status" src="https://img.shields.io/github/actions/workflow/status/frgfm/holocron/package.yml?branch=main&label=CI&logo=github&style=flat-square">
  </a>
  <a href="https://github.com/astral-sh/ruff">
    <img src="https://img.shields.io/badge/Linter-Ruff-FCC21B?style=flat-square&logo=ruff&logoColor=white" alt="ruff">
  </a>
  <a href="https://github.com/astral-sh/ty">
    <img src="https://img.shields.io/badge/Typecheck-Ty-261230?style=flat-square&logo=astral&logoColor=white" alt="ty">
  </a>
  <a href="https://app.codacy.com/gh/frgfm/Holocron/dashboard"><img src="https://app.codacy.com/project/badge/Grade/49fc8908c44b45d3b64131e49558f1e9" alt="Codacy code quality grade"/></a>
  <a href="https://codecov.io/gh/frgfm/holocron">
    <img src="https://img.shields.io/codecov/c/github/frgfm/holocron.svg?logo=codecov&style=flat-square" alt="Test coverage percentage">
  </a>
</p>
<p align="center">
  <a href="https://pypi.org/project/pylocron/">
    <img src="https://img.shields.io/pypi/v/pylocron.svg?logo=python&logoColor=fff&style=flat-square&label=PyPI" alt="PyPi Status">
  </a>
  <img alt="GitHub release (latest by date)" src="https://img.shields.io/github/v/release/frgfm/holocron?label=Release&logo=github">
  <img src="https://img.shields.io/pypi/pyversions/pylocron.svg?logo=Python&label=Python&logoColor=fff&style=flat-square" alt="pyversions">
  <a href="https://github.com/frgfm/Holocron/blob/main/LICENSE">
    <img src="https://img.shields.io/github/license/frgfm/Holocron.svg?label=License&logoColor=fff&style=flat-square" alt="License">
  </a>
</p>
<p align="center">
  <a href="https://huggingface.co/spaces/frgfm/holocron">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue" alt="Huggingface Spaces">
  </a>
  <a href="https://colab.research.google.com/github/frgfm/Holocron/blob/main/notebooks/quicktour.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab">
  </a>
</p>
<p align="center">
  <a href="https://docs.fgfm.dev/holocron">
    <img src="https://img.shields.io/website?url=https%3A%2F%2Fdocs.fgfm.dev%2Fholocron%2F&label=Documentation&logo=read-the-docs&logoColor=white&style=flat-square" alt="Documentation Status">
  </a>
</p>

Holocron is a PyTorch library of computer vision layers, losses, optimizers and compact models from recent papers.
Use it to add one of these components to your own training loop, fine-tune a small classifier,
or train a text reader that runs offline on an iPhone.

- **Status:** image classification has published checkpoints and metrics. Semantic segmentation is not benchmarked.
  Object detection is experimental. See the [support status](https://docs.fgfm.dev/holocron/reference/models/models/#support-status).
- **Alongside timm and torchvision:** use those for a wide choice of ImageNet-pretrained models. Holocron's layers, losses
  and optimizers are standard PyTorch classes that work with them, but the pretrained weights are not interchangeable.
- **Versions:** this page describes the `main` branch. The [latest release](https://pypi.org/project/pylocron/) can lack recent features.

## Quick Tour
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/frgfm/Holocron/blob/main/notebooks/quicktour.ipynb)

With Holocron and PyTorch, you can [train an OCR model for your iPhone](#train-a-specialized-ocr-model-for-your-iphone)
or start with the pretrained image classifier below. Implementations and training recipes may differ from a paper author's code.

The classification example uses the checkpoint's preprocessing and labels. It needs a version newer than 0.3.0.
Until the next release, install the development version:

```shell
pip install "pylocron @ git+https://github.com/frgfm/Holocron.git"
```

<!-- --8<-- [start:quickstart] -->
```python
import torch
from PIL import Image
from holocron.models.classification import ResNet18_Checkpoint, resnet18

checkpoint = ResNet18_Checkpoint.IMAGENETTE.value
model = resnet18(checkpoint=checkpoint).eval()

image = Image.open("my_photo.jpg").convert("RGB")  # path to your image
input_tensor = checkpoint.transforms()(image).unsqueeze(0)

with torch.inference_mode():
    probabilities = model(input_tensor).squeeze(0).softmax(dim=0)

scores, indices = probabilities.topk(3)
for score, class_idx in zip(scores.tolist(), indices.tolist()):
    print(f"{checkpoint.meta.categories[class_idx]}: {score:.1%}")
```

This checkpoint only knows the ten [Imagenette](https://github.com/fastai/imagenette) classes, such as
French horn and golf ball. Any other photo still gets one of these labels, sometimes with high confidence.
<!-- --8<-- [end:quickstart] -->


## Pretrained models

An architecture may be available without pretrained weights. See the
[checkpoint list and loading guide](https://docs.fgfm.dev/holocron/reference/models/models/#available-checkpoints)
for classification datasets, metrics and weight compatibility, and the
[support status](https://docs.fgfm.dev/holocron/reference/models/models/#support-status)
for other tasks. Most classification checkpoints target Imagenette (10 classes);
RepViT and selected ReXNet variants also provide ImageNet-1K weights (1,000 classes).

Use the checkpoint's preprocessing and category metadata, as shown above.
A matching model name does not make torchvision or `timm` weights compatible.
To adapt pretrained weights to your own classes, load them before replacing the
classifier; see the [transfer-learning guide](https://docs.fgfm.dev/holocron/getting-started/classification/).

Legacy weight loaders log a warning and keep the affected model's initial
parameters when no weights are available. YOLO26 builders instead raise
`ValueError` for `pretrained=True`. No full detection checkpoints are published; a pretrained
classification backbone is not a pretrained detector. Train models without
weights with the [reference scripts](https://github.com/frgfm/Holocron/tree/main/references/).

### Train a specialized OCR model for your iPhone

Choose the documents you scan, from invoices to contracts, and [generate labeled examples](https://github.com/frgfm/Holocron/tree/main/synthetic/)
with varied fonts, shadows and camera angles. [Train a compact reader in PyTorch](https://github.com/frgfm/Holocron/blob/main/references/recognition/COMPACT.md#train-an-invoice-reader-for-iphone)
using only synthetic data. The Core ML exporter compresses eligible weights to 8 bits so you can bundle
the optimized model with the [iPhone app](https://github.com/frgfm/Holocron/tree/main/apps/ios/) and scan offline.

The app includes an experimental [mixed-direction reader](https://github.com/frgfm/Holocron/blob/main/references/recognition/COMPACT.md#mixed-directions).
It recognizes rotated and mirrored English and French print alongside upright text.
The same detector [locates barcodes and QR codes](https://github.com/frgfm/Holocron/blob/main/references/recognition/COMPACT.md#locate-barcodes-and-qr-codes)
without reading their values. Choose a picture in **Photos** or use **Capture** or **Live** on the camera.
On detected [receipts](https://github.com/frgfm/Holocron/blob/main/apps/ios/README.md#check-a-receipt), check the merchant, date and total against their source lines.
Xcode downloads the [349,999-parameter reader](https://huggingface.co/frgfm/holocron-ocr/tree/main/mobile) at build time (548 KB zipped). It reads unfamiliar words and IDs without a dictionary.
[Run the same model on CPU](https://github.com/frgfm/Holocron/blob/main/references/recognition/COMPACT.md#read-a-page) to get Markdown and JSON with line positions.
This needs a clone of the repository, uv and stable Rust, which builds one of its dependencies. `pip install pylocron` does not include it.

## Loss functions

`PolyLoss` expects raw logits and either `torch.int64` class indices or soft
class probabilities. See the [loss input guide and runnable example](https://docs.fgfm.dev/holocron/reference/nn/#loss-functions)
for tensor shapes, target types and `ignore_index` behavior.


## Installation

### Prerequisites

Python 3.11 (or higher) and [uv](https://docs.astral.sh/uv/)/[pip](https://pip.pypa.io/en/stable/) are required to install Holocron.

### Latest stable release

You can install the last stable release of the package using [pypi](https://pypi.org/project/pylocron/) as follows:

```shell
pip install pylocron
```

### Developer mode

Alternatively, if you wish to use the latest features of the project that haven't made their way to a release yet, you can install the package from source *(install [Git](https://git-scm.com/book/en/v2/Getting-Started-Installing-Git) first)*:

```shell
git clone https://github.com/frgfm/Holocron.git
pip install -e Holocron/.
```

## Paper references

### PyTorch layers for every need
- Activation: [HardMish](https://github.com/digantamisra98/Mish), [NLReLU](https://arxiv.org/abs/1908.03682), [FReLU](https://arxiv.org/abs/2007.11824)
- Loss: [Focal Loss](https://arxiv.org/abs/1708.02002), MultiLabelCrossEntropy, [ClassBalancedWrapper](https://arxiv.org/abs/1901.05555), [ComplementCrossEntropy](https://arxiv.org/abs/2009.02189), [MutualChannelLoss](https://arxiv.org/abs/2002.04264), [DiceLoss](https://arxiv.org/abs/1606.04797), [PolyLoss](https://arxiv.org/abs/2204.12511)
- Convolutions: [NormConv2d](https://arxiv.org/pdf/2005.05274v2.pdf), [Add2d](https://arxiv.org/pdf/1912.13200.pdf), [SlimConv2d](https://arxiv.org/pdf/2003.07469.pdf), [PyConv2d](https://arxiv.org/abs/2006.11538), [Involution](https://arxiv.org/abs/2103.06255)
- Regularization: [DropBlock](https://arxiv.org/abs/1810.12890), [Mixup](https://arxiv.org/abs/1710.09412)
- Pooling: [BlurPool2d](https://arxiv.org/abs/1904.11486), [SPP](https://arxiv.org/abs/1406.4729), [ZPool](https://arxiv.org/abs/2010.03045)
- Attention: [SAM](https://arxiv.org/abs/1807.06521), [LambdaLayer](https://openreview.net/forum?id=xTJEN-ggl1b), [TripletAttention](https://arxiv.org/abs/2010.03045)

### Models for vision tasks
- Image Classification: [Res2Net](https://arxiv.org/abs/1904.01169) (based on the great [implementation](https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/res2net.py) from Ross Wightman), [Darknet-24](https://pjreddie.com/media/files/papers/yolo_1.pdf), [Darknet-19](https://pjreddie.com/media/files/papers/YOLO9000.pdf), [Darknet-53](https://pjreddie.com/media/files/papers/YOLOv3.pdf), [CSPDarknet-53](<https://arxiv.org/abs/1911.11929>), [ResNet](https://arxiv.org/abs/1512.03385), [ResNeXt](https://arxiv.org/abs/1611.05431), [TridentNet](https://arxiv.org/abs/1901.01892), [PyConvResNet](https://arxiv.org/abs/2006.11538), [ReXNet](https://arxiv.org/abs/2007.00992), [SKNet](https://arxiv.org/abs/1903.06586), [RepVGG](https://arxiv.org/abs/2101.03697), [ConvNeXt](https://arxiv.org/abs/2201.03545), [MobileOne](https://arxiv.org/abs/2206.04040), [RepViT](https://arxiv.org/abs/2307.09283).
- Object Detection: [YOLOv1](https://pjreddie.com/media/files/papers/yolo_1.pdf), [YOLOv2](https://pjreddie.com/media/files/papers/YOLO9000.pdf), [YOLOv4](https://arxiv.org/abs/2004.10934)
- Semantic Segmentation: [U-Net](https://arxiv.org/abs/1505.04597), [UNet++](https://arxiv.org/abs/1807.10165), [UNet3+](https://arxiv.org/abs/2004.08790)

### Vision-related operations
- boxes: [Distance-IoU & Complete-IoU losses](https://arxiv.org/abs/1911.08287)

### Optimizers

The classification, detection and segmentation scripts accept these [optimizers](https://docs.fgfm.dev/holocron/reference/optim/).

| Option | Update |
|---|---|
| `--opt muon` | [Muon](https://kellerjordan.github.io/posts/muon/) treats convolution filters as matrix rows and uses AdamW for biases, depthwise filters and selected input and output weights. |
| `--opt musgd` | [MuSGD](https://docs.ultralytics.com/reference/optim/muon/) combines Muon and SGD on matrices and filters. Scalars and vectors use SGD. |
| `--opt schedulefree` | [Schedule-free AdamW](https://arxiv.org/abs/2405.15682) replaces the external scheduler. Use `--warmup-steps` for linear warmup. |
| `--opt lion` | [Lion](https://arxiv.org/abs/2302.06675) updates weights by sign and keeps one momentum tensor per parameter. |

Also available in `holocron.optim` are [LARS](https://arxiv.org/abs/1708.03888), RaLars, [LAMB](https://arxiv.org/abs/1904.00962), [TAdam](https://arxiv.org/abs/2003.00179), [AdamP](https://arxiv.org/abs/2006.08217), [AdaBelief](https://arxiv.org/abs/2010.07468), [Adan](https://arxiv.org/abs/2208.06677), [AdEMAMix](https://arxiv.org/abs/2409.03137) and the [Lookahead](https://arxiv.org/abs/1907.08610) wrapper.

## More goodies

### Documentation

Read the [full package documentation](https://docs.fgfm.dev/holocron/) for detailed specifications.

### Demo app

The project includes a minimal demo app using [Gradio](https://gradio.app/)

![Demo app: an uploaded photo on the left, and its most likely classes with their scores on the right](https://github.com/frgfm/Holocron/releases/download/v0.1.3/holocron_gradio.png)

Try the [live demo on Hugging Face Spaces](https://huggingface.co/spaces/frgfm/Holocron). It recognizes the ten Imagenette
classes and can take a minute to wake up.


### Reference scripts

Reference scripts are provided to train your models using holocron on famous public datasets. Those scripts currently support the following vision tasks:
- [Image classification](https://github.com/frgfm/Holocron/tree/main/references/classification)
- [Object detection](https://github.com/frgfm/Holocron/tree/main/references/detection)
- [Semantic segmentation](https://github.com/frgfm/Holocron/tree/main/references/segmentation)
- [Text recognition](https://github.com/frgfm/Holocron/tree/main/references/recognition)

### YOLO training status

YOLOv4's training implementation has been repaired and verified with regression tests and a reproducible CPU fixed-batch learning check. With a frozen pretrained Imagenette CSPDarknet53-Mish backbone, it produces correctly labeled detections with IoUs of 0.81 and 0.79 on two synthetic examples, with finite losses and gradients and a saved checkpoint. See the [detection guide](https://github.com/frgfm/Holocron/blob/main/references/detection/README.md) for the command, matched control, and CUDA/VOC smoke recipe.

Full CUDA/VOC training on the repaired implementation remains pending; the synthetic result does not establish dataset accuracy or reproduce the paper. YOLOv1/v2 loss behavior is unchanged, with regression coverage for shared inference changes. YOLOv3 is not implemented as a detector; the Darknet-53 classification backbone is available. No pretrained detection checkpoints are published.

### Latency benchmark

Pareto-optimal Imagenette checkpoints for accuracy and latency, on CPU or GPU:

| Model | Acc@1 | Params | CPU (ms) | MPS (ms) |
|---|---|---|---|---|
| `mobileone_s0` | 88.08% | 4.3M | 6.7 | 1.7 |
| `mobileone_s1` | 91.26% | 3.6M | 11.8 | 1.9 |
| `mobileone_s2` | 91.31% | 5.9M | 14.4 | 2.4 |
| `resnet18` | 93.61% | 11.2M | 16.4 | 2.7 |
| `darknet19` | 93.86% | 19.8M | 19.2 | 3.1 |
| `rexnet1_0x` | 94.39% | 3.5M | 19.8 | 6.5 |
| `rexnet1_5x` | 94.47% | 7.8M | 30.3 | 6.6 |
| `resnext50_32x4d` | 94.55% | 23.0M | 33.2 | 7.4 |
| `resnet50d` | 94.65% | 23.5M | 28.4 | 7.6 |
| `rexnet1_3x` | 94.88% | 5.9M | 26.1 | 8.2 |
| `rexnet2_0x` | 95.24% | 13.8M | 39.5 | 7.7 |
| `rexnet2_2x` | 95.44% | 16.7M | 43.8 | 8.6 |

Median batch-1 latency per architecture at 224×224 on an Apple M3 Pro (one CPU thread, or its GPU via MPS), PyTorch 2.13.
See the [checkpoint table](https://docs.fgfm.dev/holocron/reference/models/models/#available-checkpoints) for the available checkpoints
and the [measurement guide](https://docs.fgfm.dev/holocron/reference/models/models/#local-inference-measurements) to reproduce on your hardware:

```bash
uv sync --locked --extra scripts
uv run --no-sync python scripts/eval_latency.py rexnet1_0x --device cpu
```

For smaller classifiers, export [static INT8 for ARM and x86 CPUs](https://docs.fgfm.dev/holocron/reference/models/models/#static-int8-for-cpu-classifiers)
or [8-bit and mixed 4/8-bit Core ML weights](https://docs.fgfm.dev/holocron/reference/models/models/#compressed-core-ml-weights).
[Check a completed trial](https://docs.fgfm.dev/holocron/getting-started/deployment/#check-quantized-classifiers)
against its floating-point baseline for accuracy, latency, peak memory and model size.

### Docker container

If you wish to deploy containerized environments, you can use the provided Dockerfile to build a docker image:

```shell
make build-backend
```

### Minimal API template

Looking for a boilerplate to deploy a model from Holocron with a REST API? Thanks to the wonderful [FastAPI](https://github.com/tiangolo/fastapi) framework, you can do this easily.

#### Deploy your API locally

Run your API in a docker container as follows:

```shell
make start-backend
```

Press Ctrl+C to stop the container.

#### What you have deployed

Your API is now running on port 8080, with its documentation at http://localhost:8080/redoc. It classifies images into the ten Imagenette classes:

```python
import requests

with open("/path/to/your/img.jpeg", "rb") as f:
    data = f.read()
print(requests.post("http://localhost:8080/classification", files={"file": data}).json())
```



## Why the name?

> **Holocrons** were information-storage [datacron](https://starwars.fandom.com/wiki/Datacron) devices used by both the [Jedi Order](https://starwars.fandom.com/wiki/Jedi_Order) and the [Sith](https://starwars.fandom.com/wiki/Sith) that contained ancient lessons or valuable information in [holographic](https://starwars.fandom.com/wiki/Hologram) form.

*Source: Wookieepedia*

## Citation

If you wish to cite this project, feel free to use this [BibTeX](http://www.bibtex.org/) reference:

```bibtex
@software{Fernandez_Holocron_2020,
author = {Fernandez, François-Guillaume},
month = {5},
title = {{Holocron}},
url = {https://github.com/frgfm/Holocron},
year = {2020}
}
```


## Contributing

Any sort of contribution is greatly appreciated!

You can find a short guide in [`CONTRIBUTING`](https://github.com/frgfm/Holocron/blob/main/CONTRIBUTING.md) to help grow this project!



## License

Distributed under the Apache 2.0 License. See [`LICENSE`](https://github.com/frgfm/Holocron/blob/main/LICENSE) for more information.
