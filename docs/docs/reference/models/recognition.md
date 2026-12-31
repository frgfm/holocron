# Text recognition

Holocron provides an experimental shared character backbone, glyph classifier,
and CNN/BiGRU recognizer trained with connectionist temporal classification
(CTC). Import them from `holocron.models.recognition`; training and synthetic
benchmark generation are provided by the
[recognition reference](https://github.com/frgfm/holocron/tree/main/references/recognition).

The models accept grayscale tensors of shape `(N, 1, 32, W)`, normalized to
`[-1, 1]`, with white padding equal to `+1` and width divisible by four.
`lengths` contains each image's unpadded width divided by four. The recognizer
returns log probabilities of shape `(W // 4, N, alphabet_size + 1)` with CTC
blank at index zero. Loss and decoding must use the true lengths.

```python
import torch
from holocron.models.recognition import CharacterClassifier, CTCRecognizer
from holocron.utils import CTCCodec

codec = CTCCodec("AB12 .")
classifier = CharacterClassifier(num_classes=len(codec.alphabet))
reader = CTCRecognizer(num_classes=len(codec.alphabet))
# After glyph pretraining, transfer the visual encoder into the line model.
reader.backbone.load_state_dict(classifier.backbone.state_dict())

# Example input contract; train or load weights before using predictions.
images = torch.ones(2, 1, 32, 80)
lengths = torch.tensor([20, 12])
reader.eval()
with torch.inference_mode():
    log_probabilities = reader(images, lengths)
    labels = log_probabilities.argmax(-1).transpose(0, 1)
    transcripts = [codec.decode(row[:length].tolist()) for row, length in zip(labels, lengths)]
```

`CTCCodec` accepts a custom printable Unicode alphabet, including ordinary
space. It preserves predicted punctuation and repeats separated by blanks.
`holocron.utils.prefix_beam_decode` optionally sums alternative alignments;
it uses no dictionary or language model. Greedy decoding remains the measured
default.

The synthetic curriculum benchmarks 83 symbols across ten font families,
holding two families out of every training stage. Its final degraded-page CER
is 1.06% on both seen and held-out families, with 64% and 53% exact pages.
The [full report](https://github.com/frgfm/holocron/blob/main/references/recognition/RESULTS.md)
includes the control, training budgets, seeds, and residual errors. No public
pretrained checkpoint is downloaded. These measurements cover separated,
horizontal lines on single-column synthetic pages. The compact document
experiment below also evaluates real scans and multi-column layouts.

## Document recognition

You can specialize the reader for the pages you scan. The
[invoice example](https://github.com/frgfm/holocron/blob/main/references/recognition/COMPACT.md#train-an-invoice-reader-for-iphone)
generates French invoices, trains the three models in PyTorch and tests them on
simulated photos with unseen fonts. On a Mac, the Core ML exporter folds batch
normalization into the reader's convolutions and compresses eligible weights to 8 bits.
Bundle the exported models with the [Swift reader](https://github.com/frgfm/holocron/tree/main/apps/shared)
to run inference offline on your iPhone.

The [iPhone app](https://github.com/frgfm/holocron/tree/main/apps/ios) downloads the experimental
[mixed-direction model](https://github.com/frgfm/holocron/blob/main/references/recognition/COMPACT.md#mixed-directions) at build time.
It finds rotated and mirrored lines on the same page as upright print.
The same detector [locates barcodes and QR codes](https://github.com/frgfm/holocron/blob/main/references/recognition/COMPACT.md#locate-barcodes-and-qr-codes).
With format 4 or later, the CPU runner returns each type and its four corners with `--codes`.
On iPhone, tap **Read code** to ask Apple Vision to decode a selected crop.
The [receipt profile](https://github.com/frgfm/holocron/blob/main/references/recognition/COMPACT.md#thermal-receipts) lets you check a merchant, date and total against the original image.
The [CPU example](https://github.com/frgfm/holocron/blob/main/references/recognition/COMPACT.md#read-a-page)
uses the matching [HolOCRon weights](https://huggingface.co/frgfm/holocron-ocr/tree/main/mobile) and ONNX Runtime
to produce Markdown and JSON with text, line boxes and table coordinates.

On 58 held-out synthetic pages, the original upright 8-bit ONNX model had a character error rate
of 1.72% on known line crops and 12.16% on full pages. The [page evaluation](https://github.com/frgfm/holocron/blob/main/references/recognition/COMPACT.md#accuracy)
also counts missed lines and reading order errors.

The [compact OCR recipe](https://github.com/frgfm/holocron/blob/main/references/recognition/COMPACT.md)
combines a U-Net line detector with two additional models. `ConvCTCRecognizer`
uses the line input and output shapes above. `PairwiseLayout` predicts roles and
reading order from normalized boxes and six statistics computed from the recognized text.
The [print data engine](https://github.com/frgfm/holocron/blob/main/synthetic/README.md)
can replay a document through Rust, Pillow, Chromium and PDFium and project its
annotations through a page-wide perspective transform.

::: holocron.models.recognition.conv_ctc.ConvCTCRecognizer
    options:
        members: no
        show_bases: false

::: holocron.models.recognition.layout.PairwiseLayout
    options:
        members: no
        show_bases: false

::: holocron.models.recognition.crnn.CharacterBackbone
    options:
        members: no
        show_bases: false

::: holocron.models.recognition.crnn.CharacterClassifier
    options:
        members: no
        show_bases: false

::: holocron.models.recognition.crnn.CTCRecognizer
    options:
        members: no
        show_bases: false
