# Synthetic document OCR

The [compact recipe](COMPACT.md) trains all three stages from scratch and exports a portable ONNX bundle. This page documents the original format 1 checkpoints and their baselines.

The [print data engine](../../synthetic/README.md) generates paired pages with word and character positions, multiple renderers and perspective changes. The original four-layout recipe below remains available as a baseline.

Read a printed page into ordered text, Markdown and JSON. The pipeline combines three small PyTorch models trained on synthetic images and their generated labels. It accepts a single page image. The network never sees the source text or PDF text layer at inference.

| Component | Parameters | Output |
| --- | ---: | --- |
| Grayscale U-Net | 71,219 | Line centers and distances to the top and bottom of the ink |
| ConvCTCRecognizer | 532,522 | A sequence over 137 symbols plus the CTC blank |
| LineLayout | 40,804 | Line roles and pairwise reading order |
| **Total** | **644,545** | |

The public recognizer and layout model live in `holocron.models.recognition`. This reference contains the renderer, training, postprocessing and evaluation. Run the commands from the repository root. The `ocr` dependency group builds the shared image kernels with stable Rust and adds RapidFuzz for evaluation.

## Read an image

```sh
uv sync --locked --group ocr
uv run --no-sync python -m references.recognition.ocr \
  checkpoints/ocr/mixed/ocr.pth page.png --output page.json --scan
```

The command prints Markdown. JSON also includes the page size, a newline-separated transcript and ordered lines with their text, role, box and zero-based table row and column. Non-cell indices are -1. Boxes use left, top, right and bottom coordinates in the EXIF-corrected image. Drop `--scan` on clean digital pages. Scan mode estimates paper brightness and corrects small rotations up to three degrees. It maps detected boxes back to the input coordinates.

```python
from PIL import Image, ImageOps
from references.recognition.ocr import DocumentOCR, markdown

reader = DocumentOCR("checkpoints/ocr/mixed/ocr.pth", scan=True)
with Image.open("page.png") as source:
    lines = reader(ImageOps.exif_transpose(source))
print(markdown(lines))
```

## Train from scratch

The local recipe uses the pinned [font manifest](../fonts/ocr-latin.json). The only network steps are environment setup, font preparation and optional SYNTH-OCR preparation. No model weights are downloaded. The recorded run used Apple MPS for the two convolutional networks and CPU for CTC loss and the layout model. Set `--device cpu` or `--device cuda` to choose another backend. Scores can differ across devices.

```sh
run=checkpoints/ocr
uv run --no-sync python scripts/prepare_fonts.py \
  --manifest references/fonts/ocr-latin.json --output "$run/fonts" --quiet

# Learn characters, arbitrary strings and short fields. Keep the 20-epoch
# learning rate schedule and stop at the checkpoint used for the next stage.
uv run --no-sync python -m references.recognition.train \
  --font-dir "$run/fonts" --manifest references/fonts/ocr-latin.json \
  --architecture conv --document-alphabet --device auto --threads 3 --workers 0 \
  --epochs 20 --stop-after-epochs 19 --lr 0.002 --samples-per-epoch 3072 \
  --validation-samples 192 --max-length 12 --output-dir "$run/short"

uv run --no-sync python -m references.recognition.train \
  --font-dir "$run/fonts" --manifest references/fonts/ocr-latin.json \
  --architecture conv --document-alphabet --device auto --threads 3 --workers 0 \
  --epochs 15 --samples-per-epoch 4096 --validation-samples 256 --max-length 24 \
  --seed 1 --init "$run/short/best.pth" --output-dir "$run/medium"

# Local renderer only. This produces a complete inference checkpoint.
uv run --no-sync python -m references.recognition.train_document \
  --font-dir "$run/fonts" --manifest references/fonts/ocr-latin.json \
  --reader "$run/medium/best.pth" --output-dir "$run/pages"
```

The renderer uses Pillow to measure and draw each line from the same font. A seeded grammar makes English and French sentences, quantities and prices. Four layouts cover reports, two-column articles, invoices and two-column pages with a table. The image and exact ink boxes share a single layout. The renderer varies fonts, sizes, line spacing, margins, table rules, column widths and paper quality. Three quarters of training pages undergo resampling or blur, contrast shifts, uneven lighting and noise. The training scripts hold out Ubuntu and Noto Serif by family.

The page recipe generates 256 pages in memory by default. It trains the detector on 2,400 batches of six random patches. The layout Transformer sees shuffled boxes with jitter and random omissions for 3,000 updates. It learns which line comes first for each pair and classifies titles, body text, cells and footers. At inference, sorting by the expected number of successors produces a reading order. Nearby baselines and left edges identify table rows and columns. The reader receives 1,600 updates on batches of 12 crops grouped by width with perturbed edges. Only training renders can be widened based on the number of frames required by CTC for repeated characters.

## Add a second source of synthetic documents

[The Pleias release](https://huggingface.co/datasets/PleIAs/SYNTH-OCR) includes synthetic page images, text and line quadrilaterals. The helper downloads English and French Latin-script pages from specific 100-row windows through the dataset viewer. It checks the source revision, image dimensions and annotation completeness. The local manifest contains image hashes and dataset page IDs. The viewer can change or become unavailable.

```sh
uv run --no-sync python -m references.recognition.prepare_synth_ocr "$run/pleias-dev" --offset 0
uv run --no-sync python -m references.recognition.prepare_synth_ocr "$run/pleias" --offset 1000
uv run --no-sync python -m references.recognition.prepare_synth_ocr "$run/pleias-train" --offset 200 --batches 5

uv run --no-sync python -m references.recognition.train_document \
  --font-dir "$run/fonts" --manifest references/fonts/ocr-latin.json \
  --reader "$run/medium/best.pth" --output-dir "$run/mixed" \
  --synth-ocr "$run/pleias-train/pages.jsonl" \
  --reserve "$run/pleias-dev/pages.jsonl" "$run/pleias/pages.jsonl"
```

The mixed recipe uses the same initial reader, architecture and step counts. It adds 133 of 155 candidate pages. It excludes reserved source groups inferred from page IDs, pages listing a held-out family, and pages with insufficient geometry. Training uses line quadrilaterals to straighten the page and transform labels together. Reader training omits blank strings, crops smaller than five pixels and unsupported characters. Evaluation keeps all reference characters. Source group matching does not guarantee disjoint content or template families.

## Evaluate

```sh
for variant in pages mixed; do
  uv run --no-sync python -m references.recognition.evaluate_document "$run/$variant/ocr.pth" \
    --font-dir "$run/fonts" --manifest references/fonts/ocr-latin.json \
    --pages 16 --seed 700000 --examples "$run/$variant/examples" --output "$run/$variant/held.json"
  uv run --no-sync python -m references.recognition.evaluate_document "$run/$variant/ocr.pth" \
    --jsonl "$run/pleias/pages.jsonl" --scan --output "$run/$variant/pleias.json"
done
```

Use `--seen --seed 50000` for local development. The optional examples folder stores input PNGs, reference and predicted boxes, transcriptions and metrics. The evaluation counts one-to-one line matches greedily at intersection over union of at least 0.5. Page character error rate (CER) compares the original line texts joined by newlines to the ordered transcript, including missing and extra lines. The crop diagnostic reads the original annotated axis-aligned boxes with no page correction, independent of the detector and layout model. Both rates pool edits and reference characters across pages. Pair order and role accuracy use only matched lines. Cell recall requires the correct box match, row, column and text. External evaluation scores reading order from the flat line list and does not score cell structure or roles.

## Measured results

The two runs used the same synthetic line pretraining checkpoint. Local training sampled 14,010 annotated lines on 256 generated pages. Mixed training sampled from 25,071 lines on 389 pages. Both runs used seed 1234 on an M3 Pro. The [counts and checkpoint hashes](https://github.com/user-attachments/files/36503454/Holocron-OCR-measurements.zip) record this experiment.

| Evaluation set | Training pages | Detection F1 | Page CER ↓ | Exact transcripts |
| --- | --- | ---: | ---: | ---: |
| Holocron, held-out fonts | Local | 99.97% | 0.30% | 8/32 |
| Holocron, held-out fonts | Mixed | 98.50% | 2.54% | 0/32 |
| SYNTH-OCR, reserved pages | Local | 47.45% | 67.14% | 0/27 |
| SYNTH-OCR, reserved pages | Mixed | 82.58% | 40.23% | 0/27 |

The local test has 16 new synthetic layouts rendered clean and degraded, with 1,650 lines in total. The grammar and four layout families are shared with training. The local model recovered 408/408 table cells with the right text and position. The mixed model recovered 371/408. These tables have one line per cell and no spanning cells.

The external test uses 20 English and seven French pages from rows 1000–1099 of the SYNTH-OCR training split, with 2,637 lines and scan correction enabled. These are reserved examples for this experiment. The 36 eligible pages in rows 0–99 were used for development only. The external test includes unfamiliar layouts and scripts within Latin documents. One 324-line directory accounted for 9,323 of the mixed system's 38,043 character edits.

Adding synthetic training sources improved transfer and cost some accuracy on the local layouts. Scores come from a single seed. Page CER includes ordering and segmentation errors. Raw crop CER can exceed page CER when the supplied rectangles include neighboring ink on skewed pages. The model still struggles with dense tables, unusual fonts and reading order. These experiments do not establish accuracy on real scans, handwritten pages, formulas or general document benchmarks.
