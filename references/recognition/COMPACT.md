# Compact printed OCR

Train a reader for the documents you scan and run it offline on your iPhone. The
[invoice example](#train-an-invoice-reader-for-iphone) uses only locally generated pages and text strips.
The [published model](https://huggingface.co/frgfm/holocron-ocr) also learned from a slice of [SYNTH-OCR](https://huggingface.co/datasets/PleIAs/SYNTH-OCR).
Both recipes start from random weights and use synthetic labels throughout.

## Read a page

Run the [iPhone app’s model](https://huggingface.co/frgfm/holocron-ocr/tree/main/mobile) on CPU with uv and stable Rust. This example uses ONNX Runtime without PyTorch.

```sh
sample=checkpoints/ocr/sample
revision=4c4d1675ab5566c6d375ca1def2bf64df8d7f7e0
uvx --from huggingface-hub hf download frgfm/holocron-ocr --revision "$revision" --include 'mobile/fp32/*' --local-dir "$sample"
uv sync --locked --only-group ocr-runtime --python 3.11
uv run --no-sync python -m references.recognition.runtime "$sample/mobile/fp32" apps/shared/Receipt.png --scan --output page.json
```

The CLI prints Markdown and saves ordered lines, boxes, roles and table coordinates. `--body-only` hides running headers and footers in Markdown only. Pass the original color image for faint or reversed text. Use `--receipt` to force receipt reading and omit `--scan` on upright digital images.

For formats 2–6, pass a Pillow image to `CompactOCR(directory, scan=True)` from `references.recognition.runtime`. For PyTorch use `DocumentOCR` from `references.recognition.ocr` or pass `ocr.pth` to the CLI. [Format 1 instructions](https://github.com/frgfm/Holocron/blob/915b003332c382a05b67497c9c6838a96e9ca547/references/recognition/DOCUMENTS.md) require that revision.

### Locate barcodes and QR codes

```sh
uv run --no-sync python -m references.recognition.runtime "$sample/mobile/fp32" apps/shared/Codes.png --codes | jq -r '.codes[].kind'
```

```text
qr
barcode
```

Each JSON entry gives the `kind`, pixel `box` and four corners (`quad`) after EXIF orientation. Printed captions stay in the transcript. Only the [iPhone app](../../apps/ios/README.md#barcodes-and-qr-codes) offers optional decoding.

`reader.read_with_codes(image)` returns `(lines, codes)`. Older models return an empty list of codes. The CLI flag `--codes` requires format 4 or later. Saved JSON always includes `codes` for this format.

## Train an invoice reader for iPhone

Suppose you photograph French invoices. Generate each training invoice twice, once clean and once with simulated camera tilt, uneven lighting and blur. Reserve different invoices and font families for evaluation. To specialize for another task, change the [layout, language and capture options](../../synthetic/README.md#control-the-data-distribution).

Use uv, stable Rust and a fresh output directory. You can train on Linux with `--group ocr` and export `ocr.pth` on a Mac. For a smoke test, add `--detector-steps 3 --layout-steps 12 --reader-steps 8 --device cpu`.

Training prefers CUDA, then MPS, then CPU. CUDA uses fused AdamW and BF16 or scaled FP16. Weights and CTC loss stay in FP32. Patches and strip widths grow from 75% to full size over the first 40% of updates. Use `--no-amp` or `--no-progressive` to disable each optimization.

```sh
uv sync --locked --python 3.11 --group ocr --extra coreml
source .venv/bin/activate
fonts=checkpoints/ocr/engine/fonts
run=checkpoints/ocr/invoices
python scripts/prepare_fonts.py --manifest synthetic/fonts/ocr-print.json --output "$fonts" --quiet

python -m synthetic.documents --font-dir "$fonts" --manifest synthetic/fonts/ocr-print.json \
  --renderers rust --detail line --layouts invoice --languages fr --captures clean photo \
  --pages 64 --seed 1000 --output "$run/train"
python -m synthetic.documents --font-dir "$fonts" --manifest synthetic/fonts/ocr-print.json \
  --renderers rust --detail line --layouts invoice --languages fr --captures photo \
  --split held --pages 12 --seed 2000 --output "$run/held"

python -m references.recognition.train_document --font-dir "$fonts" \
  --corpus "$run/train/pages.jsonl" --output-dir "$run/model"
python -m references.recognition.evaluate_document "$run/model/ocr.pth" --scan \
  --jsonl "$run/held/pages.jsonl" --output "$run/held.json"
python -m references.recognition.export_coreml "$run/model/ocr.pth" "$run/coreml"
```

The exporter compresses eligible detector and reader weights to 8 bits and checks the saved models against PyTorch. Set `HOLOCRON_MODELS` to the absolute path of `$run/coreml` in the [iPhone target](../../apps/ios/README.md#export-another-checkpoint) and rebuild.

Compare the bundled reader and your export on the same real photos. Check invoice numbers, totals and reading order alongside the app's elapsed time. The [published results](#accuracy) cover the original model.

## Mixed directions

Extend the [format 2 checkpoint](#train-export-and-evaluate) with [rotated and mirrored print](../../synthetic/README.md#mixed-directions-and-graphics). A new branch locates each line and estimates its axis. A classifier chooses the reading direction or rejects the crop. New models learn 17 reading-order coefficients. Older models use 16. The original weights stay frozen.

```sh
uv sync --locked --python 3.11 --group ocr --group ocr-symbols --extra scripts
source .venv/bin/activate
run=checkpoints/ocr
mix="$run/mixed"
fonts=(--font-dir "$run/engine/fonts" --manifest synthetic/fonts/ocr-print.json
       --held-out "Atkinson Hyperlegible" "Barlow Condensed" Bitter Cousine "DM Sans"
       "IBM Plex Sans" "Libre Franklin" Merriweather "Space Grotesk" Spectral Ubuntu
       "Zilla Slab" "Noto Serif")
python -m synthetic.documents "${fonts[@]}" --renderers rust --layouts labels dispatch \
  --pages 768 --seed 900800 --detail line --output "$mix/train"
python -m synthetic.documents "${fonts[@]}" --renderers rust pillow --layouts labels dispatch \
  --pages 96 --seed 971400 --split held --captures clean photo --detail line --output "$mix/held"
python -m references.recognition.train_mixed "$run/v2/release/ocr.pth" \
  --documents "$run/v2/rust/pages.jsonl" --scenes "$mix/train/pages.jsonl" --font-dir "$run/engine/fonts" \
  --synth-ocr "$run/v2/train/pages.jsonl" --reserve "$run/pleias-dev/pages.jsonl" \
  "$run/pleias/pages.jsonl" "$run/v2/test/pages.jsonl" --code-steps 17200 --output-dir "$mix/model"
python -m references.recognition.export "$mix/model/ocr.pth" "$mix/fp32"
python -m references.recognition.evaluate_document "$mix/fp32" --scan \
  --jsonl "$mix/held/pages.jsonl" --output "$mix/results.json"
```

Use fresh directories and the same held-out fonts throughout. Omit `--synth-ocr` and `--reserve` together for local data only. For a smoke test, use `--detector-steps 2 --direction-steps 2 --code-steps 2`. Export full-precision ONNX without `--corpus`, or [export to Core ML](../../apps/ios/README.md#export-another-checkpoint).

Omit `--code-steps` for format 3. To train only the two [code masks](../../synthetic/README.md#mixed-directions-and-graphics), start from a format 3 checkpoint and set `--code-steps`. Format 4 adds 17,538 parameters to the 319,981-parameter reader.

In JSON, `quad` follows reading order and `box` encloses it. Apply `mirrored` before the clockwise `angle`. Mixed scenes use a learned reading order and treat every line as body text. Header filtering applies to document layouts. Evaluation pairs lines at 50% polygon intersection over union. `direction_accuracy` checks reflection and a 15° tolerance among matches. `region/` scores compare text inside graphics. `code/barcode` and `code/qr` measure one-to-one matches of the same type at 50% overlap, independent of decoding.

### Fine print

Refine the format 4 reader on short fields, small print and uneven typewriter strikes. This keeps normalization statistics fixed. Reuse the variables above.

```sh
sources=(--font-dir "$run/engine/fonts"
       --synth-ocr "$run/v2/train/pages.jsonl" --reserve "$run/pleias-dev/pages.jsonl"
       "$run/pleias/pages.jsonl" "$run/v2/test/pages.jsonl")
pages=(--corpus "$run/v2/rust/pages.jsonl" "${sources[@]}")
python -m references.recognition.train_document --tune-print "$mix/model/ocr.pth" "${pages[@]}" \
  --reader-steps 30000 --seed 9612 --threads 2 --output-dir "$mix/print"
```

### Thermal receipts

Start with the [fine print](#fine-print) checkpoint and reuse its `pages` array. Mix live renders with crops from simulated photos and scans. The trainer varies the gap after a decimal point and the right margin to match tight batches on the phone. Format 5 freezes the print reader and learns 11,047 corrections. The final pass updates only the upright line detector’s decoder, keeping the shared features used for direction and code detection fixed.

```sh
python -m synthetic.documents "${fonts[@]}" --layouts receipt --renderers rust --detail line \
  --pages 1024 --seed 6182100 --captures photo scan --threads 2 --output "$mix/till"
python -m references.recognition.train_document --tune-receipts "$mix/print/ocr.pth" \
  --corpus "$mix/till/pages.jsonl" --font-dir "$run/engine/fonts" \
  --reader-steps 24000 --seed 7432 --threads 2 --output-dir "$mix/thermal"
python -m references.recognition.train_document --tune-lines "$mix/thermal/ocr.pth" "$mix/till/pages.jsonl" \
  "${pages[@]}" --detector-steps 6000 --seed 3251 --threads 2 --output-dir "$mix/receipt"
python -m references.recognition.export "$mix/receipt/ocr.pth" "$mix/receipt/fp32"
python -m references.recognition.runtime "$mix/receipt/fp32" apps/shared/Receipt.png --receipt --scan
```

Use `--receipt` with `evaluate_document` or `receipt=True` with `CompactOCR`. Receipt mode groups boxes by row and reads across each row without running the document layout model. In Python, boxes sharing a row become table cells. Single boxes become body text. The [iPhone app](../../apps/ios/README.md#check-a-receipt) also selects the merchant, date and total.

To check the bundled Core ML reader on a Mac with Xcode, reuse the `fonts` array above to generate [held-out receipts](../../synthetic/README.md#forms-and-receipts).

```sh
python -m synthetic.documents "${fonts[@]}" --layouts receipt --renderers rust --detail line \
  --pages 300 --seed 853761 --split held --captures photo --output "$mix/slips"
compiled=$(mktemp -d)
apps/shared/models.sh "$compiled"
xcrun swiftc -O -parse-as-library apps/shared/{OCR,Orientation,Reader,Receipt}.swift \
  references/recognition/score_receipts.swift -o "$compiled/score"
"$compiled/score" "$mix/slips/pages.jsonl"
"$compiled/score" "$mix/slips/pages.jsonl" --auto
```

With the receipt profile forced, 215 merchants, 276 dates, 278 totals and 190 complete rows matched on these 300 synthetic photos before edits, ignoring case. Missing and ambiguous fields count as misses. `review` counts rows requiring confirmation or edits. Add `--auto` to test the camera path. `routed` counts automatic receipt selections.

### Dense pages and narrow fields

Continue from [format 5](#thermal-receipts). Keep the full decoder update with `--line-weight 1` (default 20%), then refine the existing receipt reader.

```sh
render=(python -m synthetic.documents "${fonts[@]}" --renderers rust --detail line --threads 2)
train=(python -m references.recognition.train_document --threads 2)
"${render[@]}" --layouts columns catalog newspaper invoice directory statement paper \
  --captures scan --pages 252 --seed 4213000 --output "$mix/pages"
"${render[@]}" --layouts register receipt --captures photo scan --pages 960 --seed 4202100 --output "$mix/register"
"${train[@]}" --tune-lines "$mix/receipt/ocr.pth" "$mix/register/pages.jsonl" --corpus "$mix/pages/pages.jsonl" \
  "${sources[@]}" --line-weight 1 --detector-steps 16000 --seed 9204 --output-dir "$mix/lines"
"${train[@]}" --tune-receipts "$mix/lines/ocr.pth" --corpus "$mix/register/pages.jsonl" \
  --font-dir "$run/engine/fonts" --reader-steps 6000 --seed 9203 --output-dir "$mix/page"
```

[Export this checkpoint](../../apps/ios/README.md#export-another-checkpoint) to enable local contrast correction and narrow receipt fields. Older exports omit the `register` flag and keep their original receipt preprocessing.

### Adapt an existing scene model to small print

Reuse [`sample` and `revision`](#read-a-page), [`fonts`](#mixed-directions), [`render` and `train`](#dense-pages-and-narrow-fields). Use a fresh `mix` directory.

```sh
uvx --from huggingface-hub hf download frgfm/holocron-ocr mobile/ocr.pth --revision "$revision" --local-dir "$sample"
"${render[@]}" --layouts form ledger columns --captures clean fax --seed 4208100 --pages 600 --output "$mix/forms"
"${render[@]}" --layouts receipt register --captures scan thermal --seed 4209100 --pages 600 --output "$mix/till"
pages=(--corpus "$mix/forms/pages.jsonl" --font-dir "$run/engine/fonts")
"${train[@]}" "${pages[@]}" --tune-lines "$sample/mobile/ocr.pth" "$mix/till/pages.jsonl" \
  --detector-steps 3000 --line-weight 0.65 --output-dir "$mix/detect"
"${train[@]}" "${pages[@]}" --tune-print "$mix/detect/ocr.pth" --reader-steps 10000 --output-dir "$mix/print"
```

This updates only the upright decoder and print corrections. Check camera photos before [exporting to iPhone](../../apps/ios/README.md#export-another-checkpoint).

### Mixed-direction results

Page character error rate (CER) on synthetic images with full-precision ONNX and `--scan`. Lower is better.

| Synthetic images | Upright CER | Mixed CER |
|---|---:|---:|
| 384 labels and dispatch sheets | 51.61% | 3.55% |
| 96 mock plate sheets | 71.98% | 6.40% |
| 48 documents with a vertical margin label | 2.67% | 1.23% |
| 297 earlier documents | 11.224% | 11.220% |
| 120 additional SYNTH-OCR pages | 12.320% | 12.336% |

The 384 images cover 96 sources, two renderers, two captures and 13 held-out font families. These are regression checks. See [iPhone timings](../../apps/ios/README.md#scan-text).

### Code localization results

The format 4 ONNX model matched all 384 codes on those images. On 64 additional dispatch sheets rendered three ways (Rust, seed 2721492, clean, photo and scan), it matched 192 of 192 barcodes and 191 of 192 QR codes. Neither set produced extra boxes. All 933 synthetic pages without codes kept the same transcript as format 3. These checks used `--scan`.

Small or blurred labels can be missed. Nearby QR codes can merge on patterned backgrounds. Test on representative photos and check the outline before relying on a crop.

### Fields and plates

Reuse [`render` and `mix`](#dense-pages-and-narrow-fields). Format 6 freezes the print and receipt weights. For narrow receipt fields, replace the benchmark's thermal checkpoint below with `$mix/page/ocr.pth`.

```sh
"${render[@]}" --layouts columns catalog contract register receipt invoice statement --pages 168 --seed 5182000 --output "$mix/paper"
"${render[@]}" --layouts screen equipment vehicle graphics dispatch plates --pages 720 --seed 5180000 --output "$mix/street"
python -m references.recognition.train_mixed "$mix/receipt/ocr.pth" --seed 9104 \
  --documents "$mix/paper/pages.jsonl" --scenes "$mix/street/pages.jsonl" --font-dir "$run/engine/fonts" \
  --code-steps 28000 --field-steps 42000 --output-dir "$mix/fields"
```

Evaluate one held-out crop per record. Compare `counts.exact_pages` with `counts.pages`.

```sh
python -m references.recognition.evaluate_document "$mix/fields/ocr.pth" --field --jsonl crops/pages.jsonl --output results.json
```

Check plate letters and digits before copying. [iPhone export](../../apps/ios/README.md#export-another-checkpoint)

### Screens and signs

Start with [Fields and plates](#fields-and-plates) or a refined checkpoint. Regenerate signs for paired words. Joint training averages late weights and refreshes normalization after at least 3,520 detector updates.

```sh
"${render[@]}" --layouts panel labels dispatch columns register graphics screen equipment \
  --pages 384 --seed 6240000 --output "$mix/blocks"
"${render[@]}" --layouts signs --captures photo --pages 3072 --seed 7500000 --output "$mix/signs"
signs=(python -m references.recognition.train_mixed \
  --documents "$mix/blocks/pages.jsonl" --scenes "$mix/signs/pages.jsonl")
"${signs[@]}" "$mix/fields/ocr.pth" --font-dir "$run/engine/fonts" --seed 913883 \
  --detector-steps 16000 --field-steps 14000 --output-dir "$mix/scene"
"${signs[@]}" "$mix/scene/ocr.pth" --seed 310792 \
  --detector-steps 12000 --refine-steps 7200 --output-dir "$mix/refined"
```

The second run freezes the reader and refits reading order on `labels` and `dispatch`. Set `--detector-steps 0` for crop correction alone. Omit both `--field-steps` and `--refine-steps` to tune only the oriented detector on shifted and rescaled signs.

[Export](../../apps/ios/README.md#export-another-checkpoint) with `--ios18` for accelerated detection. Use `--captures camera` for crowded signs with varied spacing, exposure and motion blur. Swift ranks overlapping readings by visual confidence, length and agreement. Build 697 adds 81 coefficients to the three original `sign_votes` weights. We fitted them on 157,190 synthetic readings with 820 AdamW steps and cosine decay (seed 632551). See `sign_ranking` in the checkpoint. Folding six batch norms into the direction convolutions with `fuse_conv_bn_weights` saved 96 parameters.

A full joint fit resets the key profile and falls back to default voting. To preserve calibration, use `--joint-weight 0.2` to retain 20% of the update or `--detector-steps 0 --field-steps 2000` to tune only 304 visual offsets.

### Isolated characters

Train the Swift reader's key profile after joint training. Use blank labels for icons and replay plates to preserve their accuracy.

```sh
"${render[@]}" --layouts keyboard controls --captures clean camera --pages 2600 --seed 7541513 --output "$mix/keys"
"${render[@]}" --layouts plates vehicle --captures clean photo --pages 240 --seed 681920 --output "$mix/replay"
python -m references.recognition.train_mixed "$mix/refined/ocr.pth" --seed 504539 \
  --documents "$mix/replay/pages.jsonl" --scenes "$mix/keys/pages.jsonl" \
  --detector-steps 0 --key-steps 7200 --output-dir "$mix/buttons"
```

### Automatic receipts

Train the receipt router on [receipts](../../synthetic/README.md#forms-and-receipts), documents and scenes. If you skipped key training, use `$mix/refined/ocr.pth` instead.

```sh
"${render[@]}" --receipt-layouts "$run/engine/layouts.jsonl" --layouts receipt register \
  --captures photo scan --seed 9200000 --pages 2048 --output "$mix/tickets"
python -m references.recognition.train_router "$mix/buttons/ocr.pth" "$mix/photo.pth" \
  --pages "$mix/tickets/pages.jsonl" "$mix/blocks/pages.jsonl" "$mix/signs/pages.jsonl"
```

The 146-parameter classifier reads a thumbnail. Folding redundant reading-order biases frees 144 parameters. Export all five graphs together. Test unseen stores, faint totals and portrait photos of other subjects. Explicit `--receipt` and `--field` requests bypass the classifier.

## Prepare training data

Use Python 3.11 or later and stable Rust. The `ocr` group builds the local extension and installs the evaluation tools.

```sh
uv sync --locked --group ocr --extra scripts
source .venv/bin/activate
run=checkpoints/ocr
python scripts/prepare_fonts.py --manifest synthetic/fonts/ocr-print.json --output "$run/engine/fonts" --quiet

python -m synthetic.documents --font-dir "$run/engine/fonts" \
  --manifest synthetic/fonts/ocr-print.json --renderers rust --detail line \
  --held-out "Atkinson Hyperlegible" "Barlow Condensed" Bitter Cousine "DM Sans" \
  "IBM Plex Sans" "Libre Franklin" Merriweather "Space Grotesk" Spectral Ubuntu \
  "Zilla Slab" "Noto Serif" --seed 160000 --pages 252 --output "$run/v2/rust"
python -m synthetic.documents.audit "$run/v2/rust/pages.jsonl"
```

The [print engine](../../synthetic/README.md) needs an empty output directory. It records source IDs, split, font hashes and image hashes. The compact trainer verifies the fonts and streams 16 pages at a time.

The mixed run also uses the following fixed windows of the SYNTH-OCR training split. The first three reproduce the earlier development and training manifests. The new evaluation panel keeps one page per source outside all three. The new training window excludes the evaluation sources and held font families. Keep the two development panels out of training too.

```sh
python -m references.recognition.prepare_synth_ocr "$run/pleias-dev" --offset 0
python -m references.recognition.prepare_synth_ocr "$run/pleias" --offset 1000
python -m references.recognition.prepare_synth_ocr "$run/pleias-train" --offset 200 --batches 5
python -m references.recognition.prepare_synth_ocr "$run/v2/test" --offset 73000 --batches 7 \
  --holdout "$run/pleias-train/pages.jsonl" "$run/pleias-dev/pages.jsonl" "$run/pleias/pages.jsonl"
python -m references.recognition.prepare_synth_ocr "$run/v2/train" --offset 3000 --batches 50
```

## Train, export and evaluate

Choose a new directory for the ONNX bundle. Export writes the three models and metadata together and refuses to overwrite an existing directory.

```sh
python -m references.recognition.train_document --font-dir "$run/engine/fonts" \
  --corpus "$run/v2/rust/pages.jsonl" --synth-ocr "$run/v2/train/pages.jsonl" \
  --reserve "$run/pleias-dev/pages.jsonl" "$run/pleias/pages.jsonl" "$run/v2/test/pages.jsonl" \
  --reader-steps 125000 --refine-steps 18000 \
  --output-dir "$run/v2/release"

python -m references.recognition.export "$run/v2/release/ocr.pth" "$run/v2/release/int8" \
  --corpus "$run/v2/rust/pages.jsonl"
python -m references.recognition.evaluate_document "$run/v2/release/int8" --scan \
  --jsonl "$run/v2/test/pages.jsonl" --output "$run/v2/release/test.json"
```

To train exclusively on locally generated examples, omit the SYNTH-OCR downloads, `--synth-ocr` and `--reserve`. For a smoke test set `--detector-steps 3 --layout-steps 12 --reader-steps 8 --refine-steps 2` and use a separate output directory. Export without `--corpus` for full precision. The 8-bit export calibrates the convolutional models on training pages and keeps the small layout network in floating point.

- **Detection** groups adjacent pixels before a small U-Net, then expands the output to line centers and top and bottom distances. On scans, the pipeline corrects perspective when it can identify a distorted sheet. Otherwise it estimates tilt from the page's edges. It maps all boxes back to the input.
- **Recognition** mixes live strips and perspective-corrected crops. It increases line length and degradation over time. The 32-row reader predicts one frame per four columns. Connectionist temporal classification (CTC) learns the sequence. A second loss uses glyph advances to guide alignment on live renders. It shares the same logits and adds no inference weights.
- **Refinement** introduces worn print, compressed characters, missing scanlines and historical spelling. It averages the reader weights before and after this pass. Only one reader runs at inference.
- **Reading order** uses the relative position and overlap of two boxes, the surrounding lines and simple text statistics. Training shuffles lines and injects detection errors. Each line receives a role and a score against every other line. For dense pages the model processes at most 512 lines at once. This changes the context available for each vote and reduces peak memory.

The default 62,500 reader updates sample two million lines. The command above samples 4,576,000 lines across both passes. Draws can revisit a page crop. The mixed pool contains 252 local pages and 984 eligible SYNTH-OCR pages, with 126,008 annotated lines in 700 source groups. The live renderer samples 68 font files from 49 families.

The measured configuration uses seed 610, 14,000 detector updates on CPU, 80,000 layout updates on one CPU thread and 125,000 reader updates on Apple MPS. The final 18,000 updates continue the same reader with seed 611. Omitting both detector overrides uses the main device. Weights and timings can vary by device.

The selected stages took about 107 minutes in total on a shared M3 Pro. A full command replay used the previous four-role layout. We repeated the complete five-role layout stage separately after adding running headers. Across those runs, all 122 detector, reader and layout tensors in the release matched exactly.

The published run used local pages that labeled running heads as `body`. New pages label them as `header`, matching SYNTH-OCR. Regenerate older local corpora to train this role. Expect different layout weights when training on the corrected labels.

## What changed

| Component | Original mixed checkpoint | Compact checkpoint |
| --- | ---: | ---: |
| Line detector | 71,219 | 40,956 |
| Line reader | 532,522 | 238,269 |
| Reading order and roles | 40,804 | 12,858 |
| **Parameters** | **644,545** | **292,083** |

The compact model uses one channel, 32 rows, 172 output symbols plus the CTC blank and four residual temporal blocks. Each block projects 96 channels down to 40 before applying a horizontal convolution. The layout model compares distances relative to the page and the dimensions of each line. It uses text length, digit and capital fractions, space count, a final hyphen and an initial lowercase character. The model learns from the known reading order. At inference it sees only predicted text and boxes.

We used three synthetic development panels of 36, 27 and 23 pages, 14 simulated PDF scans and 42 simulated photos. The first two panels share one source. Data, training budget, preprocessing and architecture all changed from the [original mixed recipe](https://github.com/frgfm/Holocron/blob/915b003332c382a05b67497c9c6838a96e9ca547/references/recognition/DOCUMENTS.md).

## Accuracy

Character error rate (CER) divides the number of inserted, deleted and substituted characters by the reference character count. Lower is better. Isolated lines use the known text regions. Page scores start from pixels and include missed and extra lines, whitespace and reading order.

| CER | Original mixed | Compact INT8 | [Indra Tiny](https://huggingface.co/datalab-to/indra-tiny) | [Pleias OCR](https://pleias.ai/blog/pleias-ocr) |
| --- | ---: | ---: | ---: | ---: |
| New synthetic sources, isolated lines | 12.55% | 1.72% | 3.23% | 1.66% |
| New sources, lines up to 18 px tall | 16.27% | 2.37% | 4.56% | 2.34% |
| New sources, complete pages | 44.37% | 12.16% | 12.37% | 7.61% |
| Earlier synthetic panel, isolated lines | 14.33% | 2.43% | 3.72% | 1.56% |
| Earlier panel, complete pages | 38.89% | 14.86% | 22.31% | 9.58% |
| [SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) receipt regions | 31.98% | 15.07% | 12.45% | 11.55% |
| [Tapuscorpus](https://github.com/HTR-United/tapuscorpus) French typewriting | 46.70% | 16.59% | 49.57% | 8.29% |

These are local runs. The earlier 127-page panel and real line sets were measured after the first training round. Those results motivated further synthetic experiments. The 58 new sources and 112 local renders stayed separate until the final checkpoint was fixed. No real images, real labels or other OCR predictions entered training. External systems may have seen related documents.

On the 58 new SYNTH-OCR pages the reader made 2,927 edits in 170,669 characters. It read 78.5% of the 7,768 lines exactly. Pleias made 2,836 edits and read 89.0% exactly. Page assembly remains a limitation. On 6,593 matched lines, putting identical predictions in reference order reduced error from 8.67% to 1.84%. That diagnostic omits unmatched lines.

The local test rendered 56 new templates twice, through Rust and PDF, with 13 held-out font families. It produced 1.92% isolated-line CER and 6.01% page CER. The model recovered 7,303 of 10,246 cells with the correct text, row and column. The real line sets cover 19,385 nonempty regions with positive area on 361 receipts, uppercased for comparison, and 4,136 typewritten lines on 148 pages from Alix Chagué's Tapuscorpus (CC BY 4.0).

### Public document benchmarks

| Metric | Original mixed | Compact INT8 | Compact body only | Indra Tiny | Pleias OCR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical reading CER, lower is better | 31.02% | 7.02% | 7.46% | 5.37% | — |
| olmOCR-Bench pass rate, higher is better | 26.6% | 36.5% | 41.2% | 53.6% | 73.3% |

The [FineBooks scorer](https://github.com/finebooks/bhl-ocr-eval/releases/tag/board-2026-12-15) normalizes reading text across 2,165 [historical pages](https://huggingface.co/datasets/finebooks/bhl-impact-gt). We reproduced the published Indra result from its predictions. Filtering out predicted page furniture reduced recall on these books. Keep the full text for transcription.

The [olmOCR-Bench](https://github.com/allenai/olmocr/blob/main/olmocr/bench/README.md) run used identical grayscale renders of all 1,403 pages, no PDF text layer and one Markdown output per configuration. The official grader averages eight categories over 8,413 checks. The compact model passed 50.7% of dense small-print checks and 52.5% of multi-column checks. It has no math specialist and scored zero in both math categories. It remains well behind the general-purpose systems on this benchmark.

### CPU measurements for the original 0.1.0 release

| Apple M3 Pro | Parameters | One line | Page median | Pages/s | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original mixed PyTorch | 644,545 | 0.915 ms | 1,132 ms | 0.79 | 2,682 MiB |
| Compact PyTorch | 292,083 | 0.693 ms | 751 ms | 1.25 | 2,513 MiB |
| Compact ONNX FP32 | 292,083 | 1.141 ms | 202 ms | 4.85 | 424 MiB |
| Compact ONNX INT8 | 292,083 | 0.447 ms | 155 ms | 6.43 | 443 MiB |

One line measures the batch-one 32×512 forward pass on one CPU thread. Page runs use three threads and include file loading through ordered text on 12 fixed development images. Values are medians across five fresh processes for lines and three for pages. Peak RSS includes runtime libraries. Larger workloads can use more memory.

The INT8 bundle uses 388,717 bytes including metadata. On 100 development pages, line CER changed from 2.65% in FP32 to 2.68% in INT8. Page CER was 7.77% in both. The [measurement archive](https://github.com/user-attachments/files/36503454/Holocron-OCR-measurements.zip) includes raw counts, input hashes, model sizes and benchmark conditions.

### Recreate the 58-source test

These commands use Bash or Zsh. Exclude all earlier source IDs and the extra development slice. Pool the character and edit counts across both windows.

```sh
blocked=("$run/pleias-dev/pages.jsonl" "$run/pleias/pages.jsonl" "$run/pleias-train/pages.jsonl"
         "$run/v2/train/pages.jsonl" "$run/v2/test/pages.jsonl")
python -m references.recognition.prepare_synth_ocr "$run/v2/extra-dev" --offset 16000 --batches 8 \
  --holdout "${blocked[@]}"
python -m references.recognition.prepare_synth_ocr "$run/v2/fresh" --offset 45000 --batches 16 \
  --holdout "${blocked[@]}" "$run/v2/extra-dev/pages.jsonl"
python -m references.recognition.prepare_synth_ocr "$run/v2/fresh2" --offset 90000 --batches 12 \
  --holdout "${blocked[@]}" "$run/v2/extra-dev/pages.jsonl" "$run/v2/fresh/pages.jsonl"
for name in fresh fresh2; do
  python -m references.recognition.evaluate_document "$run/v2/release/int8" --scan \
    --jsonl "$run/v2/$name/pages.jsonl" --output "$run/v2/release/$name.json"
done
jq -s 'map(.results.all.counts) | {
  line_cer: ((map(.rectified_errors) | add) / (map(.rectified_characters) | add)),
  page_cer: ((map(.errors) | add) / (map(.characters) | add))
}' "$run/v2/release/fresh.json" "$run/v2/release/fresh2.json"
```
