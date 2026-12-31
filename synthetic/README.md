# Synthetic print data for OCR

Generate English and French page images and ground truth for detection, recognition, reading order and table structure. All renderers and captures share the source text, layout and reading order.

Run the generator from the repository root with `python -m synthetic.documents`. Generation needs Python 3.11 or later, NumPy, Pillow and the local Rust extension. The [training recipes](../references/recognition/COMPACT.md) also need PyTorch. The [iPhone app](../apps/ios/) runs independently with its bundled weights.

## First batch

Install stable Rust and uv. From the repository root, prepare the [font manifest](fonts/ocr-print.json) once. It pins the files, source revisions, checksums and licenses. No document, image or text corpus is downloaded. Rendering runs offline.

```sh
uv sync --locked --only-group synthetic
run=checkpoints/ocr/engine
uv run --no-sync python scripts/prepare_fonts.py --manifest synthetic/fonts/ocr-print.json \
  --output "$run/fonts" --quiet
uv run --no-sync python -m synthetic.documents \
  --font-dir "$run/fonts" --manifest synthetic/fonts/ocr-print.json \
  --pages 14 --seed 140 --detail character --output "$run/example"
uv run --no-sync python -m synthetic.documents.audit "$run/example/pages.jsonl"
uv run --no-sync python -m synthetic.documents.review "$run/example/pages.jsonl"
```

Open `review.html` in the output directory. Select a line in the transcript or its outline on the page. Switch renderers and capture settings to inspect the same content. The viewer embeds labels for the first 168 images by default and loads the adjacent images. Set `--limit` to change this. The output directory must be empty when generating a new corpus.

## Fast browser-free generation

Use the Rust renderer for bulk training data. The sync above builds the extension. Use `--threads 1` per worker when distributing shards across many processes. The default allows four workers on large images.

```sh
uv run --no-sync python -m synthetic.documents \
  --font-dir "$run/fonts" --manifest synthetic/fonts/ocr-print.json \
  --renderers rust --detail line --seed 42000 --pages 112 --output "$run/rust"
uv run --no-sync python -m synthetic.documents.audit "$run/rust/pages.jsonl"
```

In Python, pass `renderers=("rust",)` to `variants` for direct, in-memory consumption. Pillow remains the default. Neither path starts a browser. Use `--renderers rust chromium pillow --detail character` with the browser dependencies below to compare the same source with all three rasterizers.

Python chooses the seeded document, wrapping and capture parameters. Rust applies the ink spread, geometric transform, blur and shading. The [Rust extension](renderers/rust/src/lib.rs) uses Swash to shape Latin text with kerning, ligatures and variable weights. It rasterizes glyphs at quarter-pixel horizontal offsets. The bitmap cache lives for one group of lines with matching font settings. Character positions within a ligature divide the advance equally. Renderers share the text and reading order, while each measures its own ink and annotation geometry.

Export keeps one write in flight. It saves the camera JPEG directly. The training loader converts color to grayscale when reading an image.

## Mixed directions and graphics

Add `--layouts labels margin dispatch plates` to the [generation command](#fast-browser-free-generation) for rotated and mirrored label pairs, sideways margin text, illustrated shipping sheets and mock plates. The default layouts stay horizontal.

[Field training](../references/recognition/COMPACT.md#fields-and-plates) uses `screen`, text-free `graphics`, `equipment` labels and `vehicle` plates.

Use `panel` for short blocks and `signs` for [storefronts](../references/recognition/COMPACT.md#screens-and-signs). Each sign has its own plane. Its words share a baseline and restart `column` at zero. Try `--layouts signs keyboard controls monitor screen --captures clean camera` for paired views. Icons and logos have boxes but no transcript.

Only `dispatch` needs the optional ZXing-C++ encoder (`uv sync --locked --only-group ocr-symbols`). Choose **Graphics and codes** in the viewer to inspect charts, icons, plates and codes. Printed captions stay in the transcript. Encoded values stay in the annotations, even after simulated damage.

For [code localization training](../references/recognition/COMPACT.md#mixed-directions), the trainer streams rotated and reflected crops, including Code 39, Code 128, EAN-8, EAN-13 and QR symbols. It records the target area before it erases bars or finder patterns. Text, charts and ruled tables teach the detector what to ignore. ZXing-C++ generates the symbols. The loss uses only their location and type.

## Photographing synthetic scenes

For custom backgrounds, pass `--backdrops scenes.jsonl` with unlettered synthetic images relative to the manifest.

```json
{"image":"shop.jpg","kind":"signs","split":"train","panels":[[34,72,416,46,412,97,36,140]]}
{"image":"desk.jpg","kind":"table","split":"train"}
```

List corners clockwise from the top left in upright pixels. Use one panel per sign or keyboard legend, one for a dark `display`, and none for a `table`. For `signs`, optional `roles` assign `shop`, `sale`, `route`, `notice`, `exit` or `level` to each panel. Use separate files for `train` and `held`. Each example records the background hash.

## Forms and receipts

Add `--layouts form receipt register --captures clean archive camera` to the [generation command](#fast-browser-free-generation) for matched views. Keep each source in one split.

- `form` covers fax sheets, requests, inspections and memos. Fine-print training simulates rules touching letters.
- `archive` scans worn print with uneven exposure, specks and printer dots. Use `fax` for scan streaks or `thermal` for curled, faded paper.
- `camera` mixes close crops and portrait frames at 3:4, 2:3 and 9:16.

English and French receipts record `fields.company`, `fields.date` and `fields.total` with corresponding line `kind` tags. Discounts, tax and change use integer cents. Only the final rounded amount gets the `total` tag. See [training](../references/recognition/COMPACT.md#thermal-receipts).

Use `--layouts register` for faded print, separate quantities and grouped whole-unit prices.

To match real layouts, run Apple Vision once on a Mac. Use training photos you can process. The JSONL contains only image dimensions and text rectangles. Keep photos of the same slip or store template in one split.

```sh
xcrun swift synthetic/receipt_layouts.swift receipts/*.jpg > "$run/layouts.jsonl"
uv run --no-sync python -m synthetic.documents --font-dir "$run/fonts" --manifest synthetic/fonts/ocr-print.json \
  --receipt-layouts "$run/layouts.jsonl" --layouts receipt register --captures photo --renderers rust \
  --pages 100 --detail line --output "$run/slips"
uv run --no-sync python -m synthetic.documents.review "$run/slips/pages.jsonl"
```

The renderer groups fragments into rows and columns, skips slips with fewer than five usable rows and invents each transaction. It runs offline on Linux too. Use separate geometry files for [training and evaluation](../references/recognition/COMPACT.md#automatic-receipts).

## Control the data distribution

- **Layout** cycles through invoices, account statements, technical catalogs, directories, newspapers, scientific papers and contracts. Use `--layouts directory catalog` to focus on dense small print. Use `--languages fr` to generate French only.
- **Reading order** runs down two to eight columns in `columns` (zero-based `column` labels) and across rows in `ledger`. Try [training on both](../references/recognition/COMPACT.md#dense-pages-and-narrow-fields).
- **Type** samples a family before a face. It varies font size, tracking and weight across headings and body text. The renderer requests the weight in each line's metadata. A fixed face retains its own weight. Variable fonts clamp to their supported range. The page grammar produces references, names, prices, balances, quantities, units, dates and synthetic prose.
- **Rendering** supports Pillow, Rust, Chromium and PDF. The optional Chromium backend shapes text in the browser with local fonts, kerning and ligatures. The PDF path prints the same text strips to vector PDF and rasterizes them with PDFium. All paths place measured ink in the same page slots. The PDF is an intermediate representation. The output contains raster images.
- **Capture** cycles through `clean`, `scan`, `copy` and `photo`. Explicit `--captures clean camera` renders both for each source. Scans, copies and faxes use grayscale. Photos simulate RGB camera sampling, perspective, light and focus. `camera` increases the range of viewing angles and illumination.
- **Volume** is source count times selected renderers times explicit captures. A fixed seed denotes a source index. With the same configuration, starting at seed 100 for 50 sources reproduces indices 100 through 149 of a run starting at zero. Use distinct seed ranges for shards. The Python iterator `synthetic.documents.variants` consumes inspected font records and yields one image and label dictionary at a time.
- **Splits** keep all styles of a family together. Use disjoint seed ranges as well. The default holdout consists of Noto Serif and Ubuntu. `--split held` renders only held-out families. Training rejects a held corpus. Evaluation checks source IDs against the checkpoint so a scan cannot test a model trained on the same clean source.

## Compare renderers on held-out pages

The browser backends require optional packages and a local Chromium executable. The following commands use Bash or Zsh. Keep the same font lists and order across runs. For exact pixel comparisons also keep the Python, platform, font rasterizer and browser versions fixed.

```sh
uv sync --locked --group ocr --group ocr-render
export PLAYWRIGHT_BROWSERS_PATH="$PWD/checkpoints/ocr/engine/browsers"
uv run --no-sync python -m playwright install --only-shell chromium

run=checkpoints/ocr/engine
fonts=(--font-dir "$run/fonts" --manifest synthetic/fonts/ocr-print.json
       --held-out "Atkinson Hyperlegible" "Barlow Condensed" Bitter Cousine
       "DM Sans" "IBM Plex Sans" "Libre Franklin" Merriweather "Space Grotesk"
       Spectral Ubuntu "Zilla Slab" "Noto Serif")
uv run --no-sync python -m synthetic.documents "${fonts[@]}" \
  --seed 42000 --pages 112 --renderers pillow chromium --detail line --output "$run/learning"
uv run --no-sync python -m synthetic.documents "${fonts[@]}" \
  --seed 84000 --split held --pages 14 --renderers pillow chromium pdf \
  --captures clean scan copy photo --detail character --output "$run/evaluation"
uv run --no-sync python -m synthetic.documents.audit "$run/learning/pages.jsonl"
uv run --no-sync python -m synthetic.documents.audit "$run/evaluation/pages.jsonl"
uv run --no-sync python -m synthetic.documents.review "$run/evaluation/pages.jsonl"
```

To train the [compact model](../references/recognition/COMPACT.md#train-export-and-evaluate) on this corpus, use the same font directory. The trainer checks the font hashes and reads 16 pages at a time. Evaluate on the held-out manifest to compare accuracy across renderers and capture modes.

```sh
uv run --no-sync python -m references.recognition.train_document --font-dir "$run/fonts" \
  --corpus "$run/learning/pages.jsonl" --output-dir "$run/print"
uv run --no-sync python -m references.recognition.evaluate_document "$run/print/ocr.pth" \
  --scan --jsonl "$run/evaluation/pages.jsonl" --output "$run/print/evaluation.json"
```

## Output contract

`recipe.json` contains the configuration, dependency versions, font hashes, counts and SHA-256 of `pages.jsonl`. Each JSONL row names a relative PNG or JPEG file and its hash. The manifest is finalized only after every image has been written.

- `source_id` groups paired renderings. `page_id` identifies a renderer and capture. For a flat page `transform` maps source coordinates into the captured image. For a curled slip pass the matrix, points, `acquisition.curl` and `source_size` to `synthetic.documents.capture.project_capture`. Image coordinates start at the upper left and increase rightward and downward.
- `lines` is in reading order. Each entry contains text, a zero-based order, block, role, finer-grained kind, font information, the original ink rectangle and the projected quadrilateral. Corners follow the original text's top left, top right, bottom right and bottom left, even after rotation or reflection. `bbox` encloses those corners. Geometry represents the ink before blur, spread and sensor noise.
- A rotated or mirrored line has a `source_quad`, `mirrored` and clockwise `angle` in degrees. Projected lettering has a `source_quad` and `perspective: true`. Use the final `quad` or character edges for supervision.
- A line's optional `region` indexes the page's `regions` list. The chart rectangle covers the plot. A title, tick or axis label can belong to the chart while sitting outside the plot.
- Cell entries include zero-based row and column, column span and the full projected cell outline. Grouped table headers cover multiple columns. The current OCR model only scores the anchor cell and text. It does not predict spans.
- `--detail word` includes word quads and half-open character offsets. `--detail character` adds a pair of top and bottom points for every advance boundary. Code point i lies between boundaries i and i+1, including spaces. These are typographic positions. Several characters can share ink in a ligature. `--detail line` minimizes storage.
- The audit checks page and manifest hashes, reading order, projected corners, clean box intersections, character coverage, word offsets, character edges and table occupancy. It flags crops with less than 24 grayscale levels of local contrast including a two-pixel margin. This is a diagnostic for erased text. It cannot certify legibility.

The evaluation reports full-page CER, axis-aligned crop CER and rectified crop CER separately. The last two use known annotations. Inference on an unknown document has access only to pixels.

## Historical format 1 pilot

The [measurement archive](https://github.com/user-attachments/files/36503454/Holocron-OCR-measurements.zip) includes raw counts and SHA-256 hashes. The local baseline used 256 images from the four-layout generator. The print run used 112 source pages from the seven layouts here, each rendered with Pillow and Chromium. It sampled 49 training font families. Each mixed run added the same 133 SYNTH-OCR pages. The four checkpoints share the same 644,545-parameter architecture, initial line reader and optimizer step counts. The new recipe also changes line rectification, detector targets and sampling, so this comparison measures the combined effect.

- **Generation** produced 224 training images and 168 held images. The 168 images are 12 renderings of each of 14 sources using 13 held-out font families. Of 23,712 held lines, 19,619 were at most 18 pixels high after projection. The audit found no geometry violations or low-contrast lines. Replaying a two-source slice reproduced all 24 image hashes and annotations.
- **Acquisition** changed accuracy even on the same text. Across 42 views per capture, the older mixed model scored 40.22% page CER on clean pages, 42.72% on scans, 44.46% on copies and 49.11% on photos. After fixing a thresholding issue that erased punctuation, we rescored the 42 photocopies and reused the other 126 predictions after verifying identical image hashes and labels. These numbers include the original models only.
- **Transfer** compares one simulated PDF scan per held source against a separate 27-page SYNTH-OCR panel. The PDF rasterization path was absent from training. The templates and grammar were shared with the new training set. The SYNTH-OCR panel has been inspected during development. Treat both as diagnostics. Scan correction was enabled throughout.

| Page training | PDF scans CER ↓ | PDF detection F1 ↑ | SYNTH-OCR CER ↓ | SYNTH-OCR detection F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Original local generator | 50.31% | 60.78% | 67.14% | 47.45% |
| Original + 133 Pleias pages | 42.88% | 92.80% | **40.23%** | **82.58%** |
| Print engine | **6.68%** | **97.02%** | 46.82% | 70.49% |
| Print engine + 133 Pleias pages | 13.07% | 96.94% | 45.58% | 79.15% |

The new engine improved the result of training solely on locally generated data by 20.32 percentage points on SYNTH-OCR. The previous mixed checkpoint still had the lowest error on that panel. The print checkpoint recovered 244 of 1,285 table cells on the simulated PDF scans when the exact text, row, column and box match were all required. High line detection F1 alone can conceal substantial structure errors.

These are single-seed comparisons on synthetic pages. The PDF test covers 14 sources and the SYNTH-OCR panel has been used repeatedly for diagnostics. Neither establishes accuracy on real documents or state-of-the-art performance.
