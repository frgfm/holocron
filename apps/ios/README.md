# Holocron for iPhone

Scan printed English and French offline on iOS 17 or newer. Use the bundled model or
[train a reader for your own documents](../../references/recognition/COMPACT.md#train-an-invoice-reader-for-iphone)
and bundle it with the same SwiftUI app. The app has no server, API key, Python runtime or third-party Swift dependencies.

## Run the app

All checkouts share one [Core ML archive](https://huggingface.co/frgfm/holocron-ocr/tree/main/print) per Mac user at `~/Library/Caches/holocron/ocr.zip`. The [build script](../shared/models.sh) checks SHA-256 and downloads the pinned version only on a cache miss. Switching versions replaces the archive after verification. Rebuilds of the cached version and all scans work offline.

On a Mac with Xcode and XcodeGen, run these commands from the repository root.

```sh
cd apps/ios
xcodegen generate
open Holocron.xcodeproj
```

For a simulator, choose an iPhone destination and press **⌘R**. For a physical phone, choose your team in **Signing & Capabilities**. Change the bundle identifier if Xcode asks for a unique one. Select the paired iPhone and press **⌘R**. See [Apple’s device setup](https://developer.apple.com/documentation/xcode/running-your-app-on-simulated-or-physical-devices).

## Scan text

Choose **Holocron → Try mixed directions** to inspect upright, vertical, upside-down and mirrored print. **Text** keeps the line angles and makes mirrored words readable.

Allow camera access. In any mode, tap the part of the page you want to focus on. A prune square marks the target. The camera also adjusts exposure there when supported. Switch modes above the shutter.

- **Photo** opens by default. Press the shutter to capture a still, correct small tilts and run OCR once. Use it for fine print.
- **Receipt** reads a till slip from the shutter or Photos. Try **Holocron → Try a receipt**.
- **Live** highlights recognized lines as you aim. The caption shows the line nearest the center. Tap **Pause** to review and copy the last analyzed frame. **Camera** resumes Live.
- **Field** reads the center strip up to 15 times a second. Pause to level the text and edit it.

**Photos** reads an existing image. **Pages** opens the system document scanner for page correction and multipage capture. Use the arrows to read each page.

On **Page**, select a line or drag with **Select area** to read a crop. **Whole image** restores the page. **Text** shows the layout until you edit a field, then shows the corrected copy. **Camera** discards the scan.

Copy stays local. **Page options → Copy across devices** shares only text via Handoff for two minutes.

All modes check for faint or reversed print before detecting lines. If grayscale loses contrast, OCR can use a single color channel. The app adjusts only the copy it reads. Glare and very low contrast can still hide characters.

### Check a receipt

Receipt mode reads each row from left to right so a price stays beside its item. If the slip shows a rounding adjustment, check the final amount. Tap a value to edit it or its image to see the source line on **Page**. Choose between competing totals and confirm flagged digits. **Copy expense** requires all three fields and copies one tab-separated row. Always check the amount. To retry any scan, use **Page options → Read as receipt**.

### Barcodes and QR codes

Tap **Holocron → Try barcodes and QR**, choose a photo or freeze a live frame. Select an outline or a thumbnail in **Codes**. **Text** keeps the printed captions.

**Read code** asks Apple Vision to decode that crop on device. The example contains `LOT-FG8VCVG4X` and `9359076466588`. The app lets you copy a value only when all readable matches agree. It never opens links. Unreadable codes stay outlined.

Except in Field, a miss on images up to 768 pixels triggers a 320-pixel retry. Nearby codes can share an outline.

### Timing and layout

Word positions are estimates. The reader locates spaces as it decodes each line, refines the gaps against the image and maps them back to page coordinates. The Text tab uses an in-memory PDF with selectable system type. It keeps the space occupied by figures and images empty. Opening Text requires no additional OCR pass.

Live accepts at most five frames per second, skipping frames while the model is busy. It uses up to 1,920 pixels on the long side and skips tilt correction to keep highlights aligned with the preview. Hold the phone steady and level. The timer includes page correction, OCR and code localization. It excludes capture, image decoding, model loading, display and optional code reading. Check names, amounts, accents and punctuation against the original.

The app uses CPU. In an earlier mixed-direction build, 22 stored images on an iPhone 13 mini took a median 116 ms on CPU, 113 ms with the Neural Engine allowed and 139 ms with the GPU allowed. Transcripts matched across settings.

In the iOS simulator, **Photos** loads a picture into the viewfinder. **Photo** waits for the shutter. **Live** automatically reads the loaded frame once. **Clear** removes it. Continuous capture, focus, the flashlight and the document scanner require a physical device.

## Export another checkpoint

On Apple Silicon, start at the repository root with a [compact PyTorch checkpoint](../../references/recognition/COMPACT.md), stable Rust, uv and Python 3.11. The exporter needs a new output directory. It verifies the saved models with the local Core ML runtime. To use your own export, set the Xcode target’s user-defined build setting `HOLOCRON_MODELS` to the absolute path of the directory containing `ocr.json` and the model packages. Clear it to return to the published weights.

```sh
uv sync --locked --group ocr --extra coreml --inexact
.venv/bin/python -m references.recognition.export_coreml \
  checkpoints/ocr/mixed/model/ocr.pth checkpoints/ocr/mixed/coreml
```

The default model supports Field and [thermal receipts](../../references/recognition/COMPACT.md#thermal-receipts). [Format 6](../../references/recognition/COMPACT.md#fields-and-plates) adds graphics and single-row plates. Clean the build folder when switching formats.

## Model interface

The models are [flexible-shape ML Programs](https://apple.github.io/coremltools/docs-guides/source/flexible-inputs.html). Convolutions use FP16 computation with 8-bit compressed weights on eligible layers. Layout uses FP32. Inputs and outputs use Float32 except for the reader lengths.

The reader's batch normalization is folded into the exported convolutions. Padding to multiples of eight lets the detector combine matching feature maps directly. Each of the four overlapping bands has a separate Core ML instance, all loaded from the same package. The app joins the bands before finding connected lines and codes, processes independent crops and batches concurrently, and restores the original indices before predicting reading order.

| Package | Inputs | Outputs |
|---|---|---|
| detector | `images` [1,1,H,W], multiples of 8 through 1536, paper 0 and ink 1 | `regions` [1,3,H,W] for upright lines, `oriented` [1,4,H/2,W/2] for line centers, height and axis, and `codes` [1,2,H/8,W/8] for barcodes and QR codes |
| direction | `images` [B,1,16,96], B up to 128, normalized ink | `logits` [B,5] for four axis flips or non-text. With `rectify`, [B,11] adds endpoint, height and shear offsets |
| reader | `images` [B,1,32,W], B up to 16, W a multiple of 4 through 4104, paper +1 and ink −1. `lengths` [B] Int32 in frames. Format 5 adds `profile` [1], 0 for ordinary print or 1 for receipts | `logp` [W/4,B,173] with CTC blank at index 0 |
| layout | `lines` [N,10], 1–512 lines, normalized boxes and six text statistics | `roles` [N,5] and `scores` [N,N] |

Format 6 appends graphics and plates to `codes`. Its three `profile` flags select receipt, field or plate corrections. Zeros read ordinary print.

[Sign models](../../references/recognition/COMPACT.md#screens-and-signs) use `[0,4,0]` for street words. Detector input `skip` (Float32 [1]) omits upright `regions` at 1. Use 0 for all maps. Swift retries sparse pages with all maps unless several lines confirm a rotated layout.

The app decodes still images at up to 2,560 pixels on the long side. It returns plain text and does not reconstruct table cells or math markup. For pages with more than 1,500 initial detections, scan a smaller section.

Vision can correct page perspective. HolOCRon reads the text. Sampling and batch sizes differ between Swift and Python, so check dense pages and short labels on the target device.
