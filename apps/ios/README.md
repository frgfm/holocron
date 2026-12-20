# Holocron for iPhone

Scan printed English and French offline on iOS 17 or newer. Use the bundled model or
[train a reader for your own documents](../../references/recognition/COMPACT.md#train-an-invoice-reader-for-iphone)
and bundle it with the same SwiftUI app. The app has no server, API key, Python runtime or third-party Swift dependencies.

## Run the app

Keep `apps/ios` and [`apps/shared`](../shared/) together. XcodeGen includes the shared Swift reader and [Core ML models](../shared/Models/) in the app. The 337,519-parameter model learned from synthetic print and codes. The [metadata](../shared/Models/ocr.json) records its checkpoint hash and alphabet. No download or training is needed.

On a Mac with Xcode and XcodeGen, run these commands from the repository root.

```sh
cd apps/ios
xcodegen generate
open Holocron.xcodeproj
```

For a simulator, choose an iPhone destination and press **⌘R**. For a physical phone, choose your team in **Signing & Capabilities**. Change the bundle identifier if Xcode asks for a unique one. Select the paired iPhone and press **⌘R**. See [Apple’s device setup](https://developer.apple.com/documentation/xcode/running-your-app-on-simulated-or-physical-devices).

## Scan text

Tap **Holocron → Try mixed directions** to read the sample without taking a photo. It includes upright text, both vertical directions, upside-down print and a mirrored label. Tap any highlighted line to see the decoded text. **Text** keeps the line angles and makes mirrored words readable.

Allow camera access. In Photo or Live, tap the part of the page you want to focus on. A prune square marks the target. The camera also adjusts exposure there when supported. Switch modes above the shutter.

- **Photo** opens by default. Press the shutter to capture a still, correct small tilts and run OCR once. Use it for fine print.
- **Live** highlights recognized lines as you aim. The caption shows the line nearest the center. Tap **Pause** to review and copy the last analyzed frame. **Camera** resumes Live.

**Photos** reads an existing image. **Pages** opens the system document scanner for page correction and multipage capture. Use the arrows to read each page.

On **Page**, tap or drag over a line and use **Copy line**. Tap empty space to clear the selection. **Text** places the recognized words back on a clean page. Pinch or double-tap to zoom. **Copy text** copies the plain transcript in reading order. The menu can hide highlights, filter headers and footers, or run the still-image recognizer again. **Camera** discards the result. The app keeps scans in memory and copies text locally only on request.

### Barcodes and QR codes

Take a photo, choose an image from **Photos**, pause **Live**, or tap **Holocron → Try barcodes and QR**. The same Core ML detector finds text, linear barcodes and QR codes. The **Codes** tab lists each region with a thumbnail. Select one to see it on the page, or tap its outline directly.

Tap **Read code** to send just the selected crop to Apple Vision on device. The example contains a QR code with `LOT-FG8VCVG4X` and an EAN-13 barcode with `9359076466588`. You can copy a value as plain text. The app never opens URLs. If decoding fails, the region remains visible. **Text** includes printed captions and omits encoded values.

On a small image (up to 768 pixels on the long side), the app checks a thumbnail if it found no codes. This runs alongside text recognition and helps with blurred bars. Neighboring codes on patterned labels can still merge into one outline.

### Timing and layout

Word positions are estimates. The reader locates spaces as it decodes each line, refines the gaps against the image and maps them back to page coordinates. The Text tab uses an in-memory PDF with selectable system type. It keeps the space occupied by figures and images empty. Opening Text requires no additional OCR pass.

Live accepts at most five frames per second, skipping frames while the model is busy. It uses up to 1,920 pixels on the long side and skips tilt correction to keep highlights aligned with the preview. Hold the phone steady and level. The timer includes page correction, OCR and code localization. It excludes capture, image decoding, model loading, display and optional code reading. Check names, amounts, accents and punctuation against the original.

The app runs all four Core ML models on CPU. Before barcode support, 22 images scanned twice after warm-up on an iPhone 13 mini took a median of 116 ms on CPU. Allowing the Neural Engine for the detector took 113 ms and allowing the GPU took 139 ms. All three produced identical transcripts. These measurements use stored images and exclude camera capture.

On the original 12-image set, median CPU time rose from 104 ms to 147 ms. Character error fell from 5.26% to 4.33% on the 11 labeled images. The ten additional mixed-direction images took a median of 100 ms.

In the iOS simulator, **Photos** loads a picture into the viewfinder. **Photo** waits for the shutter. **Live** automatically reads the loaded frame once. **Clear** removes it. Continuous capture, focus, the flashlight and the document scanner require a physical device.

## Export another checkpoint

On Apple Silicon, start at the repository root with a [compact PyTorch checkpoint](../../references/recognition/COMPACT.md), stable Rust, uv and Python 3.11. The exporter needs a new output directory. It verifies the saved models with the local Core ML runtime. To try them in the app, replace the contents of `apps/shared/Models` with the exported files and rebuild.

```sh
uv sync --locked --group ocr --extra coreml --inexact
.venv/bin/python -m references.recognition.export_coreml \
  checkpoints/ocr/mixed/model/ocr.pth checkpoints/ocr/mixed/coreml
```

The [mixed training recipe](../../references/recognition/COMPACT.md#mixed-directions) produces format 4 with the code head. Format 3 reads mixed directions. Format 2 reads upright print. Regenerate the project after switching formats.

## Model interface

The models are [flexible-shape ML Programs](https://apple.github.io/coremltools/docs-guides/source/flexible-inputs.html). Convolutions use FP16 computation with 8-bit compressed weights on eligible layers. Layout uses FP32. Inputs and outputs use Float32 except for the reader lengths.

The reader's batch normalization is folded into the exported convolutions. Padding to multiples of eight lets the detector combine matching feature maps directly. Each of the four overlapping bands has a separate Core ML instance, all loaded from the same package. The app joins the bands before finding connected lines and codes, processes independent crops and batches concurrently, and restores the original indices before predicting reading order.

| Package | Inputs | Outputs |
|---|---|---|
| detector | `images` [1,1,H,W], multiples of 8 through 1536, paper 0 and ink 1 | `regions` [1,3,H,W] for upright lines, `oriented` [1,4,H/2,W/2] for line centers, height and axis, and `codes` [1,2,H/8,W/8] for barcodes and QR codes |
| direction | `images` [B,1,16,96], B up to 128, normalized ink | `logits` [B,5] for four axis flips or non-text |
| reader | `images` [B,1,32,W], B up to 16, W a multiple of 4 through 4104, paper +1 and ink −1. `lengths` [B] Int32 in frames | `logp` [W/4,B,173] with CTC blank at index 0 |
| layout | `lines` [N,10], 1–512 lines, normalized boxes and six text statistics | `roles` [N,5] and `scores` [N,N] |

The app decodes still images at up to 2,560 pixels on the long side. It returns plain text and does not reconstruct table cells or math markup. For pages with more than 1,500 initial detections, scan a smaller section.

On still images, Vision can locate the four edges of a tilted sheet for perspective correction. HolOCRon handles all text recognition. The Swift app and Python use different image processing and fragment joining. Swift compares up to 256 lines per layout pass, while Python compares up to 512. Check reading order on dense pages and verify short labels and plates.
