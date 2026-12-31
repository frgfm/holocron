# Holocron for iPhone

Scan printed English and French offline on iPhone. Use the bundled model or
[train a reader for your own documents](../../references/recognition/COMPACT.md#train-an-invoice-reader-for-iphone)
and bundle it with the same SwiftUI app. The app has no server, API key, Python runtime or third-party Swift dependencies.

## Run the app

The [build script](../shared/models.sh) verifies the pinned [Core ML archive](https://huggingface.co/frgfm/holocron-ocr/tree/main/mobile) with SHA-256. All checkouts share one file at `~/Library/Caches/holocron/ocr.zip`. Switching versions replaces it. Cached builds and scans work offline.

On a Mac with Xcode and XcodeGen, run these commands from the repository root.

```sh
cd apps/ios
xcodegen generate
open Holocron.xcodeproj
```

For a simulator, choose an iPhone destination and press **⌘R**. For a physical phone, choose your team in **Signing & Capabilities**. Change the bundle identifier if Xcode asks for a unique one. Select the paired iPhone and press **⌘R**. See [Apple’s device setup](https://developer.apple.com/documentation/xcode/running-your-app-on-simulated-or-physical-devices).

## Scan text

Tap **Photos** to read a library image immediately, even when Live is on. For the camera, tap to focus and choose when to read.

- **Capture** starts selected. Press the shutter for a still. As with Photos, the reader corrects small tilts and scans once.
- **Live** highlights lines as you aim. The caption follows the center of the frame. Tap **Pause** to review the last analyzed frame. **Camera** resumes Live.

On **Page**, tap a line to copy it. For a small label, tap **Select area** and drag around it. The reader adapts to the crop and lets you edit the result. **Whole image** restores the page. **Text** keeps the layout and line angles until you edit the text.

Try **Holocron → Try mixed directions** for mirrored and rotated print. On supported devices, **Holocron → Scan multiple pages** opens the system document camera.

Copy stays local. **Page options → Copy across devices** shares only text via Handoff for two minutes.

The reader checks for faint or reversed print. If grayscale loses contrast, it can use a single color channel. The app adjusts only the copy it reads.

For a tilted sheet, keep all four edges visible against a contrasting surface. On still photos, the reader checks the paper outline before choosing the text scale. It can reread uncertain lines at a different size. Live keeps the original framing.

### Check a receipt

Try **Holocron → Try a receipt**. The **Receipt** tab appears when the reader recognizes a slip or finds a date and a labeled amount. Tap a field to edit it or its image to see the source line. Confirm flagged digits and check the final total. **Copy expense** copies the merchant, date and total as a tab-separated row.

With an [automatic receipt model](../../references/recognition/COMPACT.md#automatic-receipts), the reader corrects thermal print and groups prices with items. Check any date or total that changed on a second reading. One uncertain digit can flag an amount for review. If the tab is missing, choose **Page options → Extract expense**. If the reader misses other text around a receipt or keypad, **Read full page** skips both shortcuts.

### Barcodes and QR codes

Tap **Holocron → Try barcodes and QR**, choose a photo or freeze a live frame. Select an outline or a thumbnail in **Codes**. **Text** keeps the printed captions.

**Read code** asks Apple Vision to decode that crop on device. The example contains `LOT-FG8VCVG4X` and `9359076466588`. The app lets you copy a value only when all readable matches agree. It never opens links. Unreadable codes stay outlined.

A miss on a full image up to 768 pixels triggers a 320-pixel retry. Nearby codes can share an outline.

### Timing and layout

Word positions are estimates. The reader locates spaces as it decodes each line, refines the gaps against the image and maps them back to page coordinates. The Text tab uses an in-memory PDF with selectable system type. It keeps the space occupied by figures and images empty. Opening Text requires no additional OCR pass.

Live accepts at most five frames per second, skipping frames while the model is busy. It uses up to 1,920 pixels on the long side and skips tilt correction to keep highlights aligned with the preview. Hold the phone steady and level. The timer includes page correction, OCR and code localization. It excludes capture, image decoding, model loading, display and optional code reading. Check names, amounts, accents and punctuation against the original.

The default iOS 18 build lets Core ML use the Neural Engine for camera and upright page detection. Initial setup can take several seconds. For iOS 17, set the deployment target to `17.0` in `project.yml` before generating the project. Xcode selects the CPU export of the same model.

In the simulator, a sample receipt stands in for the camera. Tap the viewfinder to change the simulated frame. Live reads that frame once. Photos works as on the phone. Continuous capture, focus, the flashlight and the document scanner require a physical device.

## Export another checkpoint

On Apple Silicon, start at the repository root with a [compact PyTorch checkpoint](../../references/recognition/COMPACT.md), stable Rust, uv and Python 3.11. The exporter needs a new output directory. It verifies the saved models with the local Core ML runtime. To use your own export, set the Xcode target’s user-defined build setting `HOLOCRON_MODELS` to the absolute path of the directory containing `ocr.json` and the model packages. Clear it to return to the published weights.

```sh
uv sync --locked --group ocr --extra coreml --inexact
.venv/bin/python -m references.recognition.export_coreml \
  checkpoints/ocr/mixed/model/ocr.pth checkpoints/ocr/mixed/coreml
```

Add `--ios18` for accelerated sign checkpoints. Clean the build folder when switching formats.

## Model interface

The scanner starts loading one checkpoint when it opens. Photos, Capture and Live share the same Core ML programs. A profile selects print corrections. Layout and the optional receipt router use FP32. Larger networks use FP16 with 8-bit weights on eligible layers. Inputs and outputs use Float32 except for reader lengths.

Export folds batch normalization into convolutions. Padding to multiples of eight aligns detector maps. The app joins overlapping bands before grouping lines and codes. It reads crops in parallel and restores their indices before predicting reading order.

Only checkpoints with separately calibrated direction scores (`scored`) filter sign crops by legibility. The reference training recipe leaves this filter off.

| Package | Inputs | Outputs |
|---|---|---|
| detector | `images` [1,1,H,W], multiples of 8 through 1536, paper 0 and ink 1 | `regions` [1,3,H,W] for upright lines, `oriented` [1,4,H/2,W/2] for line centers, height and axis, and `codes` [1,2,H/8,W/8] for barcodes and QR codes |
| direction | `images` [B,1,16,96], B up to 128, normalized ink | `logits` [B,5] for four axis flips or non-text. With `rectify`, [B,11] adds endpoint, height and shear offsets |
| reader | `images` [B,1,32,W], B up to 16, W a multiple of 4 through 4104, paper +1 and ink −1. `lengths` [B] Int32 in frames. Format 5 adds `profile` [1], 0 for ordinary print or 1 for receipts | `logp` [W/4,B,173] with CTC blank at index 0 |
| layout | `lines` [N,10], 1–512 lines, normalized boxes and six text statistics | `roles` [N,5] and `scores` [N,N] |
| router (optional) | `images` [1,1,128,128] grayscale from 0 to 1, `aspect` [1] natural log of height over width | Positive `score` [1] selects the receipt reader |

Format 6 appends graphics and plates to `codes`. The three `profile` values set the strengths of print, field and plate corrections. Zeros read ordinary print.

[Sign models](../../references/recognition/COMPACT.md#screens-and-signs) use `[0,3.55,0]` for multiscale photos and `[0,4,0]` for other sign crops. With `keys` enabled, a negative third value selects isolated characters. Detector input `skip` (Float32 [1]) selects all maps at 0, rotated text and codes at 1, upright text and codes at −1, and codes alone at 2.

The app decodes still images at up to 2,560 pixels on the long side. It returns plain text and does not reconstruct table cells or math markup. For pages with more than 1,500 initial detections, scan a smaller section.

Vision can correct page perspective. HolOCRon reads the text. Sampling and batch sizes differ between Swift and Python, so check dense pages and short labels on the target device.
