// SPDX-License-Identifier: Apache-2.0
// Offline template extraction. Emit rectangles only, never text or source paths.
import Foundation
import ImageIO
import Vision

struct Layout: Encodable {
    let width, height: Int
    let boxes: [[Int]]
}

let encoder = JSONEncoder()
encoder.outputFormatting = .sortedKeys
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
for path in CommandLine.arguments.dropFirst() {
    try autoreleasepool {
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true,
                  kCGImageSourceCreateThumbnailWithTransform: true,
                  kCGImageSourceThumbnailMaxPixelSize: 1750,
              ] as CFDictionary) else { throw CocoaError(.fileReadCorruptFile) }
        try VNImageRequestHandler(cgImage: image).perform([request])
        let w = image.width, h = image.height
        let boxes = (request.results ?? []).map { item in
            let p = VNImageRectForNormalizedRect(item.boundingBox, w, h)
            return [p.minX, CGFloat(h) - p.maxY, p.maxX, CGFloat(h) - p.minY].map { Int($0.rounded()) }
        }
        let data = try encoder.encode(Layout(width: w, height: h, boxes: boxes))
        FileHandle.standardOutput.write(data + Data([10]))
    }
}
