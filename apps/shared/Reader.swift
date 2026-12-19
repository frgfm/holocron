// SPDX-License-Identifier: Apache-2.0

import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import QuartzCore
import Vision

struct Barcode: Equatable {
    let type, value: String
    let path: CGPath

    // Some Vision revisions report a single scan line for a linear barcode.
    func contains(_ point: CGPoint, padding: CGFloat) -> Bool {
        if path.contains(point) { return true }
        guard padding > 0 else { return false }
        return path.copy(strokingWithWidth: 2 * padding, lineCap: .round, lineJoin: .round, miterLimit: 1).contains(point)
    }

    private static let types: [VNBarcodeSymbology: String] = [
        .qr: "QR code", .code128: "Code 128", .code39: "Code 39", .code93: "Code 93",
        .ean13: "EAN-13", .ean8: "EAN-8", .upce: "UPC-E", .itf14: "ITF-14",
    ]

    static func detect(_ image: CGImage) -> [Barcode] {
        let request = VNDetectBarcodesRequest()
        #if targetEnvironment(simulator)
            // Simulator has no working GPU context for this request on iOS 18.
            request.revision = VNDetectBarcodesRequestRevision2
            if let cpu = try? request.supportedComputeStageDevices[.main]?.first {
                request.setComputeDevice(cpu, for: .main)
            }
        #endif
        request.symbologies = Array(types.keys)
        // A failed code scan must not discard a valid transcript.
        try? VNImageRequestHandler(cgImage: image).perform([request])
        return (request.results ?? []).compactMap { code -> Barcode? in
            guard let type = types[code.symbology], let value = code.payloadStringValue, !value.isEmpty else { return nil }
            // Vision uses normalized coordinates measured from the lower left.
            let path = CGMutablePath()
            path.addLines(between: [code.topLeft, code.topRight, code.bottomRight, code.bottomLeft].map {
                CGPoint(x: $0.x * CGFloat(image.width), y: (1 - $0.y) * CGFloat(image.height))
            })
            path.closeSubpath()
            return Barcode(type: type, value: value, path: path)
        }.sorted {
            let a = $0.path.boundingBox, b = $1.path.boundingBox
            return (a.minY, a.minX) < (b.minY, b.minX)
        }
    }
}

struct ResultPage {
    let image: CGImage
    let lines: [OCR.Line]
    let codes: [Barcode]
    let ms: Int
}

actor Reader {
    // A rapid mode change can start another scan while the models are loading.
    private var loading: Task<OCR, Error>?
    private lazy var context = CIContext(options: [.cacheIntermediates: false])

    func run(_ data: Data?) async throws -> ResultPage {
        guard let data, let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true,
                  kCGImageSourceCreateThumbnailWithTransform: true,
                  kCGImageSourceThumbnailMaxPixelSize: 2560,
              ] as CFDictionary) else { throw OCR.Failure.image }
        return try await read(image)
    }

    func live(_ frame: CIImage) async throws -> ResultPage {
        let edge = max(frame.extent.width, frame.extent.height)
        let scale = min(1, 1920 / edge)
        let scaled = frame.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let image = context.createCGImage(scaled, from: scaled.extent, format: .RGBA8,
                                                colorSpace: CGColorSpaceCreateDeviceRGB(), deferred: false)
        else { throw OCR.Failure.image }
        // Keep the line coordinates in the same orientation as the preview.
        return try await read(image, straighten: false)
    }

    private func models() async throws -> OCR {
        if let loading { return try await loading.value }
        guard let directory = Bundle.main.resourceURL else { throw OCR.Failure.model }
        let task = Task { try await OCR(directory: directory) }
        loading = task
        do { return try await task.value }
        catch { loading = nil; throw error }
    }

    func read(_ image: CGImage, straighten: Bool = true) async throws -> ResultPage {
        try Task.checkCancellation()
        let engine = try await models()
        try Task.checkCancellation()
        let start = CACurrentMediaTime()
        let upright = straighten ? try await engine.straighten(image) : image
        async let symbols = Barcode.detect(upright)
        var lines: [OCR.Line]
        do {
            lines = try await engine.recognize(upright)
        } catch OCR.Failure.dense {
            guard !(await symbols).isEmpty else { throw OCR.Failure.dense }
            lines = []
        }
        let codes = await symbols
        try Task.checkCancellation()
        // Bars can look like punctuation. Keep the printed caption outside the code.
        if !codes.isEmpty {
            lines.removeAll { line in
                let center = CGPoint(x: line.box.midX, y: line.box.midY)
                // Guard bars can extend beyond the decoded rectangle.
                let marks = !line.text.contains { $0.isLetter || $0.isNumber }
                return codes.contains { code in
                    let box = code.path.boundingBox
                    return code.contains(center, padding: marks ? 0.06 * max(box.width, box.height) : 0)
                }
            }
        }
        return ResultPage(image: upright, lines: lines, codes: codes, ms: Int((CACurrentMediaTime() - start) * 1000))
    }
}
