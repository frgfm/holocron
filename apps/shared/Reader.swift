// SPDX-License-Identifier: Apache-2.0

import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import QuartzCore
import Vision

struct Barcode: Equatable {
    let isQR: Bool
    let path: CGPath
    var type: String { isQR ? "QR code" : "Barcode" }

    func contains(_ point: CGPoint, padding: CGFloat) -> Bool {
        if path.contains(point) { return true }
        guard padding > 0 else { return false }
        return path.copy(strokingWithWidth: 2 * padding, lineCap: .round, lineJoin: .round, miterLimit: 1).contains(point)
    }

    func cropRect(in image: CGImage) -> CGRect {
        let box = path.boundingBox
        let pad = 0.08 * max(box.width, box.height)
        return box.insetBy(dx: -pad, dy: -pad).integral
            .intersection(CGRect(x: 0, y: 0, width: image.width, height: image.height))
    }

    // Called only for a user-selected region. Keep adjacent symbols out of the result.
    func decode(in image: CGImage) async -> String? {
        let area = cropRect(in: image)
        guard let crop = image.cropping(to: area) else { return nil }
        let request = VNDetectBarcodesRequest()
        #if targetEnvironment(simulator)
            // Simulator has no working GPU context for this request on iOS 18.
            request.revision = VNDetectBarcodesRequestRevision2
            if let cpu = try? request.supportedComputeStageDevices[.main]?.first {
                request.setComputeDevice(cpu, for: .main)
            }
        #endif
        request.symbologies = isQR ? [.qr] : [.code128, .code39, .code93, .ean13, .ean8, .upce, .itf14]
        try? VNImageRequestHandler(cgImage: crop).perform([request])
        for code in request.results ?? [] {
            let center = CGPoint(x: area.minX + code.boundingBox.midX * area.width,
                                 y: area.maxY - code.boundingBox.midY * area.height)
            guard path.contains(center), let value = code.payloadStringValue, !value.isEmpty else { continue }
            return value
        }
        return nil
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
        let (detected, codes) = try await engine.recognize(upright)
        var lines = detected
        try Task.checkCancellation()
        // Bars can look like punctuation. Keep the printed caption outside the code.
        if !codes.isEmpty {
            lines.removeAll { line in
                let center = CGPoint(x: line.box.midX, y: line.box.midY)
                // Guard bars can extend beyond the main symbol.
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
