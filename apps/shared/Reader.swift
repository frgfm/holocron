// SPDX-License-Identifier: Apache-2.0

import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import QuartzCore

struct ResultPage {
    let image: CGImage
    let lines: [OCR.Line]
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
        let lines = try await engine.recognize(upright)
        return ResultPage(image: upright, lines: lines, ms: Int((CACurrentMediaTime() - start) * 1000))
    }
}
