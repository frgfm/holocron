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
        return path.copy(strokingWithWidth: 2 * padding, lineCap: .round, lineJoin: .round, miterLimit: 1).contains(point)
    }

    func covers(_ line: OCR.Line) -> Bool {
        let p = CGPoint(x: line.box.midX, y: line.box.midY)
        if line.text.contains(where: { $0.isLetter || $0.isNumber }) { return path.contains(p) }
        // Check punctuation against a 25% larger outline for stray guard bars.
        let box = path.boundingBox
        return path.contains(CGPoint(x: 0.8 * p.x + 0.2 * box.midX, y: 0.8 * p.y + 0.2 * box.midY))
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
        var match: String?
        for code in request.results ?? [] {
            let center = CGPoint(x: area.minX + code.boundingBox.midX * area.width,
                                 y: area.maxY - code.boundingBox.midY * area.height)
            guard path.contains(center), let value = code.payloadStringValue, !value.isEmpty else { continue }
            // Vision can report the same value on several rows of one barcode.
            if let match, match != value { return nil }
            match = value
        }
        return match
    }
}

struct ResultPage {
    let image: CGImage
    let lines: [OCR.Line]
    let codes: [Barcode]
    let dense, isReceipt: Bool
    let ms: Int
}

actor Reader {
    // A rapid mode change can start another scan while the models are loading.
    private var loading: Task<OCR, Error>?
    private lazy var context = CIContext(options: [.cacheIntermediates: false])

    func run(_ data: Data?, receipt: Bool? = nil, field: Bool = false) async throws -> ResultPage {
        guard let data, let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true,
                  kCGImageSourceCreateThumbnailWithTransform: true,
                  kCGImageSourceThumbnailMaxPixelSize: 2560,
              ] as CFDictionary) else { throw OCR.Failure.image }
        return try await read(image, receipt: receipt, field: field)
    }

    func live(_ frame: CIImage, field: Bool = false) async throws -> ResultPage {
        let edge = max(frame.extent.width, frame.extent.height)
        let scale = min(1, 1920 / edge)
        let scaled = frame.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let image = context.createCGImage(scaled, from: scaled.extent, format: .RGBA8,
                                                colorSpace: CGColorSpaceCreateDeviceRGB(), deferred: false)
        else { throw OCR.Failure.image }
        // Keep the line coordinates in the same orientation as the preview.
        return try await read(image, straighten: false, field: field)
    }

    private func models() async throws -> OCR {
        if let loading { return try await loading.value }
        guard let directory = Bundle.main.resourceURL else { throw OCR.Failure.model }
        let task = Task { try await OCR(directory: directory) }
        loading = task
        do { return try await task.value }
        catch { loading = nil; throw error }
    }

    func warmUp() async { _ = try? await models() }

    func read(_ image: CGImage, straighten: Bool = true, receipt: Bool? = nil, field: Bool = false) async throws -> ResultPage {
        try Task.checkCancellation()
        var engine = try await models()
        engine.receipt = receipt == true
        engine.field = field
        engine.live = !straighten
        try Task.checkCancellation()
        let start = CACurrentMediaTime()
        var image = image
        if !field, receipt != false, let slip = try await engine.slip(&image, trim: straighten) {
            image = slip
            engine.receipt = true
            engine.uprightOnly = receipt == nil
        }
        if receipt != false, let lines = try await engine.panel(image) {
            return ResultPage(image: image, lines: lines, codes: [], dense: false, isReceipt: false,
                              ms: Int((CACurrentMediaTime() - start) * 1000))
        }
        let guide = engine.textured && !field ? image : try engine.enhance(image) ?? image
        let (upright, input) = straighten && (!engine.textured || field) ? try await engine.straighten(image, guide) : (image, guide)
        let (lines, codes) = try await engine.recognize(input)
        try Task.checkCancellation()
        return ResultPage(image: upright, lines: lines ?? [], codes: codes, dense: lines == nil, isReceipt: engine.receipt,
                          ms: Int((CACurrentMediaTime() - start) * 1000))
    }
}
