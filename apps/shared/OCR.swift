// SPDX-License-Identifier: Apache-2.0
import Accelerate
import CoreGraphics
import CoreImage
import CoreML
import Foundation
import simd
import Vision

struct OCR {
    struct Line {
        let local: CGRect
        let transform: CGAffineTransform
        let confidence: Float
        var box: CGRect { local.applying(transform) }
        var mirrored: Bool { transform.a * transform.d < transform.b * transform.c }
        let text: String
        let words: [(text: String, box: CGRect)]
        var role = ""
        var proposal = 0
        var letters = [Float]()
        var uncertainty: Float = 0, clarity: Float = 0
        var revised = false, weakDigit = false
    }

    private struct Metadata: Decodable {
        let format: Int?
        let register: Bool?
        let signs, rectify, router, keys, accelerated, scored: Bool?
        let alphabet: String
        let roles: [String]
        let scene_order: [Double]?
        let sign_votes: [Float]?
        let glyph_scores, fine_print, paper: Bool?
    }

    enum Failure: LocalizedError {
        case model, image, dense
        var errorDescription: String? {
            switch self {
            case .model: "Check that the Core ML models match ocr.json in the app."
            case .image: "Couldn’t open this page. Try another image."
            case .dense: "This page is too dense. Try a smaller section."
            }
        }
    }

    private static let edge = 1536
    private static let bandHeight = 384
    var receipt = false, live = false
    private var thermal = true
    private var checkedPaper = false, corrected = false
    var uprightOnly = false // Skip angled detection on automatic receipts and aligned pages.
    private var grayPage: (CGImage, [UInt8])?
    var field = false
    var textured = false
    var sparse = false
    private var streetPhoto: Bool { textured && !field }
    var wideScene: Bool { streetPhoto && grayPage != nil }
    private let detectors, camera: [MLModel]
    private let cameraSizes: Set<SIMD2<Int>>
    private let detectorOutputs: [String]
    private let hasProfile, hasRegister, scenes, street, hasKeys: Bool
    let finePrint: Bool
    private var narrowFields: Bool { receipt && hasRegister }
    private let reader, layout: MLModel
    private let router, shortReader, paper: MLModel?
    let direction: MLModel?
    let rectify, scored: Bool
    var signVotes: [Float]?
    let glyphScores: Bool
    private var splitSigns: Bool { signVotes?.count == 84 }
    private var visualSigns: Bool { (signVotes?.count ?? 0) >= 3 }
    let sceneOrder: [Double]
    private let alphabet: [Character]
    private let roles: [String]

    init(directory: URL) async throws {
        @Sendable func load(_ name: String, _ function: String? = nil) async throws -> MLModel {
            let config = MLModelConfiguration()
            config.computeUnits = name == "camera" || name == "paper" ? .cpuAndNeuralEngine : .cpuOnly
            if #available(iOS 18, macOS 15, *) {
                config.functionName = function
                config.optimizationHints.reshapeFrequency = .infrequent
            }
            return try await MLModel.load(contentsOf: directory.appendingPathComponent(name + ".mlmodelc"),
                                          configuration: config)
        }
        let info = try JSONDecoder().decode(
            Metadata.self,
            from: Data(contentsOf: directory.appendingPathComponent("ocr.json"))
        )
        let format = info.format ?? 2
        guard (2 ... 6).contains(format), !info.alphabet.isEmpty, !info.roles.isEmpty else { throw Failure.model }
        scenes = format == 6
        street = info.signs == true && scenes
        hasKeys = scenes && info.keys == true
        rectify = street && info.rectify == true
        scored = rectify && info.scored == true
        signVotes = street ? info.sign_votes : nil
        if let signVotes, ![2, 3, 84].contains(signVotes.count) { throw Failure.model }
        glyphScores = info.glyph_scores == true && (signVotes?.count ?? 0) >= 3
        if signVotes?.count == 84, !scored || !glyphScores { signVotes?.removeLast(81) }
        alphabet = Array(info.alphabet)
        roles = info.roles
        hasRegister = info.register == true
        finePrint = scenes && info.fine_print == true
        sceneOrder = info.scene_order ?? []
        guard sceneOrder.isEmpty || (16 ... 17).contains(sceneOrder.count) else { throw Failure.model }
        detectorOutputs = Array(["regions", "oriented", "codes"].prefix(format - 1))
        direction = format >= 3 ? try await load("direction") : nil
        router = info.router == true ? try await load("router") : nil
        // Each instance reuses its band's shape across frames. All share the
        // same compiled weights on disk.
        async let lines = load("reader")
        async let order = load("layout")
        let slots = Array(0 ..< (street ? 5 : 4))
        detectors = try await Self.concurrent(slots) { _ in try await load("detector") }
        let fast = info.accelerated == true
        paper = info.paper == true ? try await load("paper") : nil
        shortReader = fast ? try await load("reader", "short") : nil
        camera = fast ? try await Self.concurrent(slots) { _ in try await load("camera") } : []
        let shapes = camera.first?.modelDescription.inputDescriptionsByName["images"]?.multiArrayConstraint?.shapeConstraint
        cameraSizes = Set((shapes?.enumeratedShapes ?? []).map { SIMD2($0[3].intValue, $0[2].intValue) })
        (reader, layout) = try await (lines, order)
        hasProfile = reader.modelDescription.inputDescriptionsByName["profile"] != nil
        guard hasProfile == (format >= 5) else { throw Failure.model }
    }

    func tensor<T: MLShapedArrayScalar>(_ data: [T], _ shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map(NSNumber.init(value:)), dataType: T.multiArrayDataType)
        data.withUnsafeBytes { source in
            array.withUnsafeMutableBytes { destination, _ in destination.copyMemory(from: source) }
        }
        return array
    }

    func predict(_ model: MLModel, _ inputs: [String: MLMultiArray],
                 _ names: [String]) async throws -> [[Float]]
    {
        try await outputs(model, inputs, names).map { values($0) { Array($0) } }
    }

    private func outputs(_ model: MLModel, _ inputs: [String: MLMultiArray], _ names: [String]) async throws -> [MLMultiArray]
    {
        try Task.checkCancellation()
        let result = try await model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
        try Task.checkCancellation()
        return try names.map { name in
            guard let array = result.featureValue(for: name)?.multiArrayValue, array.dataType == .float32 else { throw Failure.model }
            return array
        }
    }

    // Read each band directly into the page. Only aligned rows with padding need a temporary copy.
    private func values<T>(_ array: MLMultiArray, _ read: (UnsafeBufferPointer<Float>) -> T) -> T {
        var count = 1
        for (extent, stride) in zip(array.shape, array.strides).reversed() {
            if extent.intValue > 1, stride.intValue != count {
                return MLShapedArray<Float>(converting: array).scalars.withUnsafeBufferPointer(read)
            }
            count *= extent.intValue
        }
        return array.withUnsafeBytes {
            read(UnsafeBufferPointer(rebasing: $0.bindMemory(to: Float.self).prefix(count)))
        }
    }

    private func pixels(_ image: CGImage, width: Int, height: Int, rgb: Bool = false, sample: Bool = false) throws -> [UInt8] {
        if !rgb, let (source, gray) = grayPage, source === image {
            let w = image.width, h = image.height
            if w == width, h == height { return gray }
            if sample {
                return (0 ..< width * height).map { i in
                    let row = (2 * (i / width) + 1) * h / (2 * height)
                    return gray[row * w + (2 * (i % width) + 1) * w / (2 * width)]
                }
            }
            if !receipt || finePrint, let scaled = process(gray, w, width, height, { vImageScale_Planar8(&$0, &$1, nil, 0) }) { return scaled }
        }
        // Leave other channel orders, profiles and cropped images to Core Graphics.
        if !rgb, !receipt || finePrint, uprightOnly || (streetPhoto && max(width, height) > 1024),
           width == image.width, height == image.height,
           image.bitmapInfo.rawValue == CGImageAlphaInfo.noneSkipFirst.rawValue,
           image.bitsPerPixel == 32, image.colorSpace?.name == CGColorSpace.sRGB,
           let data = image.dataProvider?.data, CFDataGetLength(data) == image.bytesPerRow * height,
           let gray = process(data as Data, width, width, height, pitch: image.bytesPerRow, {
               vImageMatrixMultiply_ARGB8888ToPlanar8(&$0, &$1, [0, 77, 150, 29], 256, nil, 128, 0)
           }) { return gray }
        let pitch = width * (rgb ? 4 : 1)
        var plane = [UInt8](repeating: 255, count: pitch * height)
        try plane.withUnsafeMutableBytes { bytes in
            guard let context = CGContext(data: bytes.baseAddress, width: width, height: height,
                                          bitsPerComponent: 8, bytesPerRow: pitch,
                                          space: rgb ? CGColorSpaceCreateDeviceRGB() : CGColorSpaceCreateDeviceGray(),
                                          bitmapInfo: (rgb ? CGImageAlphaInfo.noneSkipLast : .none).rawValue)
            else { throw Failure.image }
            let thumbnail = finePrint && width == 128 && height == 128 && image.height >= 1152
            context.interpolationQuality = sample ? .none : thumbnail ? .medium : .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        return plane
    }

    private func process(_ pixels: some ContiguousBytes, _ w: Int, _ width: Int, _ height: Int, pitch: Int? = nil,
                         _ transform: (inout vImage_Buffer, inout vImage_Buffer) -> vImage_Error) -> [UInt8]? {
        var result = [UInt8](repeating: 0, count: width * height)
        let stride = pitch ?? w
        let err = pixels.withUnsafeBytes { src in
            result.withUnsafeMutableBytes { dst in
                var a = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: src.baseAddress!), height: UInt(src.count / stride), width: UInt(w), rowBytes: stride)
                var b = vImage_Buffer(data: dst.baseAddress!, height: UInt(height), width: UInt(width), rowBytes: width)
                return transform(&a, &b)
            }
        }
        return err == kvImageNoError ? result : nil
    }

    // Give page correction and line detection the same ink. Keep the original for review.
    func enhance(_ image: CGImage) throws -> CGImage? {
        let w = image.width, h = image.height
        var sample = try pixels(image, width: 96, height: 96, sample: true)
        var channel: Int?
        var (lo, paper, hi) = Ink.levels(sample, 1)
        if hi - lo < 64, image.colorSpace?.model == .rgb {
            // Different colors can have the same luminance.
            let rgb = try pixels(image, width: 96, height: 96, rgb: true, sample: true)
            for k in 0 ..< 3 {
                let plane = stride(from: k, to: rgb.count, by: 4).map { rgb[$0] }
                let (a, mid, b) = Ink.levels(plane, 1)
                if b - a > hi - lo + (channel == nil ? 10 : 0) {
                    (lo, paper, hi) = (a, mid, b)
                    channel = k
                    sample = plane
                }
            }
        }
        let low = Int(sample.min()!), high = Int(sample.max()!), span = high - low
        func solid(_ plane: [UInt8], _ level: Int) -> Bool {
            plane.filter { abs(Int($0) - level) < 6 }.count * 5 > plane.count * 4
        }
        let flat = solid(sample, paper)
        // Even a faint stroke can span a wide range on shaded paper.
        let shaded = paper >= 180 && hi - paper > 20
        var limit = flat && paper < 250 ? 224 : shaded ? 176 : 120
        let faint = span < limit
        var light = 0, dark = 0
        if paper < 130 || faint {
            // Thin strokes have two edges of opposite sign. A dark table around
            // white paper or a barcode should not invert the whole image.
            let threshold = max(5, span / 6)
            for y in 18 ..< 78 {
                for i in (y * 96 + 18) ..< (y * 96 + 78) {
                    let v = Int(sample[i])
                    for j in [1, 96] {
                        let a = Int(sample[i - j]), b = Int(sample[i + j])
                        if v > max(a, b) + threshold { light += 1 }
                        if v < min(a, b) - threshold { dark += 1 }
                    }
                }
            }
        }
        let edge = Int(sample[0])
        let uniform = span >= 120 && [48, 48 * 96, 49 * 96 - 1, 95 * 96 + 48].allSatisfy {
            abs(Int(sample[$0]) - edge) < 12
        }
        let inverse = light > 2 * dark + 5 || (((flat && light >= dark) || (field && uniform)) && high - paper > 2 * (paper - low))
        var bytes = [UInt8]()
        func stretch(_ rows: Range<Int>, _ columns: Range<Int>, _ low: Int, _ high: Int) {
            let span = high - low
            let lut = (0 ... 255).map { UInt8(clamping: (($0 - low) * 255 + span / 2) / span) }
            for y in rows {
                for i in y * w + columns.lowerBound ..< y * w + columns.upperBound { bytes[i] = lut[Int(bytes[i])] }
            }
        }
        // A contrasting border can dominate the histogram on a narrow slip.
        let center = uniform ? Self.center(sample, inset: 32) : []
        if solid(center, edge < 128 ? 255 : 0) {
            let (ink, bg, _) = Ink.levels(center, 1)
            if bg > edge && (ink < 136 || bg - ink < 10) { return nil }
            bytes = try pixels(image, width: w, height: h)
            if bg < edge { for i in bytes.indices { bytes[i] = 255 - bytes[i] } }
            else { stretch(0 ..< h, 0 ..< w, ink, bg) }
        } else if inverse || faint || channel != nil {
            guard inverse || channel != nil || dark > 2 * light + 5 || paper > 155 else { return nil }
            bytes = try pixels(image, width: w, height: h, rgb: channel != nil)
            if let channel { bytes = stride(from: channel, to: bytes.count, by: 4).map { bytes[$0] } }
            if inverse {
                if !flat && paper <= 75 && paper - lo > 20 { limit = 176 }
                for i in bytes.indices { bytes[i] = 255 - bytes[i] }
            }
            // Avoid sampling the same columns on every row.
            var step = max(1, bytes.count / 16384)
            while step > 1 && w.isMultiple(of: step) { step += 1 }
            let probe = stride(from: 0, to: bytes.count, by: step).map { bytes[$0] }
            let a = Int(probe.min()!), b = Int(probe.max()!)
            if (10 ..< limit).contains(b - a) {
                // A shadow can cover more of the range than the text.
                if !flat && b - a > 86 && (inverse ? 255 - paper : paper) > 155 {
                    for y in stride(from: 0, to: h, by: 64) {
                        let bottom = min(h, y + 64)
                        for x in stride(from: 0, to: w, by: 144) {
                            let end = min(x + 144, w)
                            let tile = stride(from: y, to: bottom, by: 4).flatMap { row in
                                stride(from: x, to: end, by: 4).map { bytes[row * w + $0] }
                            }
                            let (low, bg, _) = Ink.levels(tile, 1)
                            if bg - low >= 12 { stretch(y ..< bottom, x ..< end, low, bg - 2) }
                        }
                    }
                } else { stretch(0 ..< h, 0 ..< w, a, b) }
            } else if !inverse && channel == nil { return nil }
        } else {
            // On flat artwork, treat reversed headings and faint lines separately.
            guard sample.filter({ $0 <= 4 || $0 >= 251 }).count * 5 > sample.count * 4 else { return nil }
            for y in stride(from: 0, to: 96, by: 6) {
                let patch = sample[y * 96 ..< (y + 6) * 96]
                let (a, bg, _) = Ink.levels(Array(patch), 1)
                let pale = bg >= 250 && a > 136 && bg - a >= 12 && a - Int(patch.min()!) < 12
                guard pale || (bg < 6 && dark <= 2 * light + 5) else { continue }
                if bytes.isEmpty { bytes = try pixels(image, width: w, height: h) }
                let rows = y * h / 96 ..< (y + 6) * h / 96
                let area = rows.lowerBound * w ..< rows.upperBound * w
                if pale {
                    if let m = bytes[area].min(), Int(m) >= a - 14 { stretch(rows, 0 ..< w, a, bg) }
                } else { for i in area { bytes[i] = 255 - bytes[i] } }
            }
        }
        return bytes.isEmpty ? nil : try? grayImage(bytes, w)
    }

    private static func center(_ sample: [UInt8], inset: Int) -> [UInt8] {
        let span = inset ..< 96 - inset
        return span.flatMap { y in sample[(y * 96 + inset) ..< ((y + 1) * 96 - inset)] }
    }

    private func grayImage(_ bytes: [UInt8], _ w: Int) throws -> CGImage? {
        guard let provider = CGDataProvider(data: Data(bytes) as CFData) else { throw Failure.image }
        return CGImage(width: w, height: bytes.count / w, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w,
                       space: CGColorSpaceCreateDeviceGray(), bitmapInfo: [], provider: provider,
                       decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }

    // Estimate a sheet boundary before choosing the print scale. A bright interior
    // stroke is a poor edge unless the same step continues across most of a side.
    private mutating func paperView(_ page: CGImage, _ gray: [UInt8]) -> CGImage? {
        let w = page.width, h = page.height, n = 128
        guard h * 4 >= w * 5, w >= 220, h >= 600, h <= 6 * w else { return nil }
        checkedPaper = true
        let corner = Int(min(gray[0], gray[n - 1], gray[gray.count - n], gray[gray.count - 1]))
        guard corner < 232 else { return nil }
        let center = Int(gray[(n * n + n) / 2])
        let a = center < 147 && corner > center + 22 ? gray.map { 255 - $0 } : gray
        // Search inward from each edge. Fit a line through the strongest
        // transitions, then refine it with just the points that agree.
        func edge(_ start: Int, _ step: Int, _ row: Int) -> Vec? {
            var points = [Vec]()
            for i in stride(from: 7, to: n - 7, by: 2) {
                let base = start + i * row
                func level(_ x: Int) -> Int {
                    let k = base + step * x
                    return Int(a[k]) + Int(a[k - row]) + Int(a[k + row])
                }
                var best = 0, pos = 0
                for j in 2 ..< 54 {
                    let inside = level(j) + level(j + 1)
                    if inside < 610 { continue }
                    let delta = inside - level(j - 1) - level(j - 2)
                    let v = min(delta, 444) * (103 - j)
                    if v > best { pos = j; best = v }
                }
                if best > 8300 { points.append(Vec(Double(i) + 0.5, Double(pos))) }
            }
            guard points.count >= 15 else { return nil }
            var matches = 0, m = 0.0, c = 0.0
            let count = points.count
            for i in stride(from: 0, to: count / 2, by: 2) {
                let d = points[i + count / 2] - points[i]
                let slope = d.y / d.x, intercept = points[i].y - slope * points[i].x
                let votes = points.count { abs($0.y - $0.x * slope - intercept) < 1.85 }
                if votes > matches { matches = votes; m = slope; c = intercept }
            }
            guard matches >= 14 else { return nil }
            var x = 0.0, y = 0.0, xx = 0.0, xy = 0.0
            for p in points where abs(p.y - p.x * m - c) < 1.85 {
                x += p.x; y += p.y; xx += p.x * p.x; xy += p.x * p.y
            }
            let k = Double(matches)
            m = (xy * k - x * y) / (xx * k - x * x)
            c = (y - m * x) / (k * Double(n))
            return abs(m) < 0.58 ? Vec(m, c) : nil
        }
        guard let l = edge(0, 1, n), let r = edge(n - 1, -1, n),
              let t = edge(0, n, 1), let b = edge(n * (n - 1), -n, 1) else { return nil }
        guard max(abs(t.x), abs(b.x), abs(l.x), abs(r.x)) > 0.043 else { return nil }
        func cross(_ side: Vec, _ line: Vec) -> Vec {
            let x = (side.y + side.x * line.y) / (1 - side.x * line.x)
            return Vec(x, line.y + line.x * x)
        }
        let right = Vec(0, 1) - r, bottom = Vec(0, 1) - b
        let quad = [cross(l, t), cross(right, t), cross(right, bottom), cross(l, bottom)]
        guard quad.allSatisfy({ max(abs($0.x - 0.5), abs($0.y - 0.5)) <= 0.51 }) else { return nil }
        let q = quad.map { $0 * Vec(Double(w), Double(h)) }
        let sides = (0 ..< 4).map { length(q[$0] - q[($0 + 1) % 4]) }
        guard min(sides[0], sides[2]) > 0.30 * Double(w), min(sides[1], sides[3]) > 0.45 * Double(h) else { return nil }
        // Reject lines printed inside the sheet. All four edges must separate
        // a light page from darker surroundings over most of their length.
        func level(_ p: Vec) -> Int {
            Int(a[min(n - 1, max(0, Int(p.y))) * n + min(n - 1, max(0, Int(p.x)))])
        }
        for i in quad.indices {
            let from = quad[i] * Double(n), d = quad[(i + 1) % 4] * Double(n) - from
            let normal = normalize(Vec(-d.y, d.x))
            var support = 0
            for j in 2 ... 22 {
                let p = from + d * (Double(j) / 24)
                let inside = level(p + normal * 2) + level(p + normal * 4)
                let near = level(p - normal * 2) + level(p - normal * 4)
                let far = level(p - normal * 7) + level(p - normal * 10)
                if inside > max(208, near + 48, far + 32) { support += 1 }
            }
            if support < 13 { return nil }
        }
        // Preserve the proportions of a narrow roll. The warp uses a bottom-left origin.
        let ratio = sqrt(sides[0] * sides[2] / (sides[1] * sides[3]))
        let height = min(1664, h, Int((Double(w) / ratio).rounded()))
        let width = min(w, Int((Double(height) * ratio).rounded()))
        guard height * 5 >= width * 6 else { return nil }
        var src = q.map { (Float($0.x), Float(h) - Float($0.y)) }
        // Near a photo boundary there is little background to separate a rule from the end of the roll.
        let pad = Float(height) / 32
        let head = Float(height) - (min(quad[0].y, quad[1].y) < 0.05 ? pad : 0)
        let foot = max(quad[2].y, quad[3].y) > 0.95 ? pad : 0
        var dst: [(Float, Float)] = [(0, head), (Float(width), head), (Float(width), foot), (0, foot)]
        var matrix = vImage_PerpsectiveTransform()
        guard vImageGetPerspectiveWarp(&src, &dst, &matrix, 0) == 0 else { return nil }
        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        func surface(_ cols: Int, _ rows: Int) -> CGContext? {
            CGContext(data: nil, width: cols, height: rows, bitsPerComponent: 8, bytesPerRow: 4 * cols,
                      space: space, bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue)
        }
        guard let input = surface(w, h), let output = surface(width, height),
              let data = input.data, let pixels = output.data else { return nil }
        input.draw(page, in: CGRect(x: 0, y: 0, width: w, height: h))
        var source = vImage_Buffer(data: data, height: UInt(h), width: UInt(w), rowBytes: input.bytesPerRow)
        var target = vImage_Buffer(data: pixels, height: UInt(height), width: UInt(width), rowBytes: output.bytesPerRow)
        let status = withExtendedLifetime((input, output)) {
            var white = [UInt8](repeating: 255, count: 4)
            return vImagePerspectiveWarp_ARGB8888(&source, &target, nil, &matrix, Int32(kvImageInterpolationLinear),
                                                   &white, vImage_Flags(kvImageBackgroundColorFill))
        }
        return status == kvImageNoError ? output.makeImage() : nil
    }

    // Vision supplies the four paper edges only. All text is read by HolOCRon.
    private static let ci = CIContext(options: [.cacheIntermediates: false])
    private func perspective(_ image: CGImage) -> ((CGImage) -> CGImage?)? {
        let w = CGFloat(image.width), h = CGFloat(image.height)
        let request = VNDetectRectanglesRequest()
        request.minimumConfidence = 0.5
        request.minimumAspectRatio = 0.35
        request.maximumObservations = 1
        request.minimumSize = 0.68
        request.quadratureTolerance = 15
        try? VNImageRequestHandler(cgImage: image).perform([request])
        guard let r = request.results?.first else { return nil }
        guard r.boundingBox.width * r.boundingBox.height >= 0.64 else { return nil }
        let corners = [r.topLeft, r.topRight, r.bottomRight, r.bottomLeft]
        for (pt, target) in zip(
            corners,
            [CGPoint(x: 0, y: 1), CGPoint(x: 1, y: 1), CGPoint(x: 1, y: 0), CGPoint(x: 0, y: 0)]
        ) {
            if max(abs(pt.x - target.x), abs(pt.y - target.y)) > 0.20 { return nil }
        }
        let dx = r.topLeft.x + r.bottomRight.x - r.topRight.x - r.bottomLeft.x
        let dy = r.topLeft.y + r.bottomRight.y - r.topRight.y - r.bottomLeft.y
        guard max(abs(dx), abs(dy)) > 0.012 else { return nil }
        func vector(_ p: CGPoint) -> CIVector { CIVector(x: p.x * w, y: p.y * h) }
        return { image in
            let rectified = CIImage(cgImage: image).applyingFilter("CIPerspectiveCorrection", parameters: [
                "inputTopLeft": vector(r.topLeft), "inputTopRight": vector(r.topRight),
                "inputBottomLeft": vector(r.bottomLeft), "inputBottomRight": vector(r.bottomRight),
            ])
            let extent = rectified.extent
            guard extent.width > 0, extent.height > 0, extent.width.isFinite, extent.height.isFinite else { return nil }
            let output = rectified.transformed(by: CGAffineTransform(
                scaleX: 0.96 * w / extent.width,
                y: 0.96 * h / extent.height
            ))
            .transformed(by: CGAffineTransform(translationX: 0.02 * w, y: 0.02 * h))
            .composited(over: CIImage(color: .white))
            return Self.ci.createCGImage(
                output,
                from: CGRect(x: 0, y: 0, width: w, height: h),
                format: .RGBA8,
                colorSpace: CGColorSpaceCreateDeviceRGB(),
                deferred: false
            )
        }
    }

    // Choose the receipt detector scale, row order and thermal reader together.
    mutating func slip(_ page: inout CGImage, trim: Bool) async throws -> CGImage? {
        guard let router, page.height >= page.width else { return nil }
        var gray = try pixels(page, width: 128, height: 128)
        if trim && finePrint && !receipt, let sheet = paperView(page, gray) {
            corrected = true
            page = sheet
            uprightOnly = true
            grayPage = (sheet, try pixels(sheet, width: sheet.width, height: sheet.height))
            gray = try pixels(sheet, width: 128, height: 128)
        }
        var image = page
        // A scanner can put a small slip on a much larger white sheet.
        var l = 128, t = 128, r = 0, b = 0
        for i in gray.indices where trim && gray[i] < 238 {
            l = min(l, i % 128); r = max(r, i % 128)
            t = min(t, i / 128); b = max(b, i / 128)
        }
        if (20 ... 88).contains(r - l), (20 ... 108).contains(b - t) {
            let frame = CGRect(x: l - 3, y: t - 3, width: r - l + 7, height: b - t + 7)
                .applying(CGAffineTransform(scaleX: Double(page.width) / 128, y: Double(page.height) / 128))
            if let crop = page.cropping(to: frame.integral), crop.height >= crop.width {
                image = crop
                gray = try pixels(image, width: 128, height: 128)
            }
        }
        let paper = Ink.levels(gray, 1).1
        // Bright scans benefit from stronger ink and gap correction. Retain the
        // original transitions on naturally shaded paper.
        thermal = paper >= 240 || image.height >= 2 * image.width
        if receipt { return image }
        let aspect = log(Float(image.height) / Float(image.width))
        func confidence(_ pixels: [UInt8], _ ratio: Float) async throws -> Float {
            let inputs = try ["images": tensor(pixels.map { Float($0) / 255 }, [1, 1, 128, 128]), "aspect": tensor([ratio], [1])]
            guard let s = try await predict(router, inputs, ["score"]).first?.first else { throw Failure.model }
            return s
        }
        let score = try await confidence(gray, aspect)
        // A narrow slip can have very few rows. Keep dense statements on the page path.
        if score > 0 || (aspect > 0.48 && score > -3) { return image }
        let ink = gray.count(where: { Int($0) < paper - 10 })
        if aspect > 0.25, score > -1, paper < 235, 5 * ink < 2 * gray.count { return image }
        // Look for faint horizontal print on shaded paper, clear of the table edges.
        if splitSigns, !corrected, aspect > 0.25, score > -2.5, (128 ..< 220).contains(paper) {
            var faint = 0, rows = 0, light = 0, dark = 0
            for y in 16 ..< 112 {
                var across = 0, down = 0
                for i in (y * 128 + 32) ..< (y * 128 + 96) {
                    let p = Int(gray[i])
                    if p <= 64 { dark += 1 }
                    if p >= 224 { light += 1 }
                    across += abs(p - Int(gray[i + 1]))
                    down += abs(p - Int(gray[i + 128]))
                }
                if (128 ..< 320).contains(down) { faint += 1 }
                if down > across + 48 { rows += 1 }
            }
            if 50 * max(light, dark) < 96 * 64, faint >= 16, rows >= 40 { return image }
        }
        guard page.height >= 960, image === page else { return nil }
        // A dark table around a small ticket can dominate the thumbnail.
        if splitSigns && !corrected && paper < 138 {
            let paperRows = stride(from: 16, to: 112, by: 4).count { y in
                let i = y * 128
                return Int(gray[i + 64]) > Int(max(gray[i + 4], gray[i + 123])) + 40
            }
            if paperRows >= 16 {
                let w = image.width, h = image.height
                if let center = image.cropping(to: CGRect(x: w / 4, y: h / 8, width: w / 2, height: 3 * h / 4)),
                   try await confidence(pixels(center, width: 128, height: 128), aspect + log(1.5)) > 0 { return image }
                // A possible sheet has no reliable street context. Keep the original three votes.
                signVotes?.removeLast(81)
            }
        }
        // Fine print that fills the page needs the full detector resolution.
        let large = page.height > 1152
        if large, 9 * ink > 2 * gray.count { return nil }
        func margin(_ col: Int, _ step: Int) -> Bool {
            var energy = 0
            for row in 1 ..< 128 {
                var contrast = 0
                for j in 0 ..< 9 {
                    let i = row * 128 + col + step * j
                    let p = Int(gray[i])
                    contrast += max(0, abs(p - Int(gray[i + step])) - abs(p - Int(gray[i - 128])))
                }
                energy += max(0, contrast - 36)
            }
            return energy > 1024
        }
        var x = 0, y = 0, rows = 0
        for row in 8 ..< 120 {
            let before = y
            for i in row * 128 + 8 ..< row * 128 + 120 {
                x += abs(Int(gray[i]) - Int(gray[i + 1]))
                y += abs(Int(gray[i]) - Int(gray[i + 128]))
            }
            if y - before > 3 * 112 { rows += 1 }
        }
        let form = finePrint && !large && paper > 240 && rows > 24 && y > x
        uprightOnly = corrected || form || (rows > 40 && 2 * y > (large ? 5 : 4) * x && !margin(0, 1) && !margin(127, -1))
        return nil
    }

    private func glyphs(_ a: [UInt8], _ bg: [UInt8], _ w: Int, _ sign: Int, keys: Bool) -> [CGRect] {
        let h = a.count / w
        var mask = a.indices.map { Float(sign * (Int(a[$0]) - Int(bg[$0]))) }
        guard let parts = try? components(&mask, stride: w, width: w, height: h,
                                          threshold: keys ? 26 : 16, peak: keys ? 45 : 28, minimum: keys ? 12 : 14) else { return [] }
        return parts.compactMap { q in
            let y = q.pixels.min()! / w, dy = q.pixels.max()! / w + 1 - y, dx = q.right - q.left
            let n = q.pixels.count
            guard (2 ..< 2 * dy).contains(dx), n * 10 >= dx * dy else { return nil }
            if !keys {
                guard (8 ... 110).contains(dy), dy < 14 * dx, n * 100 < 96 * dx * dy || dx * 3 < dy else { return nil }
                return CGRect(x: q.left, y: y, width: dx, height: dy)
            }
            guard (6 ..< 100).contains(dy), dy < 7 * dx else { return nil }
            let p = max(2, dy / 5)
            guard q.left >= p, q.right + p < w, y >= p, y + dy + p < h else { return nil }
            let threshold = sign * Int(bg[(y + dy / 2) * w + q.left + dx / 2]) + 20
            var dirty = 0
            for i in [y - p, y + dy + p] {
                for j in q.left - p ... q.right + p where sign * Int(a[i * w + j]) > threshold { dirty += 1 }
            }
            for j in [q.left - p, q.right + p] {
                for i in y - p ... y + dy + p where sign * Int(a[i * w + j]) > threshold { dirty += 1 }
            }
            guard dirty <= (dx + dy + 4 * p) / 4 else { return nil }
            return CGRect(x: q.left - p, y: y - p, width: dx + 2 * p, height: dy + 2 * p)
        }
    }

    // Isolated strokes need a clear border and regular spacing in both axes.
    // Otherwise leave them to the normal page reader.
    private func keys(_ image: CGImage) async throws -> [Line]? {
        let scale = max(1, Double(max(image.width, image.height)) / 800)
        let w = Int(Double(image.width) / scale), h = Int(Double(image.height) / scale)
        let a = try pixels(image, width: w, height: h)
        guard let bg = mean(a, w, 21) else { return nil }
        var best = 5, size = 0.0, keys = [CGRect](), bright = false
        for sign in [1, -1] {
            let candidates = glyphs(a, bg, w, sign, keys: true).map {
                $0.applying(CGAffineTransform(scaleX: scale, y: scale)).integral
            }
            guard (6 ... 160).contains(candidates.count) else { continue }
            let spacing = candidates.map { p -> Double in
                var x = Double.infinity, y = Double.infinity
                for q in candidates where abs(p.height - q.height) < 0.42 * p.height && p != q {
                    let dx = abs(p.midX - q.midX) / p.height, dy = abs(p.midY - q.midY) / p.height
                    if dx < 1.55 && dy < 0.6 { return 0 }
                    if dx > 1.55 && dx < 9 && dy < 0.52 + 0.12 * dx { x = min(x, hypot(dx, dy)) }
                    if dy > 1.55 && dy < 9 && dx < 2.6 { y = min(y, hypot(dx, dy)) }
                }
                return max(x, y).isFinite ? min(x, y) * p.height : 0
            }
            for (i, pitch) in spacing.enumerated() where pitch > 0 {
                let height = candidates[i].height
                let group = candidates.indices.filter { abs(candidates[$0].height - height) < height * 0.36 }
                let votes = group.count { abs(spacing[$0] - pitch) < pitch * 0.22 }
                if votes > best && 8 * votes > 3 * group.count {
                    best = votes; size = height; bright = sign > 0
                    keys = candidates.filter { abs($0.height - height) < height * 0.44 }
                }
            }
        }
        guard !keys.isEmpty else { return nil }
        let page = try pixels(image, width: image.width, height: image.height)
        // Estimate the row direction from nearby keys, independent of their labels.
        var slopes = keys.compactMap { a -> Float? in
            var distance = Double.infinity, slope: Float?
            for b in keys {
                let x = b.midX - a.midX, y = b.midY - a.midY
                guard abs(x) > size, abs(y) < 0.73 * abs(x) else { continue }
                let d = hypot(x, y)
                if d < distance { distance = d; slope = Float(y / x) }
            }
            return slope
        }
        let tilt = slopes.count >= 4 ? Double(Self.median(&slopes)) : 0
        let u = normalize(Vec(1, tilt)), v = Vec(-u.y, u.x)
        let rotated = abs(tilt) > 0.05
        let crops = keys.compactMap { b -> Strip? in
            if rotated {
                let r = Region(center: Vec(b.midX, b.midY), x: u * (b.width / 2), y: v * (b.height / 2))
                let w = max(2, Int((23 * b.width / b.height).rounded()))
                let ink = Ink(r.sample(page, image.width, size: (w, 28)).data, width: w, bright: bright)
                return Candidate(ink: ink, region: r).prepared(0, direct: true)
            }
            guard let (ink, frame) = crop(b, page, image.width) else { return nil }
            return ink.fit(local: b, frame: frame, transform: .identity)
        }
        let lines = try await read(crops, glyph: true).compactMap { $0 }.filter {
            $0.text.count <= 2 && $0.confidence >= (rotated ? 0.70 : 0.59) && $0.text.allSatisfy { $0.isLetter || $0.isNumber }
        }
        let good = lines.filter { $0.confidence > (rotated ? 0.81 : 0.86) }
        guard good.count >= 4, good.count * 6 >= keys.count || (good.count >= 8 && 3 * best > keys.count) else {
            return best >= 12 && best * 4 > keys.count * 3 ? [] : nil
        }
        let chars = good.filter { $0.text.count == 1 }
        let close = chars.count { q in
            lines.contains { r in
                q.box != r.box && abs(q.box.midX - r.box.midX) < 1.5 * size && abs(q.box.midY - r.box.midY) < 0.6 * size
            }
        }
        guard close * 4 <= chars.count, Set(chars.map(\.text)).count * 2 >= chars.count, chars.count >= 6 else { return nil }
        var rows = Self.clusters(lines, size * 0.6) {
            $0.box.midY - (rotated ? tilt * $0.box.midX : 0)
        }.map { $0.sorted { $0.box.midX < $1.box.midX } }
        // A heading above a keypad has tighter spacing. Read it as one line.
        for (i, row) in rows.enumerated() where row.count >= 4 {
            guard zip(row, row.dropFirst()).count(where: { $1.box.midX - $0.box.midX < 1.5 * size }) >= 3 else { continue }
            let frame = CGRect(x: 0, y: 0, width: image.width, height: image.height)
            let box = row.reduce(CGRect.null) { $0.union($1.box) }.insetBy(dx: -frame.width, dy: -0.2 * size)
            guard let (ink, b) = crop(box.integral.intersection(frame), page, image.width) else { continue }
            if let line = try await read([ink.fit(local: b, frame: b, transform: .identity)])[0],
               line.confidence > 0.85, line.text.count >= row.count { rows[i] = [line] }
        }
        return rows.flatMap { $0 }
    }

    // Keep short blocks at native resolution. A long blank gutter or a thin
    // divider separates columns even when neighboring rows share a baseline.
    mutating func panel(_ image: CGImage) async throws -> [Line]? {
        let w = image.width, h = image.height
        if uprightOnly {
            grayPage = (image, try pixels(image, width: w, height: h))
            return nil
        }
        guard scenes, !receipt else { return nil }
        let sample = try pixels(image, width: 64, height: 64, sample: true)
        let (lo, bg, hi) = Ink.levels(sample, 1)
        let flat = sample.filter({ abs(Int($0) - bg) < 10 }).count
        // On a single key there is no grid to corroborate a reading.
        // Ask both profiles to agree before accepting an isolated letter.
        if hasKeys, flat > 2450, min(w, h) > 24, max(w, h) < 2 * min(w, h),
           Int(sample.max()!) - Int(sample.min()!) > 30 {
            let frame = CGRect(x: 0, y: 0, width: w, height: h)
            let b = frame.insetBy(dx: 0.07 * frame.width, dy: 0.07 * frame.height).integral
            let a = try pixels(image, width: w, height: h)
            if let (ink, box) = crop(b, a, w), box.height > 0.13 * frame.height, box.height < 0.83 * frame.height,
               box.width < 0.82 * frame.width, box.width < 1.65 * box.height,
               abs(box.midX - frame.midX) < 0.14 * frame.width, abs(box.midY - frame.midY) < 0.14 * frame.height {
                let key = [ink.fit(local: b, frame: box, transform: .identity)]
                var standard = self
                standard.field = false
                if let l = try await standard.read(key, glyph: true)[0], l.text.count == 1, l.confidence >= 0.5,
                   l.text.allSatisfy({ $0.isLetter || $0.isNumber }),
                   let other = try await standard.read(key)[0], other.text == l.text, other.confidence >= 0.80 {
                    return [l]
                }
            }
        }
        let photo = w * 4 > h * 5 && bg < 207 && flat < 3000 && hi - lo > 90 &&
            sample.indices.dropFirst().filter { abs(Int(sample[$0]) - Int(sample[$0 - 1])) >= 10 }.count >= 1200
        let dark = flat < 1740 && bg < 138 && 2 * bg < hi + lo + 24
        textured = street && hi - lo > 30 && (field ? flat < 3240 : photo || dark)
        if streetPhoto, max(w, h) >= 1024 { grayPage = (image, try pixels(image, width: w, height: h)) }
        if street, !field, min(w, h) >= 256, w * 10 >= h * 9 {
            // Screen text forms horizontal bands when averaged. Point samples
            // still see the strokes, including light text on a dark display.
            let a = try pixels(image, width: 64, height: 64)
            var x = 0, y = 0, smooth = 0, alias = 0
            for j in 8 ..< 56 {
                for i in (j * 64 + 8) ..< (j * 64 + 56) {
                    let dx = abs(Int(a[i]) - Int(a[i + 1])), dy = abs(Int(a[i]) - Int(a[i + 64]))
                    x += dx; y += dy
                    if max(dx, dy) < 6 { smooth += 1 }
                    alias += abs(Int(sample[i]) - Int(sample[i + 64]))
                }
            }
            if w > h && h >= 320 && x < 8 * 48 * 48 && 10 * y > 13 * x && smooth > 1460 && alias > y + 8 * 48 * 48 {
                textured = false; uprightOnly = true; grayPage = (image, try pixels(image, width: w, height: h))
            } else if hasKeys, let result = try await keys(image) { return result }
            // Sparse storefronts can lack texture. Reuse the screen test to avoid rows of print.
            if glyphScores, !textured, !uprightOnly, w > 1024, w * 4 > h * 5, x > y, bg < 224, hi - lo > 48 {
                let rgb = try pixels(image, width: 32, height: 32, rgb: true)
                if stride(from: 0, to: rgb.count, by: 4).count(where: { abs(Int(rgb[$0]) - Int(rgb[$0 + 2])) > 24 }) > 52 {
                    textured = true
                    grayPage = (image, try pixels(image, width: w, height: h))
                }
            }
        }
        if street, !textured, !field, h >= w, h > 1152 {
            // Small print fades when averaged. Large isolated labels survive.
            func edges(_ a: [UInt8]) -> Int {
                var count = 0
                for y in 6 ..< 58 {
                    for i in (y * 64 + 6) ..< (y * 64 + 57) where abs(Int(a[i]) - Int(a[i + 1])) > 26 { count += 1 }
                }
                return count
            }
            let n = edges(sample)
            if (24 ... 400).contains(n) {
                sparse = try n < 100 || 5 * edges(pixels(image, width: 64, height: 64)) > 2 * n
            }
        }
        guard hi - lo > 30, flat > 3000, h >= 48, h <= 960, w >= 128, w <= 2048 else { return nil }
        let page = try pixels(image, width: w, height: h)
        let limit = max(10, (hi - lo) / 4)
        func active(_ i: Int) -> Bool { abs(Int(page[i]) - bg) > limit }
        var counts = [Int](repeating: 0, count: w)
        for i in page.indices where active(i) { counts[i % w] += 1 }
        guard counts.filter({ $0 * 3 >= 2 * h }).count <= max(3, w / 100) else { return nil }
        var left = w, right = 0, split = 0
        for x in counts.indices where counts[x] > 0 && counts[x] * 3 < 2 * h {
            if left < w && x - right > max(14, min(w / 19, h / 6)) {
                guard split == 0 else { return nil }
                split = (right + x) / 2
            }
            left = min(left, x); right = x
        }
        guard left < right, split == 0 || (w / 5 ... 4 * w / 5).contains(split) else { return nil }
        var boxes = [CGRect]()
        for columns in split == 0 ? [left ... right] : [left ... split, (split + 1) ... right] {
            let start = boxes.count
            for y in 0 ..< h {
                let offset = y * w
                func stroke(_ x: Int) -> Bool { counts[x] * 3 < 2 * h && active(offset + x) }
                guard let l = columns.first(where: stroke), let r = columns.last(where: stroke) else { continue }
                let row = CGRect(x: l, y: y, width: r - l + 1, height: 1)
                if boxes.count > start && row.minY - boxes.last!.maxY <= CGFloat(max(2, h / 80)) {
                    boxes[boxes.count - 1] = boxes.last!.union(row)
                } else { boxes.append(row) }
            }
            guard (2 ... 12).contains(boxes.count - start) else { return nil }
        }
        guard boxes.allSatisfy({ $0.height >= 6 && $0.width >= 3 * $0.height && $0.width < 72 * $0.height }) else { return nil }
        var reader = self
        reader.field = true
        let frame = CGRect(x: 0, y: 0, width: w, height: h)
        let crops = try await Self.concurrent(boxes) { [reader] box -> [Strip] in
            let padded = box.insetBy(dx: -2, dy: -2).intersection(frame)
            guard let (ink, tight) = reader.crop(padded, page, w) else { return [] }
            return ink.fields(padded, tight)
        }
        let lines = try await reader.best(crops, threshold: 0.7)
        return lines.count == boxes.count ? lines : nil
    }

    // Find the angle that concentrates horizontal edges on the fewest rows.
    mutating func straighten(_ image: CGImage, _ guide: CGImage) async throws -> (CGImage, CGImage) {
        let w = 48, h = field ? min(320, max(128, image.height)) : 768
        let a = try pixels(guide, width: w, height: h)
        let corners = [a[0], a[w - 1], a[a.count - w], a[a.count - 1]]
        // Keep the original tilt-only preprocessing for format 2 checkpoints.
        if !checkedPaper, !field, direction != nil,
           !uprightOnly || image.width < 768 || (!receipt && image.height >= image.width),
           corners.filter({ $0 < 235 }).count >= 3, let warp = perspective(guide),
           let page = warp(image), let input = image === guide ? page : warp(guide) {
            return (page, input)
        }
        let ratio = Double(image.width) * Double(h) / Double(image.height * w)
        let edges = (w ..< (h - 1) * w).map { abs(Int(a[$0 - w]) - Int(a[$0 + w])) }
        @Sendable func score(_ k: Int) -> Double {
            let slope = Double(k) * Double.pi / 1440 * ratio
            let offsets = (0 ..< w).map { Int((slope * Double($0 - w / 2)).rounded()) }
            var energy = 0.0
            for y in (h / 19) ..< h - h / 19 {
                var left = 0, right = 0
                for x in 2 ..< w - 2 {
                    let r = y + offsets[x]
                    if r < 1 || r >= h - 1 { continue }
                    let edge = edges[(r - 1) * w + x]
                    if x < w / 2 { left += edge } else { right += edge }
                }
                energy += Double(left * left + right * right)
            }
            return energy
        }
        let angles = Array(-24 ... 24)
        let scores = try await Self.concurrent(angles, transform: score)
        guard let best = scores.indices.max(by: { scores[$0] < scores[$1] }),
              scores[best] > scores[angles.count / 2] * (field ? 1.05 : 1.015) else { return (image, guide) }
        let angle = angles[best]
        let slip = receipt && uprightOnly && finePrint
        if slip && abs(angle) <= 3 { return (image, guide) }
        let width = image.width, height = image.height
        func rotate(_ source: CGImage, color: Bool = false) throws -> CGImage {
            let rgb = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
            guard let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: color ? rgb : CGColorSpaceCreateDeviceGray(),
                                      bitmapInfo: color ? CGImageAlphaInfo.noneSkipFirst.rawValue : 0)
            else { throw Failure.image }
            let rect = CGRect(x: 0, y: 0, width: width, height: height)
            ctx.setFillColor(gray: 1, alpha: 1); ctx.fill(rect)
            ctx.translateBy(x: rect.midX, y: rect.midY)
            ctx.rotate(by: CGFloat(angle) * .pi / 1440)
            ctx.interpolationQuality = color && slip ? .low : .high
            ctx.draw(source, in: rect.offsetBy(dx: -rect.midX, dy: -rect.midY))
            guard let result = ctx.makeImage() else { throw Failure.image }
            return result
        }
        let page = try rotate(image, color: image.colorSpace?.model == .rgb)
        // The aligned colour frame already contains the rotated receipt. Reuse its luminance.
        if slip && image === guide {
            grayPage = (page, try pixels(page, width: width, height: height))
            return (page, page)
        }
        if !receipt, image === guide, let (source, gray) = grayPage, source === image,
           let rotated = process(gray, width, width, height, {
               vImageRotate_Planar8(&$0, &$1, nil, Float(angle) * .pi / 1440, 255, vImage_Flags(kvImageBackgroundColorFill))
           }) {
            grayPage = (page, rotated)
            return (page, page)
        }
        return try (page, image === guide && page.colorSpace?.model != .rgb ? page : rotate(guide))
    }

    // Distribute expensive crops across workers and restore the original order.
    static func concurrent<Input: Sendable, Output: Sendable>(
        _ values: [Input], limit: Int = 6,
        transform: @Sendable @escaping (Input) async throws -> Output
    ) async throws -> [Output] {
        guard !values.isEmpty else { return [] }
        let n = min(values.count, limit)
        return try await withThrowingTaskGroup(of: (Int, [Output]).self) { tasks in
            for i in 0 ..< n {
                tasks.addTask {
                    var chunk: [Output] = []
                    for j in stride(from: i, to: values.count, by: n) {
                        try Task.checkCancellation()
                        let value = try await transform(values[j])
                        chunk.append(value)
                    }
                    return (i, chunk)
                }
            }
            var parts = [[Output]](repeating: [], count: n)
            for try await (i, chunk) in tasks {
                parts[i] = chunk
            }
            return values.indices.map { parts[$0 % n][$0 / n] }
        }
    }

    private static func bands(height: Int) -> [Range<Int>] {
        stride(from: 0, to: height, by: bandHeight).map { $0 ..< min($0 + bandHeight, height) }
    }

    private static let ink: [Float] = (0 ... 255).map { 1 - Float($0) / 255 }

    private typealias Maps = (w: Int, h: Int, stride: Int, scale: Vec, normal: [Float], angled: [Float], codes: [Barcode], art: [Float])

    private func mean(_ a: [UInt8], _ w: Int, _ k: UInt32) -> [UInt8]? {
        process(a, w, w, a.count / w) {
            vImageBoxConvolve_Planar8(&$0, &$1, nil, 0, 0, k, k, 0, vImage_Flags(kvImageEdgeExtend))
        }
    }

    // Boost faint signs on the smallest view. Read the original pixels.
    private func contrast(_ a: [UInt8], _ w: Int) -> [UInt8] {
        guard let bg = mean(a, w, 35) else { return a }
        var result = a
        for i in a.indices { result[i] = UInt8(abs(Int(a[i]) - Int(bg[i]))) }
        guard let spread = mean(result, w, 35) else { return a }
        let gain = (0 ... 255).map { min(6, 52.8 / (5 + Double($0))) }
        for i in a.indices {
            let v = Double(a[i])
            result[i] = UInt8(clamping: Int(128 + 0.1 * (v - 128) + (v - Double(bg[i])) * gain[Int(spread[i])]))
        }
        return result
    }

    private func detect(_ image: CGImage, edge: Int, codesOnly: Bool = false, level: Int = 0,
                        crop: CGRect? = nil) async throws -> Maps {
        let cols = Int(crop?.width ?? CGFloat(image.width))
        let rows = Int(crop?.height ?? CGFloat(image.height))
        let scale = Double(edge) / Double(max(cols, rows))
        // Preserve the vertical pitch of fine print while reducing horizontal work.
        let narrow = uprightOnly && !receipt && (corrected || image.height <= 1152) && !codesOnly
        let w = max(1, Int((Double(cols) * scale * (narrow ? 0.85 : 1)).rounded()))
        let h = crop == nil ? max(1, Int((Double(rows) * scale).rounded())) : 432
        // The upright function can process a whole sheet in one call. Pad with
        // paper to a compiled shape, retaining the unpadded map dimensions.
        let sheet = uprightOnly && !codesOnly && !field && level == 0 && !sparse && !streetPhoto &&
            h >= w && h <= 1152 && w <= (h == 1152 ? 1024 : h <= 768 ? 704 : 448) ? paper : nil
        let width = sheet == nil ? (w + 7) / 8 * 8 : max((w + 63) / 64 * 64, h == 1152 ? 256 : 448)
        let height = sheet == nil ? (h + 7) / 8 * 8 : max(640, (h + 127) / 128 * 128)
        let input: [UInt8]
        if let crop {
            guard let (page, plane) = grayPage, page === image else { throw Failure.image }
            guard let scaled = process(plane, cols, w, h, pitch: image.width, { src, dst in
                src.data += Int(crop.minY) * image.width + Int(crop.minX)
                src.height = UInt(rows)
                return vImageScale_Planar8(&src, &dst, nil, 0)
            }) else { throw Failure.image }
            input = scaled
        } else { input = try pixels(image, width: w, height: h) }
        let gray = level == 3 && signVotes != nil ? contrast(input, w) : input
        // Keep 48 rows of context at each seam, then join the cores
        // before grouping connected pixels. Completion order is irrelevant.
        let extra = level > 0
        let invert = extra && level != 3
        let bands = extra || sheet != nil ? [0 ..< height] : Self.bands(height: height)
        let outputs = try await Self.concurrent(bands) { [self] band in
            let rows = max(0, band.lowerBound - 48) ..< min(height, band.upperBound + 48)
            let input = try MLMultiArray(shape: [1, 1, NSNumber(value: rows.count), NSNumber(value: width)],
                                         dataType: .float32)
            try input.withUnsafeMutableBytes { raw, strides in
                guard strides[3] == 1 else { throw Failure.model }
                let dst = raw.bindMemory(to: Float.self)
                for (i, y) in rows.enumerated() {
                    let row = i * strides[2], columns = y < h ? w : 0
                    for x in 0 ..< columns {
                        let value = gray[y * w + x]
                        dst[row + x] = Self.ink[Int(invert ? 255 - value : value)]
                    }
                    for x in columns ..< width {
                        dst[row + x] = 0
                    }
                }
            }
            let i = extra ? (1 + level) % detectors.count : band.lowerBound / Self.bandHeight
            let fast = wideScene && cameraSizes.contains(SIMD2(width, rows.count))
            let model = sheet ?? (fast ? camera[i] : detectors[i])
            var inputs = ["images": input]
            let skip = codesOnly || sparse || streetPhoto
            if model.modelDescription.inputDescriptionsByName["skip"] != nil {
                let branch: Float = codesOnly ? 2 : skip ? 1 : uprightOnly ? -1 : 0
                inputs["skip"] = try tensor([branch], [1])
            }
            // Alias the unused output so all graphs share the same plane indices.
            let names = sheet != nil ? ["regions", "regions", "codes"] :
                fast ? ["oriented", "oriented", "codes"] : detectorOutputs
            let output = try await self.outputs(model, inputs, codesOnly ? ["codes"] : names)
            let area = width * rows.count
            let count = area / (scenes ? 16 : 32)
            if codesOnly {
                guard output[0].count == count else { throw Failure.model }
                return (rows, output)
            }
            guard skip || output[0].count == 3 * area, uprightOnly || output.count < 2 || output[1].count == area,
                  output.count < 3 || output[2].count == count else { throw Failure.model }
            return (rows, output)
        }
        // Join bands before grouping lines or symbols that cross a seam.
        func assemble(_ key: Int, _ step: Int, _ channels: Int) -> [Float] {
            if outputs.count == 1 { return values(outputs[0].1[key]) { Array($0) } }
            let area = width * height / (step * step)
            var map = [Float](repeating: 0, count: channels * area)
            for (band, (rows, output)) in zip(bands, outputs) {
                let count = band.count * width / (step * step)
                values(output[key]) { src in
                    for c in 0 ..< channels {
                        let i = c * area + band.lowerBound * width / (step * step)
                        let j = (c * rows.count + band.lowerBound - rows.lowerBound) * width / (step * step)
                        map.replaceSubrange(i ..< i + count, with: src[j ..< j + count])
                    }
                }
            }
            return map
        }
        let ratio = Vec(Double(cols) / Double(w), Double(rows) / Double(h))
        let art = detectorOutputs.count == 3 && !extra ? assemble(codesOnly ? 0 : 2, 8, scenes ? 4 : 2) : []
        let codes = art.isEmpty ? [] : locateCodes(art, stride: width / 8, scale: 8 * ratio, image: image, gray: gray, width: w)
        if codesOnly { return (w, h, width, ratio, [], [], codes, []) }
        let normal = sparse || streetPhoto ? [] : assemble(0, 1, 3)
        return (w, h, width, ratio, normal, direction == nil || uprightOnly ? [] : assemble(1, 2, 4), codes, art)
    }

    private func localPaper(_ image: CGImage) throws -> CGImage {
        guard receipt, hasRegister || router != nil else { return image }
        let w = image.width, h = image.height
        let sample = try pixels(image, width: 96, height: 96, sample: true)
        let (lo, paper, _) = Ink.levels(Self.center(sample, inset: 16), 1)
        guard (6 ..< 176).contains(paper - lo), paper < 248 else { return image }

        // Subtract the local paper level. Limit the gain in shadows and on blank paper.
        func size(_ divisor: Double) -> UInt32 { 1 + 2 * UInt32((Double(min(w, h)) / divisor).rounded()) }
        let gray = try pixels(image, width: w, height: h)
        guard let bg = mean(gray, w, size(38)) else { return image }
        var ink = [UInt8](repeating: 0, count: gray.count)
        for i in gray.indices {
            ink[i] = UInt8(clamping: Int(bg[i]) - Int(gray[i]))
        }
        guard let depth = mean(ink, w, size(24)) else { return image }
        let gain = min(3, max(1, 80 / Float(paper - lo)))
        let gains = (0 ... 255).map { min(4.5 * gain, max(1.25, 40 * gain / (6 + Float($0)))) }
        for i in ink.indices {
            ink[i] = UInt8(clamping: 240 + Int(Float(Int(gray[i]) - Int(bg[i])) * gains[Int(depth[i])]))
        }
        return try grayImage(ink, w) ?? image
    }

    func recognize(_ image: CGImage) async throws -> ([Line]?, [Barcode]) {
        let result = try await scan(image)
        guard sparse, result.0 == nil else { return result }
        var full = self
        full.sparse = false
        return try await full.scan(image)
    }

    // Keep horizontal detections if crosshatching overwhelms the angled map.
    private func orientedParts(_ m: inout Maps, fallback: Bool, extra: Bool = false) throws -> [Component] {
        guard !m.angled.isEmpty else { return [] }
        do {
            let parts = try components(&m.angled, stride: m.stride / 2, width: (m.w + 1) / 2, height: (m.h + 1) / 2,
                                       threshold: extra ? 0 : streetPhoto ? 0.75 : sparse ? -2.4 : -1.05,
                                       peak: extra ? 2.4 : streetPhoto ? 3.25 : 2.1, minimum: 3)
            guard streetPhoto else { return parts }
            let ranked = parts.sorted { $0.score > $1.score }
            return splitSigns ? Array(ranked.prefix(96)) : ranked
        } catch Failure.dense where fallback { return [] }
    }

    // Widely spaced letters can produce separate center strips. Group strokes
    // of similar height along a common baseline, in either contrast polarity.
    private func lettering(_ image: CGImage) async throws -> [Region] {
        guard signVotes != nil else { return [] }
        let scale = 832 / Double(max(image.width, image.height))
        let w = Int(Double(image.width) * scale), h = Int(Double(image.height) * scale)
        guard min(w, h) > 17 else { return [] }
        let a = try pixels(image, width: w, height: h)
        guard let bg = mean(a, w, 17) else { return [] }
        let groups = try await Self.concurrent([1, -1]) { [self] sign -> [(Double, Region)] in
            let boxes = glyphs(a, bg, w, sign, keys: false).sorted { $0.midX < $1.midX }
            guard boxes.count < 450 else { return [] }
            var groups = [(Double, Region)]()
            var used = [Bool](repeating: false, count: boxes.count)
            for (i, p) in boxes.enumerated() where !used[i] {
                var heights = [p.height], q = p
                for j in i + 1 ..< boxes.count {
                    let b = boxes[j], dx = b.midX - q.midX, dy = b.midY - q.midY
                    if b.midX - q.maxX > 2 * p.height { break }
                    let gap = (b.minX - q.maxX) / p.height
                    guard gap > -0.19, gap < 0.76, abs(b.height / p.height - 1) < 0.37,
                          dx > 0.21 * p.height, abs(dy) < 0.17 * p.height + dx * 0.42 else { continue }
                    if heights.count > 1, abs(dy - (q.midY - p.midY) / (q.midX - p.midX) * dx) > p.height * 0.25 { continue }
                    used[j] = true; heights.append(b.height); q = b
                }
                guard heights.count >= 3 else { continue }
                let u = normalize(Vec(q.midX - p.midX, q.midY - p.midY))
                let l = Vec(p.minX, p.midY), r = Vec(q.maxX, q.midY), height = heights.sorted()[heights.count / 2]
                let region = Region(center: (l + r) / (2 * scale), x: u * ((dot(r - l, u) * 0.5 + height * 0.09) / scale),
                                    y: Vec(-u.y, u.x) * (height * 0.64 / scale))
                if region.isWord { groups.append((Double(min(8, heights.count)) * sqrt(height), region)) }
            }
            return groups
        }
        return groups.joined().sorted { $0.0 > $1.0 }.map(\.1)
    }

    // A stricter cut separates words joined by weak strokes on the same sign.
    private func cores(_ m: Maps, offset: Vec = .zero) async throws -> [Region] {
        guard splitSigns, !m.angled.isEmpty else { return [] }
        var centers = Array(m.angled.prefix(m.angled.count / 4))
        let parts: [Component]
        do {
            parts = try components(&centers, stride: m.stride / 2, width: (m.w + 1) / 2,
                                   height: (m.h + 1) / 2, threshold: 2.4, peak: 3.3, minimum: 3)
        } catch Failure.dense { return [] }
        let sorted = parts.sorted { $0.score > $1.score }
        let words = try await angled(Array(sorted.prefix(56)), data: m.angled, stride: m.stride / 2,
                                     scale: m.scale, offset: offset)
        return Array(words.lazy.filter { $0.isWord && $0.height >= 8 }.prefix(32))
    }

    // Fit large signs into the detector's receptive field. Read the original ink.
    private func largeSigns(_ image: CGImage) async throws -> (scales: [[Region]], cores: [Region]) {
        guard wideScene else { return ([], []) }
        async let letters = lettering(image)
        // A closer view of the central band reuses the first camera band's shape.
        let w = Double(image.width), h = Double(image.height)
        let dx = min(w, round(0.71 * max(w, h))), dy = min(h, max(1, round(dx * 432 / 1280)))
        let band = CGRect(x: round((w - dx) / 2), y: round(0.39 * (h - dy)), width: dx, height: dy)
        let edges = visualSigns && dx >= 384 && dy < h ? [992, 688, 448, 1280] : [992, 688, 448]
        let pools = try await Self.concurrent(Array(edges.enumerated())) { i, edge in
            let level = i + 1
            let crop = level == 4 ? band : nil
            var m = try await detect(image, edge: edge, level: level, crop: crop)
            let origin = crop.map { Vec($0.minX, $0.minY) } ?? .zero
            let extra = level == 1 || level == 4 ? try await cores(m, offset: origin) : []
            let parts = try orientedParts(&m, fallback: true, extra: true)
            let words = try await angled(parts, data: m.angled, stride: m.stride / 2, scale: m.scale, offset: origin)
            return (words, extra)
        }
        var scales = pools.map { $0.0 }
        try await scales.insert(letters, at: 3)
        return (scales, pools.flatMap { $0.1 })
    }

    private func scan(_ sourceImage: CGImage) async throws -> ([Line]?, [Barcode]) {
        let image = try localPaper(sourceImage)
        async let source = pixels(image, width: image.width, height: image.height)
        // Upscaling a short slip fragments dots and ruled lines. Give longer
        // receipts more rows while keeping a similar number of pixels per glyph.
        let clear = narrowFields && image === sourceImage
        let edge: Int
        if field {
            let aspect = Double(image.width) / Double(image.height)
            if aspect < 2 { edge = textured && aspect > 1.1 ? 320 : 768 }
            else if (3.7 ... 5.5).contains(aspect) { edge = min(768, max(256, image.width)) }
            else { edge = 400 }
        } else if receipt {
            edge = min(1152, max(clear ? 640 : 704, 448 * max(image.width, image.height) / min(image.width, image.height)))
        } else if corrected { edge = 1152 }
        else if uprightOnly { edge = image.width > image.height ? 864 : image.height > 1152 ? 768 : finePrint ? 1152 : 1088 }
        else if sparse { edge = 1152 }
        else if textured { edge = min(1280, max(960, image.width, image.height)) }
        else if street && image.width > image.height { edge = min(1152, max(768, image.width)) }
        else if street && image.height < 768 { edge = 960 }
        else { edge = Self.edge }
        async let large = largeSigns(image)
        var maps = try await detect(image, edge: edge)
        // A close two-row plate needs less magnification than a car in the distance.
        if field, scenes, edge == 768, image.width < 2 * image.height,
           maps.art.suffix(maps.art.count / 4).filter({ $0 > 0 }).count * 32 > maps.art.count {
            maps = try await detect(image, edge: 400)
        }
        let w = maps.w, h = maps.h, width = maps.stride, scale = maps.scale
        // Upsampling small photos can blur wide bars. Check a thumbnail
        // alongside transcription on a miss, keeping the original text maps.
        let found = maps.codes
        func word(_ line: Line) -> Bool {
            line.confidence > 0.85 && line.text.filter { $0.isLetter || $0.isNumber }.count >= 3
        }
        let area = maps.art.count / 4
        func artwork(_ line: Line, _ threshold: Float) -> Bool {
            let box = line.box
            let span = Vec(box.width, box.height) / (24 * scale)
            let center = Vec(box.midX, box.midY) / (8 * scale)
            for j in -1 ... 1 {
                let y = Int(center.y + Double(j) * span.y)
                for k in -1 ... 1 {
                    let x = Int(center.x + Double(k) * span.x)
                    let i = y * (width / 8) + x
                    if x >= 0 && x < width / 8 && i >= 0 && i < area && maps.art[area * 2 + i] > threshold { return true }
                }
            }
            return false
        }
        // A selected line is already a crop. Splitting at punctuation can lose
        // the start of a price or a URL. Leave graphics and separate rows alone.
        if field, found.isEmpty, image.width > image.height,
           !scenes || maps.art[(2 * area) ..< (3 * area)].filter({ $0 > 0 }).count * 10 < area {
            let ink = try await Ink(source, width: image.width)
            let box = ink.bounds
            let rows = Int(box.minY + box.height / 4) ..< Int(box.maxY - box.height / 4)
            let short = street && !textured && box.width >= 1.25 * box.height && box.width < 4 * box.height &&
                abs(2 * box.midX - Double(image.width)) < box.height / 2
            let wide = box.width >= 4 * box.height && box.minX <= 0.25 * Double(image.width) && box.maxX >= 0.75 * Double(image.width)
            if short || wide,
               box.height < 0.8 * Double(image.height),
               abs(2 * box.midY - Double(image.height)) < box.height,
               rows.allSatisfy({ y in ink.data[(y * ink.pitch) ..< ((y + 1) * ink.pitch)].contains { $0 > 85 } }),
               let line = try await best([ink.fields(box, box)], threshold: 0.85).first,
               short || line.text.count >= 4 { return ([line], []) }
        }
        if field, textured, found.isEmpty, max(image.width, image.height) < 10 * min(image.width, image.height) {
            let plate = Array(maps.art.suffix(area))
            if plate.contains(where: { $0 > 0 }) {
                let tags = try await registrations(plate, width / 8, 8 * scale, source, image.width)
                if !tags.isEmpty { return (tags, []) }
            }
            let size = Vec(Double(image.width), Double(image.height)) / 2
            let crop = size.y > size.x
                ? Region(center: size, x: Vec(0, size.y), y: Vec(-size.x, 0))
                : Region(center: size, x: Vec(size.x, 0), y: Vec(0, size.y))
            let words = try await signs([crop], source, image.width)
            if !words.isEmpty { return (words, []) }
        }
        let retry = !field && detectorOutputs.count == 3 && found.isEmpty && max(image.width, image.height) <= 768
        async let codes = retry ? detect(image, edge: 320, codesOnly: true).codes : found
        do {
            let horizontal = maps.normal.isEmpty ? [] : try components(
                &maps.normal, stride: width, width: w, height: h,
                threshold: -1.1, peak: narrowFields ? 1.35 : 2.2, minimum: narrowFields ? 5 : 9
            )
            // On an upright receipt, a column of prices can resemble a vertical word.
            let slip = receipt && h > w && horizontal.lazy.filter { $0.right - $0.left > w / 12 }.prefix(12).count == 12
            let extraWords = wideScene ? try await cores(maps) : []
            let ranked = slip ? [] : try orientedParts(&maps, fallback: !horizontal.isEmpty)
            let geometry = maps.angled
            async let candidates = angled(ranked, data: geometry, stride: width / 2, scale: scale)
            if streetPhoto {
                let (regions, page, extra) = try await (candidates, source, large)
                async let reading = signs(regions, page, image.width, large: extra.scales, cores: extraWords + extra.cores)
                var plates = try await registrations(Array(maps.art.suffix(area)), width / 8, 8 * scale, page, image.width)
                var (symbols, lines) = try await (codes, reading)
                // A toolbar icon can look like one or two characters.
                if splitSigns {
                    lines.removeAll { $0.confidence < 0.9 && $0.text.count <= 2 && artwork($0, 8) }
                }
                // A storefront can light up a code or plate mask. Prefer legible words.
                if wideScene, !symbols.isEmpty || !plates.isEmpty {
                    let print = lines.filter { word($0) && $0.text.allSatisfy(\.isLetter) }
                    symbols.removeAll { code in print.contains(where: code.covers) }
                    plates.removeAll { plate in print.contains { Self.overlap(plate.box, $0.box) > 0.5 } }
                }
                lines.removeAll { line in
                    symbols.contains { $0.covers(line) } || plates.contains { Self.overlap($0.box, line.box) > 0.5 }
                }
                return (scene(lines + plates, CGSize(width: image.width, height: image.height)), symbols)
            }
            let normal = try await boxes(horizontal, maps.normal, stride: width, sx: scale.x, sy: scale.y,
                                         image: image, clear: clear)
            let text = try await transcribe(image, source, normal, candidates)
            // Fall back to the full decoder unless the rotated lines corroborate one another.
            if sparse {
                let rows = text.1
                let side = rows.lazy.filter { $0.box.height > 1.8 * $0.box.width && $0.text.count >= 3 }
                guard text.2, rows.count >= 6, side.prefix(2).count == 2 else { return (nil, []) }
            }
            var symbols = try await codes
            if scenes && !symbols.isEmpty {
                // Dense numbers on a receipt can resemble a QR grid.
                let print = (text.0 + text.1).filter(word)
                symbols.removeAll { code in print.contains(where: code.covers) }
            }
            var lines = try await arrange(text, image, symbols)
            if scenes && !receipt {
                let words = lines.lazy.filter(word).prefix(2).count
                // A chart can light up the mask under its tick labels. Keep
                // credible print and probe several points on short fragments.
                let threshold: Float = words < 2 ? (field && street ? -4 : -0.5) : 3.5
                lines.removeAll { (line: Line) -> Bool in
                    if words < 2 {
                        if word(line) { return false }
                    } else if line.text.allSatisfy({ $0.isLetter || $0.isNumber }) ||
                        (line.text.count > 1 && (!text.2 || line.confidence >= 0.85)) { return false }
                    return artwork(line, threshold)
                }
                // A plate-only reader can turn an ordinary button label into a number.
                guard words < 2, !lines.contains(where: {
                    $0.text.filter(\.isLowercase).count >= ($0.confidence >= 0.91 ? 3 : 4)
                }) else { return (lines, symbols) }
                let plates = try await registrations(Array(maps.art.suffix(area)), width / 8, 8 * scale, source, image.width)
                for plate in plates {
                    let bounds = plate.box
                    lines.removeAll { bounds.contains(CGPoint(x: $0.box.midX, y: $0.box.midY)) }
                    lines.append(plate)
                }
            }
            return (lines, symbols)
        } catch Failure.dense {
            if sparse { return (nil, []) }
            // Excessive text proposals should not discard a valid code region.
            let symbols = try await codes
            guard !symbols.isEmpty else { throw Failure.dense }
            return (nil, symbols)
        }
    }

    // Fit the center and slope to all plate cells. A stray border pixel
    // should not decide where the first or last character gets cropped.
    private func registrations(_ map: [Float], _ cols: Int, _ scale: Vec, _ page: [UInt8], _ stride: Int) async throws -> [Line] {
        var mask = map
        let groups = try components(&mask, stride: cols, width: cols, height: mask.count / cols, threshold: 0, peak: field ? 2 : 4, minimum: 24)
        var regions = groups.compactMap { group -> Region? in
            let ids = group.pixels, n = Double(ids.count)
            let close = field && ids.count * 6 > map.count
            guard ids.reduce(0.0, { $0 + Double(map[$1]) }) >= (close ? 1.15 : 2.1) * n else { return nil }
            let pts = ids.map { Vec(Double($0 % cols) + 0.5, Double($0 / cols) + 0.5) }
            let c = pts.reduce(.zero, +) / n
            var sum = Vec.zero, xy = 0.0
            for p in pts {
                let d = p - c
                sum += d * d
                xy += d.x * d.y
            }
            let slope = xy / max(sum.x, 0.001)
            let w = sqrt(12 * sum.x / n + 1), h = sqrt(12 * max(0, sum.y - xy * slope) / n + 1)
            guard (2.45 ... 6.4).contains(w / h), abs(slope) < 0.4, n > 0.83 * w * h else { return nil }
            let adjusted = c - Vec(0, 0.04 * h)
            return Region(center: adjusted * scale, x: Vec(1, slope) * scale * (0.51 * w), y: Vec(0, 0.5 * h) * scale)
        }
        let frame = Vec(Double(stride), Double(page.count / stride)) / 2
        if field, (3.7 ... 5.5).contains(frame.x / frame.y), map.contains(where: { $0 > 0 }) {
            regions = [Region(center: frame, x: Vec(frame.x, 0), y: Vec(0, frame.y))]
        }
        let crops = regions.compactMap { region -> Strip? in
            let slope = region.x.y / region.x.x
            let pixels = region.sample(page, stride, size: (160, 32)).data
            let lo = Float(pixels.min()!), hi = Float(pixels.max()!)
            guard hi - lo > 20 else { return nil }
            let box = CGRect(x: region.origin.x, y: region.origin.y, width: 2 * region.x.x, height: 2 * region.y.y)
            let transform = CGAffineTransform(a: 1, b: slope, c: 0, d: 1, tx: 0, ty: -slope * box.minX)
            let dark = Float(Ink.levels(pixels, 1).1) * 2 < hi + lo
            let gain: Float = (dark ? -2 : 2) / (hi - lo)
            return Strip(local: box, transform: transform, pixels: pixels.map { (Float($0) - (lo + hi) * 0.5) * gain }, ink: box, width: 152)
        }
        return try await read(crops, plate: true).compactMap { item in
            guard var line = item, (5 ... 9).contains(line.text.count), line.confidence >= 0.84,
                  line.text.contains(where: \.isNumber), line.text.contains(where: \.isLetter),
                  line.text.allSatisfy({ $0.isASCII && ($0.isUppercase || $0.isNumber) }) else { return nil }
            line.role = "plate"
            return line
        }
    }

    // Double the gradient angle to combine opposite edges, then double
    // it again to check the two perpendicular axes of a QR grid.
    private func codeEdges(_ ids: [Int], _ cols: Int, _ gray: [UInt8], _ width: Int, qr: Bool, side: Vec) -> Bool {
        var axis = Vec.zero, grid = Vec.zero, total = 0.0
        let height = gray.count / width
        for id in ids {
            let x = 8 * (id % cols), y = 8 * (id / cols)
            for row in stride(from: y + 1, to: min(y + 8, height - 1), by: 2) {
                for col in stride(from: x + 1, to: min(x + 8, width - 1), by: 2) {
                    let i = row * width + col
                    let a = Double(gray[i + 1]) - Double(gray[i - 1])
                    let b = Double(gray[i + width]) - Double(gray[i - width])
                    let energy = a * a + b * b
                    let u = a * a - b * b, v = 2 * a * b
                    total += energy
                    axis += Vec(u, v)
                    if qr { grid += Vec(u * u - v * v, 2 * u * v) / (energy + 1) }
                }
            }
        }
        // Bars run across the short side. A grille can be just as regular.
        if !qr {
            let along = Vec(side.x * side.x - side.y * side.y, 2 * side.x * side.y)
            return length(axis) > 0.75 * total && (!scenes || dot(axis, along) > 0)
        }
        // Sparse or oblong patches need a clear grid even at small sizes.
        if scenes && Double(ids.count) < 0.6 * length_squared(side) { return length(grid) > 0.3 * total + length(axis) }
        return total > 0 && length(axis) <= 0.45 * total && (ids.count < 36 || length(grid) > 0.3 * total)
    }

    // A square QR code has no stable principal axis. Find the smallest
    // enclosing rectangle over the distinct orientations in a quarter turn.
    private func locateCodes(_ maps: [Float], stride: Int, scale: Vec, image: CGImage,
                             gray: [UInt8], width: Int) -> [Barcode]
    {
        let area = maps.count / (scenes ? 4 : 2)
        // Large photos have no thumbnail retry. Allow smaller, well-filled masks there.
        let fine = scenes && max(image.width, image.height) > 768 && max(width, gray.count / width) == Self.edge
        let cells = fine ? 8 : 12
        var results = [Barcode]()
        for k in 0 ..< 2 {
            let start = k * area
            var mask = Array(maps[start ..< start + area])
            guard let groups = try? components(&mask, stride: stride, width: stride, height: area / stride,
                                               threshold: -1, peak: fine ? 5.5 : 6.5, minimum: cells) else { continue }
            for group in groups {
                let all = group.pixels
                // Weak cells bridge damage. Fit the outline to the stronger cells.
                let ids = all.filter { maps[start + $0] >= 0 }
                guard ids.count >= cells else { continue }
                let points = ids.map { Vec(Double($0 % stride) + 0.5, Double($0 / stride) + 0.5) }
                var best = Double.infinity, region = Region(center: .zero, x: .zero, y: .zero)
                for angle in Swift.stride(from: 0.0, to: 90.0, by: 5) {
                    let a = angle * .pi / 180
                    let u = Vec(cos(a), sin(a)), v = Vec(-u.y, u.x)
                    var lo = Vec(repeating: Double.infinity), hi = -lo
                    for p in points {
                        let projected = Vec(dot(p, u), dot(p, v))
                        lo = simd_min(lo, projected); hi = simd_max(hi, projected)
                    }
                    let span = hi - lo + 1, mid = (hi + lo) / 2
                    if span.x * span.y < best {
                        best = span.x * span.y
                        region = Region(center: mid.x * u + mid.y * v, x: u * (span.x / 2), y: v * (span.y / 2))
                    }
                }
                guard Double(ids.count) >= 0.5 * best else { continue }
                // At four grid cells across, even one uncertain edge lowers a QR mask's mean score.
                let compact = fine && (k == 0 || all.count <= 16) && Double(ids.count) > 0.8 * best
                let minimum: Float = all.count < 64 && !compact ? 4.5 : (k == 1 ? 2.5 : 3)
                guard all.reduce(Float.zero, { $0 + maps[start + $1] }) >= minimum * Float(all.count) else { continue }
                let w = region.width, h = region.height
                if scenes && k == 0 && max(w, h) < 1.4 * min(w, h) { continue }
                if max(w, h) > (k == 1 ? 1.9 : 10) * min(w, h) { continue }
                guard codeEdges(ids, stride, gray, width, qr: k == 1, side: 2 * (w > h ? region.x : region.y)) else { continue }
                let x = region.x * (k == 1 ? 1.18 : 1)
                let y = region.y * (k == 1 ? 1.18 : 1)
                let c = region.center
                let path = CGMutablePath()
                let corners: [Vec] = [c - x - y, c + x - y, c + x + y, c - x + y]
                path.addLines(between: corners.map { p in
                    CGPoint(x: min(Double(image.width), max(0, p.x * scale.x)),
                            y: min(Double(image.height), max(0, p.y * scale.y)))
                })
                path.closeSubpath()
                results.append(Barcode(isQR: k == 1, path: path))
            }
        }
        return results.sorted {
            let a = $0.path.boundingBox, b = $1.path.boundingBox
            return (a.minY, a.minX) < (b.minY, b.minX)
        }
    }

    typealias Component = (left: Int, right: Int, pixels: [Int], score: Float)

    private func components(_ map: inout [Float], stride width: Int, width w: Int, height h: Int,
                            threshold: Float, peak: Float, minimum: Int) throws -> [Component]
    {
        var components: [Component] = []
        var pending = [Int](), indices = [Int]()
        // Eight-connected center strips vote for the upper and lower edges.
        for start in 0 ..< width * h where map[start] >= threshold && start % width < w {
            pending.append(start)
            indices.removeAll(keepingCapacity: true)
            var score = -Float.infinity, left = w, right = 0
            // Flood contiguous spans instead of pushing all eight neighbours per pixel.
            while let i = pending.popLast() {
                if map[i] < threshold { continue }
                let y = i / width, row = y * width
                var lo = i, hi = i + 1
                while lo > row, map[lo - 1] >= threshold {
                    lo -= 1
                }
                while hi < row + w, map[hi] >= threshold {
                    hi += 1
                }
                left = min(left, lo - row); right = max(right, hi - row)
                for k in lo ..< hi {
                    score = max(score, map[k])
                    map[k] = -.infinity
                    indices.append(k)
                }
                for other in max(0, y - 1) ... min(h - 1, y + 1) where other != y {
                    let offset = (other - y) * width
                    var inside = false
                    for j in max(row, lo - 1) + offset ..< min(row + w, hi + 1) + offset {
                        let active = map[j] >= threshold
                        if active, !inside { pending.append(j) }
                        inside = active
                    }
                }
            }
            if score >= peak, indices.count >= minimum {
                guard components.count < 1500 else { throw Failure.dense }
                components.append((left, right, indices, score))
                indices = []
            }
        }
        return components
    }

    private func boxes(_ components: [Component], _ data: [Float], stride width: Int, sx: Double, sy: Double,
                       image: CGImage, clear: Bool) async throws -> [CGRect]
    {
        let size = data.count / 3
        return try await Self.concurrent(components) { item -> CGRect? in
            let (left, right, indices, _) = item
            var top = [Float](), bottom = [Float]()
            top.reserveCapacity(indices.count); bottom.reserveCapacity(indices.count)
            for k in indices {
                let cy = Float(k / width) + 0.5
                top.append(cy - 8 * log1p(exp(data[size + k])))
                bottom.append(cy + 8 * log1p(exp(data[2 * size + k])))
            }
            let t = Self.median(&top), b = Self.median(&bottom), h = b - t, w = Double(right - left)
            guard h.isFinite, h > 0, w >= (narrowFields ? 0.18 : 0.4) * h else { return nil }
            let pad = h * 0.12
            let x0 = max(0, ((Double(left) - pad) * sx).rounded()), x1 = min(
                Double(image.width),
                ((Double(right) + pad) * sx).rounded()
            )
            // Keep descenders and decimal commas on large, short price lines.
            let dy = clear && h * sy >= 0.025 * Double(image.height) && w < 5 * h ? 0.08 * h : 0
            let y0 = max(0, ((t - dy) * sy).rounded()), y1 = min(Double(image.height), ((b + dy) * sy).rounded())
            return y1 > y0 && x1 > x0 ? CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0) : nil
        }.compactMap { $0 }
    }

    // Partition around the middle rank. For an even count the lower
    // middle sample is the largest value in the left partition.
    static func median(_ values: inout [Float]) -> Double {
        let middle = values.count / 2
        var low = 0, high = values.count - 1
        // Bound the worst case on patterned inputs.
        var budget = values.count * 4
        while low < high {
            budget -= high - low + 1
            if budget < 0 {
                values[low ... high].sort()
                break
            }
            let pivot = values[(low + high) / 2]
            var left = low, right = high
            while left <= right {
                while values[left] < pivot {
                    left += 1
                }
                while values[right] > pivot {
                    right -= 1
                }
                if left <= right {
                    values.swapAt(left, right)
                    left += 1
                    right -= 1
                }
            }
            if right >= middle { high = right }
            else if left <= middle { low = left }
            else { break }
        }
        let upper = values[middle]
        guard values.count.isMultiple(of: 2), let lower = values[..<middle].max() else { return Double(upper) }
        return Double(lower + upper) / 2
    }

    // A heading or an em dash can split a line into several detections.
    private func joined(_ boxes: [CGRect], _ image: CGImage) -> [CGRect] {
        var result = [CGRect]()
        for box in boxes.sorted(by: { $0.minX < $1.minX }) {
            let scale = box.height
            if let i = result.lastIndex(where: { left in
                let gap = box.minX - left.maxX
                let heading = scale > CGFloat(image.height) * 0.028
                return (heading || min(left.width, box.width) > scale * 2)
                    && abs(left.midY - box.midY) < 0.18 * scale && abs(left.height - scale) < 0.35 * scale
                    && gap >= -0.25 * scale && gap <= (heading ? 0.6 : 0.23) * scale
            }) {
                result[i] = result[i].union(box)
            } else { result.append(box) }
        }
        return result.sorted { $0.minY < $1.minY }
    }

    // A till row can contain a quantity, a label and a price separated by blank paper.
    private func fields(_ box: CGRect, _ page: [UInt8], _ stride: Int) -> [CGRect] {
        let w = Int(box.width), h = Int(box.height)
        guard w >= 2 * h, h >= 5 else { return [box] }
        let x = Int(box.minX), y = Int(box.minY)
        var ink = [UInt8](repeating: 255, count: w), paper: UInt8 = 0
        for j in y ..< y + h {
            for i in 0 ..< w {
                let v = page[j * stride + x + i]
                ink[i] = min(ink[i], v)
                paper = max(paper, v)
            }
        }
        let low = ink.min()!, limit = low + UInt8(Int(paper - low) * 55 / 100)
        var start = 0, last = 0, parts = [CGRect]()
        for i in 0 ..< w where ink[i] < limit {
            if i - last > h, last - start > h / 4, w - i > h / 4 {
                parts.append(CGRect(x: x + start, y: y, width: last + 2 - start, height: h))
                start = i - 1
            }
            last = i
        }
        parts.append(CGRect(x: x + start, y: y, width: w - start, height: h))
        return parts
    }

    struct Strip {
        let local: CGRect
        let transform: CGAffineTransform
        let pixels: [Float]
        let ink: CGRect
        let width: Int

        // A CTC step spans four columns. Refine each predicted space against
        // the adjacent paper, then undo the strip's four-pixel left margin.
        func words(_ text: String, spaces: [Int]) -> [(String, CGRect)] {
            let pitch = pixels.count / 32
            if spaces.isEmpty { return [(text, ink)] }
            func blank(_ x: Int) -> Bool {
                (0 ..< 32).allSatisfy { pixels[$0 * pitch + x] > 0.35 }
            }
            func position(_ x: Int) -> CGFloat {
                ink.minX + CGFloat(x - 4) * ink.width / CGFloat(width)
            }
            var start = 4
            var result: [(String, CGRect)] = []
            for (i, word) in text.components(separatedBy: " ").enumerated() {
                // Reserve room for narrow trailing glyphs even if the space
                // fires in the right padding or the glyph falls below threshold.
                let limit = width + 4 - 2 * (spaces.count - i)
                let center = i < spaces.count ? min(limit, max(start + 2, spaces[i])) : limit
                var end = center, next = center
                if i < spaces.count {
                    while end > start + 2, blank(end - 1) {
                        end -= 1
                    }
                    while next < limit, blank(next) {
                        next += 1
                    }
                }
                if !word.isEmpty {
                    let box = CGRect(x: position(start), y: ink.minY,
                                     width: position(end) - position(start), height: ink.height)
                    result.append((word, box))
                }
                start = next
            }
            return result
        }
    }

    // Contrast, tight ink bounds and bilinear sampling match the training coordinates.
    private static let thermalInk = (0 ... 255).map { UInt8((255 * pow(Double($0) / 255, 0.82)).rounded()) }

    private func crop(_ box: CGRect, _ page: [UInt8], _ stride: Int, printed: Bool = false) -> (Ink, CGRect)? {
        let pad = Int((box.height * 0.06).rounded())
        let l = max(0, Int(box.minX) - pad), r = min(stride, Int(box.maxX) + pad)
        let w = r - l, h = Int(box.height)
        var a = [UInt8]()
        a.reserveCapacity(w * h)
        for y in Int(box.minY) ..< Int(box.maxY) {
            a.append(contentsOf: page[(y * stride + l) ..< (y * stride + r)])
        }
        // A form rule at the edge can set the scale for every letter in a field.
        if printed, let paper = a.max(), let low = a.min(), paper - low > 24 {
            if h > 5, w > 2 * h {
                let limit = paper - (paper - low) / 3
                for i in 0 ..< max(2, h / 4) {
                    for j in [i, h - 1 - i] where a[j * w ..< j * w + w].count(where: { $0 < limit }) * 4 >= 3 * w {
                        for k in (2 * j < h ? 0 ..< (j + 1) * w : j * w ..< a.count) { a[k] = paper }
                    }
                }
            }
            if receipt && thermal {
                let span = Int(paper - low)
                for k in a.indices { a[k] = 255 - Self.thermalInk[255 * Int(paper - a[k]) / span] }
            }
        }
        let ink = Ink(a, width: w)
        let tight = ink.bounds.offsetBy(dx: CGFloat(l), dy: box.minY)
        let rule = tight.height <= CGFloat(max(3, page.count / stride / 250)) && tight.width > 65 * tight.height
        return rule || tight.isEmpty ? nil : (ink, tight)
    }

    struct Ink {
        let data: [UInt8]
        let pitch: Int
        let bounds: CGRect
        private let offset, w, h: Int

        static func levels(_ bytes: [UInt8], _ tail: Int) -> (Int, Int, Int) {
            var hist = [Int](repeating: 0, count: 256)
            for x in bytes {
                hist[Int(x)] += 1
            }
            for i in 1 ..< hist.count {
                hist[i] += hist[i - 1]
            }
            func quantile(_ p: Int) -> Int { hist.firstIndex { $0 * 100 >= p * bytes.count } ?? 255 }
            return (quantile(tail), quantile(50), quantile(100 - tail))
        }

        init(_ raw: [UInt8], width w: Int, bright: Bool? = nil, sign: Bool = false) {
            var a = raw
            let h = a.count / w
            var (lo, mid, hi) = Self.levels(a, sign ? 7 : 2)
            if hi - lo < 6 { lo = 0; hi = 255 }
            let dark: Bool
            if sign {
                // The top and bottom edges usually contain more background than lettering.
                let edge = (a.prefix(2 * w).reduce(0) { $0 + Int($1) } + a.suffix(2 * w).reduce(0) { $0 + Int($1) }) / (4 * w)
                dark = mid + 3 * edge < 2 * (lo + hi)
            } else { dark = bright ?? (hi - mid > 2 * (mid - lo)) }
            if dark { (lo, mid, hi) = (255 - hi, 255 - mid, 255 - lo) }
            let trim = bright == nil && !sign
            if trim && h > 32 { hi = min(hi, mid + max(2, (mid - lo) / 16)) }
            var x0 = w, y0 = h, x1 = 0, y1 = 0
            for i in a.indices {
                a[i] = UInt8(clamping: (hi - Int(dark ? 255 - a[i] : a[i])) * 255 / (hi - lo))
                if trim && a[i] > 85 {
                    x0 = min(x0, i % w); x1 = max(x1, i % w + 1)
                    y0 = min(y0, i / w); y1 = max(y1, i / w + 1)
                }
            }
            data = a
            pitch = w
            bounds = !trim ? CGRect(x: 0, y: 0, width: w, height: h) :
                x1 > x0 && y1 > y0 ? CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0) : .zero
            offset = Int(bounds.minY) * w + Int(bounds.minX)
            self.w = Int(bounds.width)
            self.h = Int(bounds.height)
        }

        // A tap outside the ink box has zero weight. Reuse each horizontal pair on all 32 rows.
        private typealias Pair = (Int, Int, Float, Float)
        private func blend(_ x: Double, _ n: Int, _ mirror: Bool) -> Pair {
            let i = Int(floor(x)), t = Float(x - Double(i))
            let a = mirror ? n - 1 - i : i, b = mirror ? a - 1 : a + 1
            let l = min(n - 1, max(0, a)), r = min(n - 1, max(0, b))
            return (l, r, a == l ? 1 - t : 0, b == r ? t : 0)
        }

        @inline(__always) private func pixel(_ x: Pair, _ y: Pair) -> Float {
            let (l, r, u, s) = x, (top, bottom, v, t) = y
            let a = offset + top * pitch, b = offset + bottom * pitch
            let p = Float(data[a + l]) * u + Float(data[a + r]) * s
            let q = Float(data[b + l]) * u + Float(data[b + r]) * s
            return v * p + t * q
        }

        func sample(_ x: Double, _ y: Double) -> Float {
            w > 0 && h > 0 ? pixel(blend(x, w, false), blend(y, h, false)) : 0
        }

        func fields(_ box: CGRect, _ frame: CGRect) -> [Strip] {
            [0.81, 0.74, 0.69].map { fit(local: box, frame: frame, transform: .identity, occupancy: $0) }
        }

        func fit(local: CGRect, frame: CGRect, transform: CGAffineTransform, flip: Int = 0, occupancy: Double = 0.86,
                 ratio: Double = 1, smooth: Bool = false) -> Strip {
            let scale = 32 * occupancy / bounds.height
            let width = min(4096, max(4, Int((scale * bounds.width * ratio).rounded())))
            let pitch = (width + 11) / 4 * 4
            var result = [Float](repeating: 1, count: 32 * pitch)
            let columns = (0 ..< pitch).map { i in
                blend((Double(i) - 3.5) * bounds.width / Double(width) - 0.5, w, flip & 1 != 0)
            }
            for j in 0 ..< 32 {
                let y = (Double(j) - 15.5) / scale + (bounds.height - 1) / 2
                let row = blend(y, h, flip & 2 != 0)
                if row.2 == 0 && row.3 == 0 { continue }
                for i in columns.indices {
                    result[j * pitch + i] = 1 - pixel(columns[i], row) / 127.5
                }
            }
            if smooth {
                // Suppress the pin grid on one alternate view.
                var a = result
                for i in 1 ..< result.count - 1 {
                    a[i] += 0.25 * (result[i - 1] + result[i + 1] - 2 * result[i])
                }
                for i in pitch ..< result.count - pitch {
                    result[i] = a[i] + 0.25 * (a[i - pitch] + a[i + pitch] - 2 * a[i])
                }
            }
            return Strip(local: local, transform: transform, pixels: result, ink: frame, width: width)
        }
    }

    func best(_ groups: [[Strip]], threshold: Float, signs: Bool = false) async throws -> [Line] {
        let options = try await read(groups.flatMap { $0 }, signs: signs)
        var index = 0
        return groups.compactMap { group in
            defer { index += group.count }
            let lines = options[index ..< index + group.count].compactMap { $0 }.filter {
                $0.confidence >= threshold && $0.text.lazy.filter { $0.isLetter || $0.isNumber }.prefix(3).count == 3
            }
            let votes = lines.reduce(into: [String: Float]()) { $0[$1.text, default: 0] += 1 }
            func score(_ line: Line) -> Float {
                let copies = votes[line.text, default: 0]
                guard signs && !field else { return line.confidence + 0.014 * copies }
                return line.confidence + 0.021 * copies + 0.0025 * Float(min(10, line.text.count))
            }
            guard let best = lines.max(by: { score($0) < score($1) }) else { return nil }
            if wideScene, best.confidence < 0.737, votes[best.text] == 1 { return nil }
            return best
        }
    }

    func read(_ crops: [Strip], plate: Bool = false, signs: Bool = false, glyph: Bool = false, printed: Bool = false) async throws -> [Line?] {
        let ids = crops.indices.sorted { crops[$0].pixels.count < crops[$1].pixels.count }
        let classes = alphabet.count + 1
        func width(_ i: Int) -> Int { crops[ids[i]].pixels.count / 32 }
        var batches = [(ArraySlice<Int>, Int)]()
        for start in stride(from: 0, to: ids.count, by: 16) {
            let end = min(start + 16, ids.count), pitch = width(end - 1)
            // Split only when the padding saved pays for another call. Keep three frames
            // of right context for the reader's seven-column temporal convolutions.
            var saved = 512, cut = start
            for i in start + 1 ..< end {
                let gain = (pitch - width(i - 1) - 12) * (i - start)
                if gain > saved { saved = gain; cut = i }
            }
            if cut > start { batches.append((ids[start ..< cut], width(cut - 1) + 12)) }
            batches.append((ids[cut ..< end], pitch))
        }
        let short = signs && wideScene ? shortReader : nil
        // Calibrate gaps between strokes and words. All printed glyphs compete on the same scale.
        let blank: Float = signs && wideScene && visualSigns ? 0.61 : 0
        let measure = signs && wideScene && glyphScores
        let space = measure || (printed && receipt && thermal) ? alphabet.firstIndex(of: " ").map { $0 + 1 } : nil
        let results = try await Self.concurrent(batches, limit: short == nil ? 4 : 6) { [self] batch, width in
            // Reuse compiled camera shapes while keeping each strip's true CTC length.
            let pitch = short != nil && splitSigns ? (width + 15) / 16 * 16 : width
            let lengths = batch.map { Int32(crops[$0].pixels.count / 128) }
            let images = try MLMultiArray(shape: [batch.count, 1, 32, pitch].map(NSNumber.init(value:)), dataType: .float32)
            try images.withUnsafeMutableBytes { raw, strides in
                guard strides[3] == 1 else { throw Failure.model }
                let dst = raw.bindMemory(to: Float.self)
                for (j, id) in batch.enumerated() {
                    let crop = crops[id].pixels, w = crop.count / 32
                    for y in 0 ..< 32 {
                        let start = j * strides[0] + y * strides[2]
                        _ = dst[start ..< start + w].update(from: crop[y * w ..< (y + 1) * w])
                        for x in w ..< pitch { dst[start + x] = 1 }
                    }
                }
            }
            var input = try ["images": images, "lengths": tensor(lengths, [batch.count])]
            if short == nil, scenes {
                let key: Float = glyph && hasKeys ? (crops.count == 1 ? -0.7 : -0.62) : 0
                let ink: Float = printed ? (receipt ? 0.6 : 0.48) : receipt ? 1 : 0
                let sign: Float = signs ? (wideScene ? 3.55 : 4) : field && !plate ? 1 : 0
                input["profile"] = try tensor([ink, sign, plate ? 1 : key], [3])
            } else if short == nil, hasProfile {
                input["profile"] = try tensor([Float(receipt ? 1 : 0)], [1])
            }
            let output = try await outputs(short ?? reader, input, ["logp"])[0]
            guard output.count == pitch / 4 * batch.count * classes else { throw Failure.model }
            return values(output) { logits in
                batch.enumerated().compactMap { j, id -> (Int, Line)? in
                    let strip = crops[id]
                    var last = 0, text = "", confidence: Float = 0, spaces = [Int]()
                    var letters = [Float](), uncertainty: Float = 0, weak = false
                    for t in 0 ..< Int(lengths[j]) {
                        let base = (t * batch.count + j) * classes
                        // A blank above 90% cannot lose to another class.
                        if logits[base] > -0.1 { last = 0; continue }
                        var winner: vDSP_Length = 0, value: Float = 0
                        vDSP_maxvi(logits.baseAddress! + base + 1, 1, &value, &winner, vDSP_Length(classes - 1))
                        var k = Int(winner) + 1
                        if let space, logits[base + space] + 0.8 > max(logits[base + k], logits[base] - blank) {
                            k = space
                        } else if logits[base] - blank >= logits[base + k] { k = 0 }
                        if measure { uncertainty += max(-0.9, logits[base + k]) }
                        if k > 0, k != last {
                            text.append(alphabet[k - 1])
                            if alphabet[k - 1] == " " { spaces.append(4 * t + 2) }
                            let p = exp(logits[base + k])
                            confidence += p
                            if p < 0.90 && alphabet[k - 1].isNumber { weak = true }
                            if measure {
                                uncertainty -= max(-5, logits[base + k])
                                if alphabet[k - 1] != " " { letters.append(p) }
                            }
                        }
                        last = k
                    }
                    guard !text.isEmpty else { return nil }
                    let n = Float(text.count)
                    return (id, Line(local: strip.local, transform: strip.transform, confidence: confidence / n,
                                     text: text, words: strip.words(text, spaces: spaces),
                                     letters: letters, uncertainty: uncertainty / n, weakDigit: weak))
                }
            }
        }
        var lines = [Line?](repeating: nil, count: crops.count)
        for (id, line) in results.joined() {
            lines[id] = line
        }
        return lines
    }

    private static func clusters<T>(_ items: [T], _ tolerance: CGFloat, _ axis: (T) -> CGFloat) -> [[T]] {
        var rows = [[T]]()
        for item in items.sorted(by: { axis($0) < axis($1) }) {
            if let first = rows.last?.first, axis(item) - axis(first) <= tolerance {
                rows[rows.count - 1].append(item)
            } else { rows.append([item]) }
        }
        return rows
    }

    // Long, aligned paragraphs can share baselines across a narrow gutter.
    // Split crossings before recognition, leaving irregular blocks and tables to layout.
    static func columns(_ boxes: [CGRect], height: Int) -> [CGRect]? {
        guard boxes.count >= 32 else { return nil }
        var heights = boxes.map { Float($0.height) }
        let h = median(&heights)
        let body = boxes.filter { $0.width > 4 * h && (0.55 * h ... 1.6 * h).contains($0.height) }
        let groups = clusters(body, h, \.minX).filter { $0.count >= 10 && 22 * $0.count >= boxes.count }
        guard groups.count >= 2, groups.reduce(0, { $0 + $1.count }) >= Int(Double(boxes.count) * 0.87) else { return nil }
        let starts = groups.map { $0[$0.count / 2].minX }
        let pitch = zip(starts.dropFirst(), starts).map { $0 - $1 }
        guard pitch.min()! > 5 * h, pitch.max()! <= 1.25 * pitch.min()! else { return nil }
        // Exclude isolated page headers and footers aligned with the body.
        let ys = groups.map { $0.map(\.midY).sorted() }
        let first = ys.map { $0[1] - h * 1.85 }
        let last = ys.map { $0[$0.count - 2] + h * 1.85 }
        guard last.min()! - first.max()! >= Double(height) * 0.42 else { return nil }
        let top = first.min()!, bottom = last.max()!
        var parts = [[CGRect]](repeating: [], count: starts.count + 2)
        for b in boxes {
            if b.midY < top { parts[0].append(b); continue }
            if b.midY > bottom { parts[starts.count + 1].append(b); continue }
            var i = starts.lastIndex { $0 - h <= b.minX } ?? 0
            var l = b.minX
            while i + 1 < starts.count, starts[i + 1] + 2 * h < b.maxX {
                guard b.height <= h * 1.65 else { return nil }
                let x = starts[i + 1]
                parts[i + 1].append(CGRect(x: l, y: b.minY, width: (x - 0.65 * h).rounded() - l, height: b.height))
                l = x
                i += 1
            }
            parts[i + 1].append(CGRect(x: l, y: b.minY, width: b.maxX - l, height: b.height))
        }
        guard parts.reduce(0, { $0 + $1.count }) <= 1500 else { return nil }
        return parts.flatMap { clusters($0, 0.5 * h, \.midY) }.flatMap { $0.sorted { $0.minX < $1.minX } }
    }

    private func order(_ lines: [Line], _ size: CGSize, columns: Bool) async throws -> [Line] {
        guard !lines.isEmpty else { return [] }
        if receipt {
            var heights = lines.map { Float($0.box.height) }
            return Self.clusters(lines, 0.65 * Self.median(&heights), \.box.maxY)
                .flatMap { $0.sorted { $0.box.minX < $1.box.minX } }
        }
        // Once column order is known, only classify the margins with a sample of body context.
        let sample = columns ? lines.indices.filter {
            $0 < 8 || $0 >= lines.count - 8 || $0.isMultiple(of: max(1, lines.count / 24))
        } : Array(lines.indices)
        let n = sample.count
        let features = sample.map { i -> [Float] in
            let line = lines[i]
            var b = line.box
            if !line.transform.isIdentity, b.height > b.width { b.origin.y = b.maxY - b.width; b.size.height = b.width }
            let t = line.text, count = Float(t.count)
            return [
                Float(b.minX / size.width),
                Float(b.minY / size.height),
                Float(b.maxX / size.width),
                Float(b.maxY / size.height),
                count / 40,
                Float(t.filter(\.isNumber).count) / count,
                Float(t.filter(\.isUppercase).count) / count,
                Float(min(10, t.filter { $0 == " " }.count)) * 0.2,
                t.hasSuffix("-") ? 1 : 0,
                t.first?.isLowercase == true ? 1 : 0,
            ]
        }
        // Interleave groups to bound the quadratic intermediate tensors.
        let groups = max(2, (n + 127) / 128)
        var votes = [Float](repeating: 0, count: n * roles.count), cost = [Float](repeating: 0, count: n * n)
        for i in 0 ..< (groups - 1) {
            for j in (i + 1) ..< groups {
                try Task.checkCancellation()
                let ids = features.indices.filter { $0 % groups == i || $0 % groups == j }
                let x = try tensor(ids.flatMap { features[$0] }, [ids.count, 10])
                let output = try await predict(layout, ["lines": x], ["roles", "scores"])
                guard output[0].count == ids.count * roles.count,
                      output[1].count == ids.count * ids.count else { throw Failure.model }
                for (a, row) in ids.enumerated() {
                    for k in roles.indices {
                        votes[row * roles.count + k] += output[0][a * roles.count + k]
                    }
                    for (b, col) in ids.enumerated() {
                        let repeats = row % groups == col % groups ? groups - 1 : 1
                        cost[row * n + col] += output[1][a * ids.count + b] / Float(repeats)
                    }
                }
            }
        }
        var labelled = lines, cells = 0
        for (k, i) in sample.enumerated() {
            let role = roles[roles.indices.max { votes[k * roles.count + $0] < votes[k * roles.count + $1] }!]
            if role == "cell" { cells += 1 }
            if !columns || i < 8 || i >= lines.count - 8 { labelled[i].role = role }
        }
        // A regular grid of text cells can have the same margins as prose.
        if columns, cells * 2 >= n { return try await order(lines, size, columns: false) }
        return columns ? labelled : ranked(labelled, &cost)
    }

    func ranked(_ lines: [Line], _ cost: inout [Float]) -> [Line] {
        let n = lines.count
        var remaining = [Float](repeating: 0, count: n)
        for i in cost.indices {
            let v = min(0, cost[i])
            cost[i] = -v * v; remaining[i / n] += cost[i]
        }
        return lines.indices.map { _ in
            let k = remaining.indices.max { remaining[$0] < remaining[$1] }!
            for i in lines.indices {
                remaining[i] -= cost[i * n + k]
            }
            remaining[k] = -.infinity
            return lines[k]
        }
    }

    private func upright(_ boxes: [CGRect], _ page: [UInt8], _ width: Int) async throws -> [Line] {
        let height = page.count / width
        let printed = finePrint && !field && (receipt || corrected || (width < height && height <= 1152 && boxes.count >= 8))
        let scale = field || (uprightOnly && !receipt && height > 1152 && !corrected) ? 0.81 : 0.86
        let inverted = receipt || uprightOnly ? try await upsideDown(boxes, page, width) : false
        let retry = printed && !live
        let strips = try await Self.concurrent(boxes) { box -> (Strip, Ink?) in
            guard let (ink, tight) = crop(box, page, width, printed: printed) else {
                return (Strip(local: box, transform: .identity, pixels: [Float](repeating: 1, count: 384), ink: box, width: 4), nil)
            }
            let turn = inverted ? CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: 2 * box.midX, ty: 2 * box.midY) : .identity
            let strip = ink.fit(local: box, frame: tight.applying(turn), transform: turn, flip: inverted ? 3 : 0, occupancy: scale)
            return (strip, retry ? ink : nil)
        }
        let crops = strips.map { $0.0 }
        var lines = try await read(crops, printed: printed)
        if retry {
            let ids = lines.indices.filter { i in
                guard let line = lines[i] else { return false }
                return line.confidence > 0.44 && line.confidence < (receipt ? 0.92 : 0.945)
            }
            if (1 ... 160).contains(ids.count), ids.reduce(0, { $0 + crops[$1].width }) <= 17000 {
                let more = try await Self.concurrent(ids) { i -> [Strip] in
                    let c = crops[i], box = c.local, flip = inverted ? 3 : 0
                    guard let ink = strips[i].1 else { return [c] }
                    func fit(_ scale: Double, _ ratio: Double) -> Strip {
                        ink.fit(local: box, frame: c.ink, transform: c.transform, flip: flip,
                                occupancy: scale, ratio: ratio, smooth: receipt && ratio > 1)
                    }
                    if receipt {
                        return thermal && !corrected ? [fit(0.79, 0.99), fit(0.86, 1.20)] : [fit(0.82, 1.15)]
                    }
                    // A nearby rule or the tail of an adjacent line can shrink the type in a short field.
                    let first = fit(0.79, 0.99)
                    guard !corrected, box.height > 4,
                          let (cut, b) = crop(box.insetBy(dx: 0, dy: box.height > 17 ? 2 : 1), page, width, printed: true)
                    else { return [first] }
                    let alt = cut.fit(local: box, frame: b.applying(c.transform), transform: c.transform, flip: flip, occupancy: 0.79)
                    return first.pixels == alt.pixels ? [first] : [first, alt]
                }
                let extra = try await read(more.flatMap { $0 }, printed: true)
                var cursor = 0
                for (j, i) in ids.enumerated() {
                    let end = cursor + more[j].count
                    let group = ([lines[i]] + extra[cursor ..< end]).compactMap { $0 }
                    cursor = end
                    guard let prior = lines[i] else { continue }
                    func rank(_ line: Line) -> Float {
                        let votes = group.count { $0.text == line.text }
                        return line.confidence + 0.043 * Float(votes) + (line.text == prior.text ? 0.009 : 0)
                    }
                    guard var pick = group.max(by: { rank($0) < rank($1) }), pick.confidence >= 0.74,
                          pick.text != prior.text || prior.confidence < 0.7 else { continue }
                    pick.revised = true
                    lines[i] = pick
                }
            }
        }
        return lines.compactMap { $0 }.filter { $0.confidence >= 0.7 }
    }

    private func transcribe(_ image: CGImage, _ page: [UInt8], _ boxes: [CGRect], _ regions: [Region]) async throws
        -> ([Line], [Line], Bool, Bool)
    {
        let merged = joined(boxes, image)
        let columns = receipt ? nil : Self.columns(merged, height: image.height)
        let split = narrowFields ? merged.flatMap { fields($0, page, image.width) } : columns ?? merged
        let initial = split.count <= 1500 ? split : merged
        // A single slanted proposal need not stall the upright reader. Recheck the box count after selection.
        let overlap = receipt || initial.count >= 48
        async let direct = overlap ? upright(initial, page, image.width) : []
        var normal = initial
        let mixed: Bool
        var extras: [Line]
        (extras, mixed) = try await select(&normal, regions, page, image.width)
        guard normal.count + extras.count <= 1500 else { throw Failure.dense }
        let lines = try await (overlap && initial.count == normal.count ? direct : upright(normal, page, image.width))
        return (lines, extras, mixed, columns != nil)
    }

    // Code regions matter only when filtering the finished lines. Keep their retry off the reading path.
    private func arrange(_ text: ([Line], [Line], Bool, Bool), _ image: CGImage, _ codes: [Barcode]) async throws -> [Line] {
        var (lines, extras, mixed, columns) = text
        let size = CGSize(width: image.width, height: image.height)
        for code in codes {
            lines.removeAll(where: code.covers)
            extras.removeAll(where: code.covers)
        }
        if mixed {
            let reliable = lines.filter { $0.confidence >= 0.92 && $0.text.filter { $0.isLetter || $0.isNumber }.count >= 2 }
            return scene(extras + reliable, size)
        }
        if lines.isEmpty { return scene(extras, size) }
        let extent = lines.reduce(CGRect.null) { $0.union($1.box) }
        var margin = [Line]()
        for line in extras {
            if abs(line.transform.a) > abs(line.transform.b) || (extent.minX ... extent.maxX).contains(line.box.midX) {
                lines.append(line)
            } else { margin.append(line) }
        }
        var ordered = try await order(lines, size, columns: columns && extras.isEmpty)
        if (receipt || uprightOnly), lines.allSatisfy({ $0.transform.a == -1 }) { ordered.reverse() }
        return ordered + margin
    }
}
