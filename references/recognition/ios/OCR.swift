// SPDX-License-Identifier: Apache-2.0
import CoreGraphics
import CoreML
import Foundation

struct OCR {
    struct Line {
        let box: CGRect
        let text: String
        let words: [(text: String, box: CGRect)]
        var role = ""
    }

    private struct Metadata: Decodable {
        let alphabet: String
        let roles: [String]
    }

    enum Failure: LocalizedError {
        case model, image, dense
        var errorDescription: String? {
            switch self {
            case .model: "Check that the three Core ML models and ocr.json are in the app."
            case .image: "Couldn’t open this page. Try another image."
            case .dense: "This page is too dense. Try a smaller section."
            }
        }
    }

    private let detector, reader, layout: MLModel
    private let alphabet: [Character]
    private let roles: [String]

    init(directory: URL, units: MLComputeUnits = .all) throws {
        func load(_ name: String, _ devices: MLComputeUnits) throws -> MLModel {
            let config = MLModelConfiguration()
            config.computeUnits = devices
            return try MLModel(
                contentsOf: directory.appendingPathComponent(name + ".mlmodelc"),
                configuration: config
            )
        }
        let info = try JSONDecoder().decode(
            Metadata.self,
            from: Data(contentsOf: directory.appendingPathComponent("ocr.json"))
        )
        guard !info.alphabet.isEmpty, !info.roles.isEmpty else { throw Failure.model }
        alphabet = Array(info.alphabet)
        roles = info.roles
        detector = try load("detector", units)
        reader = try load("reader", units)
        layout = try load("layout", .cpuOnly)
    }

    private func tensor<T: MLShapedArrayScalar>(_ data: [T], _ shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map(NSNumber.init(value:)), dataType: T.multiArrayDataType)
        data.withUnsafeBytes { source in
            array.withUnsafeMutableBytes { destination, _ in destination.copyMemory(from: source) }
        }
        return array
    }

    private func predict(_ model: MLModel, _ inputs: [String: MLMultiArray],
                         _ names: String...) throws -> [[Float]]
    {
        try autoreleasepool {
            let result = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
            return try names.map { name in
                guard let array = result.featureValue(for: name)?.multiArrayValue else { throw Failure.model }
                // Core ML can align rows. Fall back to the strided view for non-contiguous results.
                var count = 1
                for (extent, stride) in zip(array.shape, array.strides).reversed() {
                    if extent.intValue > 1,
                       stride.intValue != count { return MLShapedArray<Float>(converting: array).scalars }
                    count *= extent.intValue
                }
                guard array.dataType == .float32 else { throw Failure.model }
                return array.withUnsafeBytes { Array($0.bindMemory(to: Float.self).prefix(count)) }
            }
        }
    }

    private func pixels(_ image: CGImage, width: Int, height: Int) throws -> [UInt8] {
        var plane = [UInt8](repeating: 255, count: width * height)
        try plane.withUnsafeMutableBytes { bytes in
            guard let context = CGContext(data: bytes.baseAddress, width: width, height: height,
                                          bitsPerComponent: 8, bytesPerRow: width,
                                          space: CGColorSpaceCreateDeviceGray(),
                                          bitmapInfo: CGImageAlphaInfo.none.rawValue)
            else { throw Failure.image }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        return plane
    }

    // Find the angle that concentrates horizontal edges on the fewest rows.
    func straighten(_ image: CGImage) throws -> CGImage {
        let w = 48, h = 768
        let a = try pixels(image, width: w, height: h)
        let ratio = Double(image.width) * Double(h) / Double(image.height * w)
        func score(_ k: Int) -> Double {
            let slope = Double(k) * Double.pi / 1440 * ratio
            let offsets = (0 ..< w).map { Int((slope * Double($0 - w / 2)).rounded()) }
            var energy = 0.0
            for y in 40 ..< h - 40 {
                var left = 0, right = 0
                for x in 2 ..< w - 2 {
                    let r = y + offsets[x]
                    if r < 1 || r >= h - 1 { continue }
                    let edge = abs(Int(a[(r - 1) * w + x]) - Int(a[(r + 1) * w + x]))
                    if x < w / 2 { left += edge } else { right += edge }
                }
                energy += Double(left * left + right * right)
            }
            return energy
        }
        let base = score(0)
        var best = base, angle = 0
        for k in -24 ... 24 {
            let value = score(k)
            if value > best { best = value; angle = k }
        }
        guard best > base * 1.015 else { return image }
        let width = image.width, height = image.height
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: 0
        ) else { throw Failure.image }
        let rect = CGRect(x: 0, y: 0, width: width, height: height)
        ctx.setFillColor(gray: 1, alpha: 1); ctx.fill(rect)
        ctx.translateBy(x: rect.midX, y: rect.midY)
        ctx.rotate(by: CGFloat(angle) * .pi / 1440)
        ctx.interpolationQuality = .high
        ctx.draw(image, in: rect.offsetBy(dx: -rect.midX, dy: -rect.midY))
        return ctx.makeImage() ?? image
    }

    private func detect(_ image: CGImage) throws -> [CGRect] {
        let scale = 1536.0 / Double(max(image.width, image.height))
        let w = max(1, Int((Double(image.width) * scale).rounded()))
        let h = max(1, Int((Double(image.height) * scale).rounded()))
        let width = (w + 7) / 8 * 8, height = (h + 7) / 8 * 8
        let gray = try pixels(image, width: w, height: h)
        let size = width * height
        var input = [Float](repeating: 0, count: size)
        for y in 0 ..< h {
            for x in 0 ..< w {
                input[y * width + x] = 1 - Float(gray[y * w + x]) / 255
            }
        }
        // Read overlapping bands. Discard the halo so seams never split components.
        var map = [Float](repeating: 0, count: 3 * size)
        let step = 384
        for start in stride(from: 0, to: height, by: step) {
            try Task.checkCancellation()
            let end = min(start + step, height)
            let first = max(0, start - 48), last = min(height, end + 48)
            try autoreleasepool {
                let images = try tensor(
                    Array(input[first * width ..< last * width]),
                    [1, 1, last - first, width]
                )
                let output = try predict(detector, ["images": images], "regions")[0]
                guard output.count == 3 * width * (last - first) else { throw Failure.model }
                for c in 0 ..< 3 {
                    let i = width * (c * height + start), j = width * (c * (last - first) + start - first),
                        count = (end - start) * width
                    map.replaceSubrange(i ..< i + count, with: output[j ..< j + count])
                }
            }
        }
        let sx = Double(image.width) / Double(w), sy = Double(image.height) / Double(h)
        var boxes: [CGRect] = []
        // Eight-connected center strips vote for the upper and lower edges.
        for start in 0 ..< size where map[start] >= -1.1 && start % width < w && start / width < h {
            var pending = [start], strong = map[start] >= 2.2
            map[start] = -.infinity
            var left = w, right = 0, top = [Float](), bottom = [Float]()
            while let i = pending.popLast() {
                let x = i % width, y = i / width
                left = min(left, x); right = max(right, x + 1)
                top.append(Float(y) + 0.5 - 8 * log1p(exp(map[size + i])))
                bottom.append(Float(y) + 0.5 + 8 * log1p(exp(map[2 * size + i])))
                for row in max(0, y - 1) ... min(h - 1, y + 1) {
                    for col in max(0, x - 1) ... min(w - 1, x + 1) {
                        let j = row * width + col
                        if map[j] >= -1.1 {
                            strong = strong || map[j] >= 2.2
                            map[j] = -.infinity
                            pending.append(j)
                        }
                    }
                }
            }
            guard strong, top.count >= 9 else { continue }
            func median(_ a: [Float]) -> Double {
                let sorted = a.sorted()
                return Double(sorted[(a.count - 1) / 2] + sorted[a.count / 2]) / 2
            }
            let t = median(top), b = median(bottom), pad = (b - t) * 0.12
            guard t.isFinite, b.isFinite, b > t, Double(right - left) >= 0.4 * (b - t) else { continue }
            let x0 = max(0, ((Double(left) - pad) * sx).rounded()), x1 = min(
                Double(image.width),
                ((Double(right) + pad) * sx).rounded()
            )
            let y0 = max(0, (t * sy).rounded()), y1 = min(Double(image.height), (b * sy).rounded())
            if y1 > y0, x1 > x0 { boxes.append(CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)) }
        }
        return boxes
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

    private struct Strip {
        let pixels: [Float]
        let ink: CGRect
        let width: Int

        // A CTC step spans four columns. Refine each predicted space against
        // the adjacent paper, then undo the strip's four-pixel left margin.
        func words(_ text: String, spaces: [Int]) -> [(String, CGRect)] {
            let pitch = pixels.count / 32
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
    private func strip(_ box: CGRect, _ page: [UInt8], _ stride: Int) -> Strip {
        let pad = Int((box.height * 0.06).rounded())
        let l = max(0, Int(box.minX) - pad), r = min(stride, Int(box.maxX) + pad)
        let w = r - l, h = Int(box.height)
        var a = [UInt8](), hist = [Int](repeating: 0, count: 256)
        for y in Int(box.minY) ..< Int(box.maxY) {
            for x in l ..< r {
                let v = page[y * stride + x]
                a.append(v); hist[Int(v)] += 1
            }
        }
        for i in 1 ..< 256 {
            hist[i] += hist[i - 1]
        }
        func quantile(_ p: Int) -> Int { hist.firstIndex { $0 * 100 >= p * a.count } ?? 255 }
        var lo = quantile(2), mid = quantile(50), hi = quantile(98)
        if hi - lo < 6 { lo = 0; hi = 255 }
        let dark = hi - mid > 2 * (mid - lo)
        if dark { (lo, mid, hi) = (255 - hi, 255 - mid, 255 - lo) }
        if h > 32 { hi = min(hi, mid + max(2, (mid - lo) / 16)) }
        var x0 = w, y0 = h, x1 = 0, y1 = 0
        for i in a.indices {
            a[i] = UInt8(clamping: (hi - Int(dark ? 255 - a[i] : a[i])) * 255 / (hi - lo))
            if a[i] > 85 {
                x0 = min(x0, i % w); x1 = max(x1, i % w + 1)
                y0 = min(y0, i / w); y1 = max(y1, i / w + 1)
            }
        }
        // Ignore thin horizontal rules before stretching them into line images.
        let rule = y1 - y0 <= max(3, page.count / stride / 250) && x1 - x0 > 65 * (y1 - y0)
        guard x1 > x0, !rule else {
            return Strip(pixels: [Float](repeating: 1, count: 32 * 12), ink: box, width: 4)
        }
        let scale = 32 * 0.86 / Double(y1 - y0)
        let width = min(4096, max(4, Int((scale * Double(x1 - x0)).rounded())))
        let pitch = (width + 11) / 4 * 4
        var result = [Float](repeating: 1, count: 32 * pitch)
        func pixel(_ x: Int, _ y: Int) -> Float {
            x >= x0 && x < x1 && y >= y0 && y < y1 ? Float(a[y * w + x]) : 0
        }
        for j in 0 ..< 32 {
            let fy = (Double(j) - 15.5) / scale + Double(y0 + y1 - 1) / 2
            let y = Int(floor(fy)), v = Float(fy - Double(y))
            for i in 0 ..< pitch {
                let fx = (Double(i) - 3.5) * Double(x1 - x0) / Double(width) + Double(x0) - 0.5
                let x = Int(floor(fx)), u = Float(fx - Double(x))
                let upper = pixel(x, y) * (1 - u) + pixel(x + 1, y) * u
                let lower = pixel(x, y + 1) * (1 - u) + pixel(x + 1, y + 1) * u
                result[j * pitch + i] = 1 - ((1 - v) * upper + v * lower) / 127.5
            }
        }
        let ink = CGRect(x: l + x0, y: Int(box.minY) + y0, width: x1 - x0, height: y1 - y0)
        return Strip(pixels: result, ink: ink, width: width)
    }

    private func read(_ boxes: [CGRect], _ page: [UInt8], _ width: Int) throws -> [Line] {
        let crops = boxes.map { strip($0, page, width) }
        let ids = boxes.indices.sorted { crops[$0].pixels.count < crops[$1].pixels.count }
        var lines = [Line?](repeating: nil, count: boxes.count)
        let classes = alphabet.count + 1
        for i in stride(from: 0, to: ids.count, by: 16) {
            try Task.checkCancellation()
            let batch = ids[i ..< min(i + 16, ids.count)]
            let pitch = crops[batch.last!].pixels.count / 32
            let lengths = batch.map { Int32(crops[$0].pixels.count / 128) }
            var buffer = [Float](repeating: 1, count: batch.count * 32 * pitch)
            for (j, id) in batch.enumerated() {
                let crop = crops[id].pixels, w = crop.count / 32
                for y in 0 ..< 32 {
                    let start = (j * 32 + y) * pitch
                    buffer.replaceSubrange(start ..< start + w, with: crop[y * w ..< (y + 1) * w])
                }
            }
            let logits = try predict(reader, [
                "images": tensor(buffer, [batch.count, 1, 32, pitch]),
                "lengths": tensor(lengths, [batch.count]),
            ], "logp")[0]
            guard logits.count == pitch / 4 * batch.count * classes else { throw Failure.model }
            for (j, id) in batch.enumerated() {
                var last = 0, text = "", confidence: Float = 0, spaces = [Int]()
                for t in 0 ..< Int(lengths[j]) {
                    let base = (t * batch.count + j) * classes
                    var k = 0
                    for c in 1 ..< classes where logits[base + c] > logits[base + k] {
                        k = c
                    }
                    if k > 0, k != last {
                        text.append(alphabet[k - 1])
                        if alphabet[k - 1] == " " { spaces.append(4 * t + 2) }
                        confidence += exp(logits[base + k])
                    }
                    last = k
                }
                if !text.isEmpty, confidence >= 0.7 * Float(text.count) {
                    lines[id] = Line(box: boxes[id], text: text, words: crops[id].words(text, spaces: spaces))
                }
            }
        }
        return lines.compactMap { $0 }
    }

    private func order(_ lines: [Line], _ size: CGSize) throws -> [Line] {
        let n = lines.count
        guard n > 0 else { return [] }
        let features = lines.map { line -> [Float] in
            let b = line.box, t = line.text, count = Float(t.count)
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
                let ids = lines.indices.filter { $0 % groups == i || $0 % groups == j }
                let x = try tensor(ids.flatMap { features[$0] }, [ids.count, 10])
                let output = try predict(layout, ["lines": x], "roles", "scores")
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
            var line = lines[k]
            line
                .role =
                roles[roles.indices.max { votes[k * roles.count + $0] < votes[k * roles.count + $1] }!]
            return line
        }
    }

    func recognize(_ image: CGImage) throws -> [Line] {
        let boxes = try detect(image)
        guard boxes.count <= 1500 else { throw Failure.dense }
        let page = try pixels(image, width: image.width, height: image.height)
        let lines = try read(joined(boxes, image), page, image.width)
        return try order(lines, CGSize(width: image.width, height: image.height))
    }
}
