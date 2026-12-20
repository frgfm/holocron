// SPDX-License-Identifier: Apache-2.0
import CoreGraphics
import Foundation
import simd

extension OCR {
    typealias Vec = SIMD2<Double>

    // Half-axes run along and across the ink. Their signs carry reflection
    // and reading direction all the way through to word selection.
    struct Region {
        let center, x, y: Vec
        var width: Double { 2 * length(x) }
        var height: Double { 2 * length(y) }
        var axis: Vec { normalize(x) }
        var down: Vec { normalize(y) }
        var origin: Vec { center - x - y }

        func sample(_ page: [UInt8], _ stride: Int) -> (data: [UInt8], width: Int) {
            let w = max(1, Int(width.rounded())), h = max(1, Int(height.rounded()))
            let dx = x * (2 / Double(w)), dy = y * (2 / Double(h))
            let start = origin + (dx + dy - 1) * 0.5
            let rows = page.count / stride
            func pixel(_ i: Int, _ j: Int) -> Double {
                i >= 0 && i < stride && j >= 0 && j < rows ? Double(page[j * stride + i]) : 255
            }
            var data = [UInt8](repeating: 255, count: w * h)
            for j in 0 ..< h {
                var p = start + dy * Double(j)
                for i in 0 ..< w {
                    let ix = Int(floor(p.x)), iy = Int(floor(p.y))
                    let u = p.x - Double(ix), v = p.y - Double(iy)
                    let a = pixel(ix, iy) * (1 - u) + pixel(ix + 1, iy) * u
                    let b = pixel(ix, iy + 1) * (1 - u) + pixel(ix + 1, iy + 1) * u
                    data[j * w + i] = UInt8(clamping: Int((a * (1 - v) + b * v).rounded()))
                    p += dx
                }
            }
            return (data, w)
        }

        func crop(_ page: [UInt8], _ stride: Int, extend: Bool = true) -> Candidate? {
            let (raw, w) = sample(page, stride)
            let h = raw.count / w, ink = Ink(raw, width: w)
            let b = ink.bounds
            guard !b.isEmpty else { return nil }
            if extend, min(b.minY, Double(h) - b.maxY) <= 1, min(w, h) >= 7 {
                let expanded = Region(center: center, x: x, y: 1.4 * y)
                if let wider = expanded.crop(page, stride, extend: false), wider.ink.bounds.height <= 1.25 * Double(h) {
                    return wider
                }
            }
            let dx = x * (2 / Double(w)), dy = y * (2 / Double(h))
            let c = origin + dx * Double(b.midX) + dy * Double(b.midY)
            let inner = Region(center: c, x: dx * (b.width / 2), y: dy * (b.height / 2))
            return Candidate(ink: ink, region: inner)
        }
    }

    func angled(_ components: [Component], data: [Float], stride: Int, scale: Vec) async throws -> [Region] {
        let area = data.count / 4
        return try await Self.concurrent(components) { component -> Region? in
            func point(_ i: Int) -> Vec { Vec(Double(2 * (i % stride) + 1), Double(2 * (i / stride) + 1)) }
            let ids = component.pixels, n = Double(ids.count)
            var heights = ids.map { data[area + $0] }
            let h = 16 * exp(min(3, max(-3, Self.median(&heights))))
            let center = ids.reduce(Vec.zero) { $0 + point($1) } / n
            var squares = Vec.zero, cross = 0.0
            for i in ids {
                let d = point(i) - center
                squares += d * d; cross += d.x * d.y
            }
            var theta = atan2(2 * cross, squares.x - squares.y) / 2
            // The component itself gives a stable slope on long lines.
            // Use the detector's double-angle estimates on short fragments.
            if max(squares.x, squares.y) < 0.22 * n * h * h {
                let a = ids.reduce(Vec.zero) { $0 + Vec(Double(data[2 * area + $1]), Double(data[3 * area + $1])) }
                theta = atan2(a.y, a.x) / 2
            }
            guard theta.isFinite, h.isFinite else { return nil }
            if theta < -Double.pi / 4 { theta += .pi }
            let delta = theta.remainder(dividingBy: .pi / 2)
            if abs(delta) < Double.pi / 45 { theta -= delta }
            let u = Vec(cos(theta), sin(theta)), v = Vec(-u.y, u.x)
            var l = 0.0, r = 0.0
            for i in ids {
                let p = dot(point(i) - center, u); l = min(l, p); r = max(r, p)
            }
            let c = center + u * ((l + r) / 2)
            return Region(center: c * scale, x: u * ((r - l) / 2 + 1 + 0.24 * h) * scale, y: v * (0.66 * h) * scale)
        }.compactMap { $0 }
    }

    // Large gaps need evidence of intervening ink, for example a dotted leader.
    private func connected(_ gap: Region, _ page: [UInt8], _ stride: Int) -> Bool {
        let (raw, w) = gap.sample(page, stride)
        guard let lo = raw.min(), let hi = raw.max(), Int(hi) - Int(lo) >= 72 else { return false }
        let threshold = Double(hi) - 0.33 * Double(Int(hi) - Int(lo))
        var blank = 0
        for i in 0 ..< w {
            let active = (0 ..< (raw.count / w)).contains { Double(raw[$0 * w + i]) < threshold }
            blank = active ? 0 : blank + 1
            if Double(blank + 1) > gap.height * 1.07 / 0.86 { return false }
        }
        return true
    }

    private func join(_ regions: [Region], _ page: [UInt8], _ stride: Int) throws -> [Region] {
        guard regions.count > 1 else { return regions }
        var labels = Array(regions.indices)
        for (i, p) in regions.enumerated() {
            try Task.checkCancellation()
            let u = p.axis, v = p.down, h = p.height
            for (j, q) in regions.enumerated() where labels[i] != labels[j] {
                let d = q.center - p.center
                guard abs(dot(d, v)) < 0.26 * h, abs(q.height - h) < 0.46 * h else { continue }
                let gap = dot(d, u) - (p.width + q.width) / 2
                guard gap > -0.62 * h, gap < 4.2 * h,
                      dot(u, q.axis) > 0.955 || (q.width < 1.4 * q.height && p.width > 2.5 * h) else { continue }
                if gap > 1.1 * h {
                    let axis = u * (gap / 2)
                    if !connected(Region(center: p.center + p.x + axis, x: axis, y: v * (0.43 * h)), page, stride) {
                        continue
                    }
                }
                let previous = labels[j]
                for k in labels.indices where labels[k] == previous {
                    labels[k] = labels[i]
                }
            }
        }
        let groups = Dictionary(grouping: regions.indices, by: { labels[$0] })
        return groups.keys.sorted().map { k -> Region in
            let ids = groups[k]!
            guard ids.count > 1 else { return regions[ids[0]] }
            let ref = regions[ids.max { regions[$0].width < regions[$1].width }!]
            let u = ref.axis, v = ref.down
            var lo = Vec(repeating: Double.infinity), hi = -lo
            for i in ids {
                let r = regions[i]
                let corners: [Vec] = [r.origin, r.origin + 2.0 * r.x, r.center + r.x + r.y, r.origin + 2.0 * r.y]
                for point in corners {
                    let z = Vec(dot(point, u), dot(point, v))
                    lo = simd_min(lo, z); hi = simd_max(hi, z)
                }
            }
            let mid = (lo + hi) / 2, half = (hi - lo) / 2
            return Region(center: mid.x * u + mid.y * v, x: half.x * u, y: half.y * v)
        }
    }

    struct Candidate {
        let ink: Ink
        let region: Region
        var flip = 0
        var evidence: Float = 0, gap: Float = 0

        func prepared(_ key: Int? = nil) -> Strip {
            let f = key ?? flip
            let size = ink.bounds.size
            let local = CGRect(origin: .zero, size: size)
            let u = region.x * ((f & 1 == 0 ? 2.0 : -2.0) / size.width)
            let v = region.y * ((f & 2 == 0 ? 2.0 : -2.0) / size.height)
            let origin = region.center - u * (size.width / 2) - v * (size.height / 2)
            let t = CGAffineTransform(a: u.x, b: u.y, c: v.x, d: v.y, tx: origin.x, ty: origin.y)
            return ink.fit(local: local, ink: local, transform: t, flip: f)
        }

        func thumbnail(_ buffer: inout [Float], at start: Int) {
            let b = ink.bounds
            let scale = Double(b.height) / 14
            func value(_ x: Int, _ y: Int) -> Float {
                if x < 0 || y < 0 || x >= Int(b.width) || y >= Int(b.height) { return 0 }
                return Float(ink.data[(Int(b.minY) + y) * ink.pitch + Int(b.minX) + x])
            }
            for j in 0 ..< 16 {
                let fy = (Double(j) - 7.5) * scale + (Double(b.height) - 1) / 2
                let y = Int(floor(fy)), v = Float(fy - Double(y))
                for i in 0 ..< 96 {
                    let fx = (Double(i) - 47.5) * scale + (Double(b.width) - 1) / 2
                    let x = Int(floor(fx)), u = Float(fx - Double(x))
                    let a = value(x, y) * (1 - u) + value(x + 1, y) * u
                    let c = value(x, y + 1) * (1 - u) + value(x + 1, y + 1) * u
                    buffer[start + j * 96 + i] = ((1 - v) * a + v * c) / 255
                }
            }
        }
    }

    private func directions(_ candidates: [Candidate]) async throws -> [Candidate] {
        guard let direction, !candidates.isEmpty else { return [] }
        var logits = [[Float]]()
        for start in stride(from: 0, to: candidates.count, by: 128) {
            let count = min(candidates.count - start, 128)
            var x = [Float](repeating: 0, count: count * 1536)
            for i in 0 ..< count {
                candidates[start + i].thumbnail(&x, at: i * 1536)
            }
            let raw = try await predict(direction, ["images": tensor(x, [count, 1, 16, 96])], ["logits"])[0]
            guard raw.count == 5 * count else { throw Failure.model }
            for i in 0 ..< count {
                logits.append(Array(raw[5 * i ..< (5 * i + 5)]))
            }
        }
        // Borrow bounded evidence for short ambiguous numbers from a
        // nearby parallel label, using only the original predictions.
        let axes = candidates.map(\.region.axis)
        let heights = candidates.map(\.region.height)
        return candidates.indices.compactMap { i in
            var c = candidates[i]
            var s = Array(logits[i].prefix(4))
            let peak = s.max()!
            if logits[i][4] > peak + 2.5 { return nil }
            let u = axes[i], v = Vec(-u.y, u.x)
            var near: Int?, distance = Double.infinity
            for j in candidates.indices where j != i {
                let d = candidates[j].region.center - c.region.center
                let h = max(heights[i], heights[j])
                let along = abs(dot(d, u)), across = abs(dot(d, v))
                if along < 0.82 * h, across > 0.72 * heights[i], across < 3.1 * h, abs(dot(axes[j], u)) > 0.985,
                   along + across < distance
                {
                    near = j; distance = along + across
                }
            }
            if let j = near, let high = logits[j].max(), logits[j].prefix(4).max() == high {
                for k in 0 ..< 4 {
                    s[k] += max(-5, logits[j][dot(u, axes[j]) > 0 ? k : 3 - k] - high)
                }
            }
            if abs(u.y) < 0.12 * abs(u.x) { s[0] += c.ink.bounds.width < 3 * c.ink.bounds.height ? 3 : 1.5 }
            c.flip = s.indices.max { s[$0] < s[$1] }!
            let sorted = s.sorted(by: >)
            c.evidence = s[c.flip] - s[0]
            c.gap = sorted[0] - sorted[1]
            return c
        }
    }

    private func reconcile(_ regions: [Region], _ boxes: [CGRect]) -> [Region] {
        var joined = regions
        // A wide horizontal detection can span several narrow fragments.
        // Only use it when the two heads agree on the baseline and scale.
        var used = Set<Int>()
        for b in boxes where b.width > 3 * b.height {
            let ids = joined.indices.filter { i in
                let r = joined[i]
                return abs(r.center.x - b.midX) < b.width * 0.5 &&
                    abs(r.center.y - b.midY) < b.height * 0.24
            }
            guard ids.count > 1, let k = ids.max(by: { joined[$0].width < joined[$1].width }),
                  abs(joined[k].axis.y) < 0.07, joined[k].width < b.width * 0.85,
                  ids.allSatisfy({ i in
                      let r = joined[i]
                      return !used.contains(i) && r.height > b.height * 0.6 && r.height < b.height * 1.5 &&
                          (abs(r.axis.y) < 0.12 || r.width < 1.5 * b.height)
                  }) else { continue }
            joined[k] = Region(center: Vec(b.midX, b.midY), x: Vec(b.width / 2, 0), y: Vec(0, b.height / 2))
            used.formUnion(ids.filter { $0 != k })
        }
        if !used.isEmpty { joined = joined.indices.compactMap { used.contains($0) ? nil : joined[$0] } }
        // A single digit has no reliable long axis. Use the other labels in its column.
        for (i, r) in joined.enumerated() where abs(r.axis.y) > 0.97 && r.width < 1.45 * r.height {
            let column = joined.lazy.filter { other in
                let d = abs(other.center.y - r.center.y)
                return abs(other.axis.y) < 0.12 && abs(other.center.x - r.center.x) < 0.52 * r.height &&
                    d > r.height && d < 9 * r.height && abs(other.height - r.width) < 0.5 * r.height
            }
            if column.prefix(2).count == 2 { joined[i] = Region(center: r.center, x: -r.y, y: r.x) }
        }
        return joined
    }

    func select(_ boxes: inout [CGRect], _ regions: [Region], _ page: [UInt8], _ width: Int) async throws -> [Line] {
        guard !regions.isEmpty else { return [] }
        let joined = try reconcile(join(regions, page, width), boxes)
        let candidates = try await Self.concurrent(joined) { $0.crop(page, width) }.compactMap { $0 }
        let lines = try await directions(candidates)
        let count = max(lines.count, boxes.filter { $0.width > 2.5 * $0.height }.count)
        let small = count <= 6
        let possible = lines.indices.filter { i in
            let q = lines[i].region
            let tilted = abs(q.x.y) > (small ? 0.07 : 0.28) * abs(q.x.x)
            return (tilted || lines[i].evidence > (small ? 0 : 3)) &&
                (small || abs(q.x.y) > 2 * q.height || (q.width > 1.8 * q.height && lines[i].gap > 1))
        }
        if possible.isEmpty { return [] }
        let quorum = max(2.0, Double(count) / 15)
        let multiple = small || Double(possible.count) >= quorum
        let ids = multiple ? Array(lines.indices) : possible
        let results = try await read(Self.concurrent(ids) { lines[$0].prepared() })
        var support = 0, side = 0, top = 0.0, bottom = Double.infinity
        var extras = [Line](), uncertain = [Int]()
        for (index, i) in possible.enumerated() {
            guard let line = results[multiple ? i : index], line.confidence >= 0.7 else { continue }
            let n = line.text.filter { $0.isLetter || $0.isNumber }.count
            let q = lines[i].region
            if n < 3 { continue }
            if !small,
               Double(n) < 0.72 * q.width / q.height || Set(line.text.filter { $0 != " " }).count < 3 { continue }
            top = max(top, line.box.minY); bottom = min(bottom, line.box.maxY)
            support += 1
            if abs(2 * q.x.y) > max(0.6 * q.width, 2.5 * q.height) {
                side += 1
                if n >= 5, line.text.split(separator: " ").contains(where: { $0.count >= 3 }) { extras.append(line) }
            } else if n >= 5, line.confidence > 0.92, lines[i].flip != 0 { uncertain.append(index) }
        }
        guard support > 0 else { return [] }
        // A single row of diagonal chart ticks must not reorder the entire page.
        if small || (Double(support) >= quorum && (support * 3 >= count || (side >= 2 && top > bottom))) {
            boxes.removeAll()
            return results.compactMap { $0 }.filter { $0.confidence >= 0.7 }
        }
        if !uncertain.isEmpty {
            let upright = try await read(uncertain.map { lines[possible[$0]].prepared(0) })
            var levels = [UInt8]()
            for j in stride(from: 0, to: page.count / width, by: 8) {
                for i in stride(from: 0, to: width, by: 8) {
                    levels.append(page[j * width + i])
                }
            }
            func contrast(_ bytes: [UInt8], _ pct: Int) -> Int {
                guard !bytes.isEmpty else { return 0 }
                var hist = [Int](repeating: 0, count: 256)
                for x in bytes {
                    hist[Int(x)] += 1
                }
                for i in 1 ..< 256 {
                    hist[i] += hist[i - 1]
                }
                func quantile(_ p: Int) -> Int { hist.firstIndex { $0 * 100 >= p * bytes.count } ?? 255 }
                return quantile(100 - pct) - quantile(pct)
            }
            let threshold = contrast(levels, 1) / 2
            for (j, index) in uncertain.enumerated() {
                let i = possible[index]
                if let line = results[multiple ? i : index], line.confidence > (upright[j]?.confidence ?? 0) + 0.08,
                   contrast(lines[i].region.sample(page, width).data, 10) >= threshold { extras.append(line) }
            }
        }
        boxes.removeAll { box in
            extras.contains { line in
                let p = CGPoint(x: box.midX, y: box.midY).applying(line.transform.inverted())
                return line.local.insetBy(dx: -0.12 * line.local.width, dy: -0.12 * line.local.height).contains(p)
            }
        }
        return extras
    }

    func scene(_ lines: [Line], _ size: CGSize) -> [Line] {
        let n = lines.count
        guard n > 1, n <= 512, sceneOrder.count == 16 else { return lines }
        let pos = lines.map { Vec($0.box.midX / size.width, $0.box.midY / size.height) }
        let axis = lines.map { normalize(Vec($0.transform.a, $0.transform.b)) }
        let v = lines.map { normalize(Vec($0.transform.c, $0.transform.d)) }
        var cost = [Float](repeating: 0, count: n * n)
        for i in 0 ..< n {
            for j in (i + 1) ..< n {
                let d = pos[j] - pos[i]
                let sx = tanh(15 * d.x), sy = tanh(15 * d.y)
                let near = exp(-126 * dot(d, d))
                let local = near * tanh(50 * dot(d, v[i] + v[j]))
                let tall = abs(axis[j].y) - abs(axis[i].y)
                let dw = log(lines[j].local.width / lines[i].local.width)
                let dh = log(lines[j].local.height / lines[i].local.height)
                let row = exp(-36 * d.y * d.y)
                let features: [Double] = [sx, sy, d.x, d.y, tanh(4 * d.x), tanh(4 * d.y), sx * near, sy * near, local,
                                          local * max(0, dot(axis[i], axis[j])), tall, tall * exp(-16 * d.y * d.y), dw,
                                          dh,
                                          dw * row, dh * row]
                var score = 0.0
                for k in features.indices {
                    score += features[k] * sceneOrder[k]
                }
                cost[i * n + j] = Float(score); cost[j * n + i] = -Float(score)
            }
        }
        return ranked(lines, &cost)
    }
}
