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
        var isWord: Bool { height >= 6 && width > 0.72 * height && width < 32 * height }
        var origin: Vec { center - x - y }

        func sample(_ page: [UInt8], _ stride: Int, size: (Int, Int)? = nil) -> (data: [UInt8], width: Int) {
            let (w, h) = size ?? (max(1, Int(width.rounded())), max(1, Int(height.rounded())))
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

    func angled(_ components: [Component], data: [Float], stride: Int, scale: Vec, offset: Vec = .zero) async throws -> [Region] {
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
            if max(squares.x, squares.y) < (wideScene && glyphScores ? 0.08 : 0.22) * n * h * h {
                let a = ids.reduce(Vec.zero) { $0 + Vec(Double(data[2 * area + $1]), Double(data[3 * area + $1])) }
                theta = atan2(a.y, a.x) / 2
            }
            guard theta.isFinite, h.isFinite else { return nil }
            if theta < -Double.pi / 4 { theta += .pi }
            let delta = theta.remainder(dividingBy: .pi / 2)
            if abs(delta) < Double.pi / (textured && !field ? 90 : 45) { theta -= delta }
            let u = Vec(cos(theta), sin(theta)), v = Vec(-u.y, u.x)
            var l = 0.0, r = 0.0
            for i in ids {
                let p = dot(point(i) - center, u); l = min(l, p); r = max(r, p)
            }
            let c = center + u * ((l + r) / 2)
            return Region(center: c * scale + offset, x: u * ((r - l) / 2 + 1 + 0.24 * h) * scale, y: v * ((wideScene ? 0.59 : 0.66) * h) * scale)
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
        private static let levels = (0 ... 255).map { 1 - Float($0) / 127.5 }
        var flip = 0
        var evidence: Float = 0, gap: Float = 0

        func prepared(_ key: Int? = nil, direct: Bool = false) -> Strip {
            let f = key ?? flip
            let size = ink.bounds.size
            let local = CGRect(origin: .zero, size: size)
            let u = region.x * ((f & 1 == 0 ? 2.0 : -2.0) / size.width)
            let v = region.y * ((f & 2 == 0 ? 2.0 : -2.0) / size.height)
            let origin = region.center - u * (size.width / 2) - v * (size.height / 2)
            let t = CGAffineTransform(a: u.x, b: u.y, c: v.x, d: v.y, tx: origin.x, ty: origin.y)
            if direct {
                let w = ink.pitch, pitch = (w + 11) / 4 * 4
                var pixels = [Float](repeating: 1, count: pitch * 32)
                for j in 0 ..< 28 {
                    let src = (f & 2 == 0 ? j : 27 - j) * w
                    let dst = (j + 2) * pitch + 4
                    for i in 0 ..< w {
                        pixels[dst + i] = Self.levels[Int(ink.data[src + (f & 1 == 0 ? i : w - 1 - i)])]
                    }
                }
                return Strip(local: local, transform: t, pixels: pixels, ink: local, width: w)
            }
            return ink.fit(local: local, frame: local, transform: t, flip: f)
        }

        func thumbnail(_ buffer: inout [Float], at start: Int) {
            let b = ink.bounds
            let scale = Double(b.height) / 14
            for j in 0 ..< 16 {
                let y = (Double(j) - 7.5) * scale + (b.height - 1) / 2
                for i in 0 ..< 96 {
                    let x = (Double(i) - 47.5) * scale + (b.width - 1) / 2
                    buffer[start + j * 96 + i] = ink.sample(x, y) / 255
                }
            }
        }
    }

    // A half-turn preserves the layout of rows on a page or receipt.
    func upsideDown(_ boxes: [CGRect], _ page: [UInt8], _ width: Int) async throws -> Bool {
        let wide = boxes.filter { $0.width > 4 * $0.height }
        // A logo or a stack of rules can dominate the first rows of a form.
        let count = min(8, wide.count)
        let samples = (0 ..< count).compactMap { i in
            let b = wide[!receipt && finePrint ? i * wide.count / count : i]
            return Region(center: Vec(b.midX, b.midY), x: Vec(b.width / 2, 0), y: Vec(0, b.height / 2)).crop(page, width)
        }
        let votes = try await directions(Array(samples))
        let inverted = votes.filter { $0.flip == 3 }
        guard inverted.count >= 2 else { return false }
        // Confirm the half-turn on a few lines. Price rows can look symmetric.
        let check = finePrint ? votes.prefix(6) : inverted.prefix(4)
        let pairs = try await read(check.flatMap { [$0.prepared(0), $0.prepared(3)] }, printed: finePrint)
        // Blurred logos can win an entire page when both readings are poor.
        let floor: Float = finePrint ? 0.65 : 0
        var gain: Float = 0
        for i in stride(from: 0, to: pairs.count, by: 2) {
            gain += max(floor, pairs[i + 1]?.confidence ?? 0) - max(floor, pairs[i]?.confidence ?? 0)
        }
        return gain > (inverted.count > votes.count / 2 ? 0 : 0.25)
    }

    private func directions(_ candidates: [Candidate], keep: Bool = false) async throws -> [Candidate] {
        guard let direction, !candidates.isEmpty else { return [] }
        var logits = [[Float]]()
        for start in stride(from: 0, to: candidates.count, by: 128) {
            let count = min(candidates.count - start, 128)
            var x = [Float](repeating: 0, count: count * 1536)
            for i in 0 ..< count {
                candidates[start + i].thumbnail(&x, at: i * 1536)
            }
            let raw = try await predict(direction, ["images": tensor(x, [count, 1, 16, 96])], ["logits"])[0]
            let width = rectify ? 11 : 5
            guard raw.count == width * count else { throw Failure.model }
            for i in 0 ..< count {
                logits.append(Array(raw[width * i ..< (width * i + 5)]))
            }
        }
        // Borrow bounded evidence for short ambiguous numbers from a
        // nearby parallel label, using only the original predictions.
        let axes = candidates.map(\.region.axis)
        let heights = candidates.map(\.region.height)
        return candidates.indices.compactMap { i in
            var c = candidates[i]
            var s = Array(logits[i].prefix(4))
            if !keep && logits[i][4] > s.max()! + 2.5 { return nil }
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
            c.evidence = sorted[0] - s[0]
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

    // Estimate offsets on a larger crop, keeping the detector and recognizer at one pass each.
    private func refine(_ words: [Region], _ page: [UInt8], _ width: Int) async throws -> ([Region], [Float]) {
        guard rectify, !field, let direction, !words.isEmpty else { return (words, []) }
        let bands = try await Self.concurrent(words) { q in
            let outer = Region(center: q.center, x: q.x + q.axis * (0.6 * q.height), y: q.y * 1.4)
            let raw = outer.sample(page, width, size: (96, 16)).data
            let (lo, mid, hi) = Ink.levels(raw, 6)
            // Use the central 72 pixels of each edge to estimate background polarity.
            let edges = raw[12 ..< 84].reduce(0) { $0 + Int($1) } + raw[1452 ..< 1524].reduce(0) { $0 + Int($1) }
            let flip = 3 * edges + 144 * mid < 288 * (lo + hi)
            let span = max(hi - lo, 8)
            return raw.map { px -> Float in
                let t = (Int(px) - lo) * 255 / span
                return Float(min(255, max(0, flip ? t : 255 - t))) / 255
            }
        }
        let x = try tensor(bands.flatMap { $0 }, [words.count, 1, 16, 96])
        let logits = try await predict(direction, ["images": x], ["logits"])[0]
        guard logits.count == words.count * 11 else { throw Failure.model }
        return (words.enumerated().map { i, q in
            let k = 11 * i + 5
            func shift(_ d: Int, _ scale: Double, _ limit: Double) -> Double {
                min(limit, max(-limit, Double(logits[k + d]) / scale))
            }
            let l = shift(0, 3, 0.40), r = shift(1, 3, 0.40), a = shift(2, 7, 0.16), b = shift(3, 7, 0.16)
            let h = q.height, w = q.width, u = q.axis, v = q.down
            let dy = exp(min(0.15, shift(4, 3, 0.68))), skew = shift(5, 3, 0.58)
            // Move each end three quarters of the predicted distance. Leave room for ascenders.
            let center = q.center + (0.375 * h) * (u * (l + r) + v * (a + b))
            let theta = atan2(u.y, u.x) + 0.75 * atan2((b - a) * h, max(1, w + (r - l) * h))
            let e = Vec(cos(theta), sin(theta)), normal = Vec(-e.y, e.x) + skew * e
            let x = e * (0.5 * w + 0.375 * h * (r - l + 0.08 * dy))
            let out = Region(center: center, x: x, y: normal * (h * (0.125 + 0.52125 * dy)))
            return out.isWord ? out : q
        }, logits)
    }

    func signs(_ regions: [Region], _ page: [UInt8], _ width: Int, large: [[Region]] = [], cores: [Region] = []) async throws -> [Line] {
        // Interleave scales so the best regions from each get more crop variants.
        let multiscale = !large.isEmpty
        let limits = multiscale ? [36, 32, 24, 20, 16, 24] : [field ? 64 : 38]
        let levels = zip([regions] + large, limits).enumerated().map { i, pair in
            Array(pair.0.lazy.filter { $0.isWord && (i == 0 || $0.height >= 8) }.prefix(pair.1))
        }
        let proposals = (0 ..< limits[0]).flatMap { i in levels.compactMap { i < $0.count ? $0[i] : nil } }
        let words = Array(proposals.prefix(128))
        // Try both polarities on selected words. In a street scene a sloped
        // baseline can belong to upright letters on a receding storefront.
        let views: [(Double, Double, Double)] = field
            ? [(0, 1, 1), (-0.12, 0.88, 1), (-0.26, 0.74, 1), (-0.32, 0.68, 1)]
            : [(0.09, 0.90, 1.05), (-0.05, 0.80, 0.95), (0.34, 0.92, 1.00),
               (0.14, 0.81, 1.29), (0.09, 0.89, 0.76), (0.28, 1.02, 1.44)]
        let variants = multiscale ? [views[0], glyphScores ? (0.07, 0.72, 1.15) : views[3], views[2], (0.14, 0.70, 0.97),
                                     glyphScores ? (0.21, 0.97, 0.72) : views[4], (0.01, 0.93, 1.52), (0.43, 0.81, 1.27), views[5]] : views
        // The mean score estimates legibility. Differences select the orientation.
        func clarity(_ scores: [Float]) -> [Float] {
            stride(from: 0, to: scores.count, by: 11).map { scores[$0 ..< $0 + 5].reduce(0, +) / 5 }
        }
        // Mean squared corner displacement rejects near duplicates before
        // sampling, and again after the crop boundaries have moved.
        func distinct(_ r: Region, from all: [Region], by ratio: Double) -> Bool {
            let d = ratio * r.height
            return !all.contains { t in
                let h = length_squared(r.center - t.center)
                return h < d * d && h + length_squared(r.x - t.x) + length_squared(r.y - t.y) < d * d
            }
        }
        let fresh = cores.filter { distinct($0, from: words, by: 0.3) }
        var (top, logits) = try await refine(words, page, width)
        let main = top.count
        if !fresh.isEmpty {
            let (more, strengths) = try await refine(fresh, page, width)
            let rank = clarity(strengths)
            for i in more.indices.sorted(by: { rank[$0] > rank[$1] }) where rank[i] > -2.2 {
                if distinct(more[i], from: top, by: 0.54) {
                    top.append(more[i]); logits += strengths[11 * i ..< 11 * i + 11]
                    if top.count >= main + 24 { break }
                }
            }
        }
        let quality = multiscale && scored ? clarity(logits) : []
        let ids = top.indices.filter { quality.isEmpty || quality[$0] >= -3.35 }
        let recover = multiscale && signVotes != nil
        let masks = try await Self.concurrent(ids) { [field, top] i in
            let r = top[i]
            let count = i >= main ? 3 : multiscale ? (i < 20 ? 8 : i < 41 ? 4 : i < 63 ? 2 : 1)
                : (i < 8 ? 6 : i < 18 ? 3 : i < 26 ? 2 : 1)
            // Vertical signs get two directions within the same eight-read budget.
            let paired = recover && abs(r.axis.x) < 0.65
            let budget = multiscale && (paired || r.width < 1.3 * r.height) ? min(4, count) : count
            return variants.prefix(field ? views.count : budget).flatMap { dx, dy, scale in
                let x = r.x * (1 + dx * r.height / r.width)
                let y = dx > 0.15 && r.axis.x > 0.75 ? Vec(0, length(r.y) / r.axis.x) : r.y
                let a = Region(center: r.center, x: x, y: y * (recover ? dy * 1.08 : dy))
                let w = max(76, Int(((multiscale ? 42.8 : 40) * scale * a.width / a.height).rounded()))
                // Sample signs directly at the reader's ink height (32 × 0.86).
                let h = field ? 40 : 28
                let w0 = field ? w : Int((Double(w) * 0.688).rounded())
                let raw = a.sample(page, width, size: (w0, h)).data
                return (field ? [true, false] : [false]).map {
                    Candidate(ink: Ink(raw, width: w0, bright: $0, sign: !field), region: a)
                }
            }
        }
        // Reuse the four flip scores from the boundary pass on whole photos.
        let turns: [Candidate]
        if logits.isEmpty {
            turns = field ? [] : try await directions(masks.map { $0[0] }, keep: true)
        } else {
            turns = ids.enumerated().map { j, i in
                var c = masks[j][0]
                var s = Array(logits[i * 11 ..< i * 11 + 4])
                if abs(c.region.axis.y) < 0.12 { s[0] += 1.5 }
                c.flip = s.indices.max { s[$0] < s[$1] }!
                s.sort(by: >)
                c.gap = s[0] - s[1]
                return c
            }
        }
        // Short signs often have symmetric letters. Use the other signs as a
        // tie breaker, separately for horizontal and vertical baselines.
        let votes = [false, true].map { vertical in
            var tally = [vertical ? 0 : 2, 0, 0, 0]
            for c in turns where (abs(c.region.axis.x) < 0.65) == vertical && c.gap > 1 {
                tally[c.flip] += 1
            }
            return tally.indices.max { tally[$0] < tally[$1] }!
        }
        let crops = try await Self.concurrent(Array(masks.indices)) { [field] i in
            let vertical = abs(masks[i][0].region.axis.x) < 0.65
            if field || recover, vertical {
                return masks[i].flatMap { [$0.prepared(0, direct: recover), $0.prepared(3, direct: recover)] }
            }
            let pose = turns.isEmpty ? 0 : turns[i].gap > 10 ? turns[i].flip : votes[vertical ? 1 : 0]
            return masks[i].map { $0.prepared(pose, direct: !field) }
        }
        if multiscale {
            let options = try await read(crops.flatMap { $0 }, signs: true)
            var i = 0, lines = [Line]()
            for (id, group) in crops.enumerated() {
                for _ in group {
                    if var line = options[i], ids[id] < main || line.confidence > 0.6 {
                        line.proposal = id
                        if scored { line.clarity = quality[ids[id]] }
                        lines.append(line)
                    }
                    i += 1
                }
            }
            return Self.signWords(lines, weights: signVotes, glyphs: glyphScores)
        }
        let threshold: Float = field ? 0.62 : 0.76
        return try await best(crops, threshold: threshold, signs: true)
    }

    static func overlap(_ a: CGRect, _ b: CGRect) -> CGFloat {
        func area(_ b: CGRect) -> CGFloat { b.width * b.height }
        return area(a.intersection(b)) / max(0.01, min(area(a), area(b)))
    }

    // Count agreement only at the same location, so repeated signs stay separate.
    static func signWords(_ lines: [Line], weights: [Float]? = nil, glyphs: Bool = false) -> [Line] {
        let correction = weights?.dropFirst(2).first
        var votes = [String: [(CGRect, Int)]]()
        var choices = [(source: Int, index: Int, box: CGRect, key: String, score: Float, ink: Float, scale: Float)]()
        for (i, line) in lines.enumerated() where line.confidence > 0.45 {
            var letters = line.letters[...]
            for (j, w) in line.words.enumerated() {
                // Count agreement across cases. Keep the winning crop's spelling.
                var key = glyphs ? w.text.lowercased() : w.text
                var score = line.confidence, ink: Float = 0, scale: Float = 0
                if weights == nil {
                    // Older and freshly trained sign checkpoints have no calibrated votes.
                    key = w.text.lowercased().filter { $0.isLetter || $0.isNumber }
                    let n = key.count
                    guard n >= 3 || (n == 2 && score > 0.69) else { continue }
                    score += 0.04 * Float(n == 2 ? 1 : min(n, 10)) + (key.allSatisfy(\.isNumber) ? 0.08 : 0)
                } else if let correction {
                    scale = sqrt(Float(max(1, w.text.count)))
                    score += correction / scale
                }
                let box = w.box.applying(line.transform)
                if line.confidence > 0.61 { votes[key, default: []].append((box, line.proposal)) }
                // Reuse the two agreement weights for weak strokes and clipped ends.
                if glyphs, let weights {
                    let part = letters.prefix(w.text.count)
                    letters = letters.dropFirst(w.text.count)
                    if let first = part.first, let last = part.last, let low = part.min() {
                        let mean = part.reduce(0, +) / Float(part.count)
                        if weights.count > 3 { ink = -log(max(0.0001, 1 - mean)) }
                        let ends = (first + last) / 2 + mean - 2 * line.confidence
                        score += weights[0] * (low - line.confidence) + weights[1] * (ends + line.uncertainty)
                    }
                }
                choices.append((i, j, box, key, score, ink, scale))
            }
        }
        for i in choices.indices {
            let item = choices[i]
            // Correlated views of one proposal provide less evidence than independent detections.
            var last = -1, views: Float = 0, groups: Float = 0
            for (box, id) in votes[item.key] ?? [] where overlap(box, item.box) > 0.55 {
                views += 1
                if id != last { groups += 1; last = id }
            }
            let v = log1p(views), g = log1p(groups)
            choices[i].score += (weights?[0] ?? 0.11) * v + (weights?[1] ?? 0) * g
            // Ten learned units use the optical score, crop clarity, mean glyph
            // confidence, length and two vote counts. They see no character identities.
            if let w = weights, w.count == 84, choices[i].score > 0.265 {
                let score = choices[i].score
                var delta = w[83]
                for k in stride(from: 3, to: 83, by: 8) {
                    let p = w[k] * score + w[k + 1] * lines[item.source].clarity + w[k + 2] * item.ink
                    let q = w[k + 3] / item.scale + w[k + 4] * v + w[k + 5] * g
                    delta += max(0, p + q + w[k + 6]) * w[k + 7]
                }
                choices[i].score += delta
            }
        }
        var selected = [(CGRect, String)](), keep = [IndexSet](repeating: [], count: lines.count)
        let threshold: Float = weights == nil ? 1.016 : correction == nil ? 1.09 : glyphs ? 0.62 : 0.825
        let limit: CGFloat = correction == nil ? 0.81 : 0.75
        for x in choices.filter({ $0.score >= threshold }).sorted(by: { $0.score > $1.score }) {
            if !selected.contains(where: { box, key in
                overlap(x.box, box) > (weights != nil && x.key == key ? 0.45 : limit)
            }) {
                selected.append((x.box, x.key))
                keep[x.source].insert(x.index)
            }
        }
        // Leave gaps for words won by another crop before spatial ordering.
        return zip(lines, keep).flatMap { line, ids in
            ids.rangeView.map { range in
                let words = Array(line.words[range])
                let box = words.reduce(CGRect.null) { $0.union($1.box) }
                return Line(local: box, transform: line.transform, confidence: line.confidence,
                            text: words.map(\.text).joined(separator: " "), words: words)
            }
        }
    }

    func select(_ boxes: inout [CGRect], _ regions: [Region], _ page: [UInt8], _ width: Int) async throws -> ([Line], Bool) {
        guard !regions.isEmpty else { return ([], false) }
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
        if possible.isEmpty { return ([], false) }
        let quorum = max(2.0, Double(count) / 15)
        let multiple = small || Double(possible.count) >= quorum
        let ids = multiple ? Array(lines.indices) : possible
        var results = try await read(Self.concurrent(ids) { lines[$0].prepared() })
        var support = 0, side = 0, top = 0.0, bottom = Double.infinity
        let pageLabels = rectify && !receipt && !field
        var left = Double(width), right = 0.0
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
                if pageLabels, line.text.contains(where: \.isLetter) {
                    left = min(left, line.box.midX)
                    right = max(right, line.box.midX)
                }
                // An isolated vertical strip on a receipt may span a column of prices.
                if !receipt, n >= 5, line.text.split(separator: " ").contains(where: { $0.count >= 3 }) { extras.append(line) }
            } else if n >= 5, line.confidence > 0.92, lines[i].flip != 0 { uncertain.append(index) }
        }
        guard support > 0 else { return ([], false) }
        // Opposite axis labels can share the same height. A single row of
        // diagonal chart ticks must not reorder the entire page.
        let distributed = side >= (sparse || pageLabels ? 1 : 2) && (top > bottom || right - left > 0.35 * Double(width))
        let mixed = small || (Double(support) >= quorum && (support * 3 >= count || distributed))
        if mixed {
            // Check weak flips against the upright reading before discarding it.
            let weak = lines.indices.filter {
                lines[$0].flip != 0 && (field || (lines[$0].evidence < 1 && (results[$0]?.confidence ?? 0) < 0.92))
            }
            let direct = try await read(weak.map { lines[$0].prepared(0) })
            for (i, candidate) in zip(weak, direct) {
                if let candidate, candidate.text.count > 1, candidate.confidence > (results[i]?.confidence ?? 0) + (field ? 0 : 0.08) { results[i] = candidate }
            }
            extras = results.compactMap { $0 }.filter { $0.confidence >= 0.7 }
        } else if !uncertain.isEmpty {
            let upright = try await read(uncertain.map { lines[possible[$0]].prepared(0) })
            let levels = stride(from: 0, to: page.count / width, by: 8).flatMap { row in
                stride(from: 0, to: width, by: 8).map { page[row * width + $0] }
            }
            func contrast(_ bytes: [UInt8], _ pct: Int) -> Int {
                let (lo, _, hi) = Ink.levels(bytes, pct)
                return hi - lo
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
        return (extras, mixed)
    }

    func scene(_ lines: [Line], _ size: CGSize) -> [Line] {
        let n = lines.count
        guard n > 1, n <= 512, !sceneOrder.isEmpty else { return lines }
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
                                          dw * row, dh * row, sx * row]
                var score = 0.0
                for k in sceneOrder.indices {
                    score += features[k] * sceneOrder[k]
                }
                cost[i * n + j] = Float(score); cost[j * n + i] = -Float(score)
            }
        }
        return ranked(lines, &cost)
    }
}
