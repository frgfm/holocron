// SPDX-License-Identifier: Apache-2.0
import AVFoundation
import SwiftUI

extension Color {
    static let prune = Color(red: 120 / 255, green: 48 / 255, blue: 94 / 255)
    static let pruneLight = Color(red: 174 / 255, green: 121 / 255, blue: 165 / 255)
}

struct Highlights: View {
    let lines: [OCR.Line]
    let size: CGSize
    let selection: Int?
    var boxes = true
    var codes: [Barcode] = []
    var selectedCode: Barcode?

    func transform(in bounds: CGSize) -> CGAffineTransform {
        let frame = AVMakeRect(aspectRatio: size, insideRect: CGRect(origin: .zero, size: bounds))
        let scale = frame.width / size.width
        return CGAffineTransform(a: scale, b: 0, c: 0, d: scale, tx: frame.minX, ty: frame.minY)
    }

    var body: some View {
        Canvas { context, bounds in
            let transform = transform(in: bounds)
            guard transform.a > 0 else { return }
            context.clip(to: Path(CGRect(origin: .zero, size: size).applying(transform)))
            for i in lines.indices where boxes || i == selection {
                let t = lines[i].transform.concatenating(transform)
                let unit = 1 / transform.a
                let rect = lines[i].local.insetBy(dx: -unit, dy: -unit)
                context.fill(Path(rect).applying(t), with: .color(Color.prune.opacity(i == selection ? 0.36 : 0.13)))
                if selection == i {
                    let x = rect.minX - 5 * unit
                    let start = lines[i].transform.isIdentity ? max(0, x) : x
                    context.fill(
                        Path(CGRect(x: start, y: rect.minY, width: 4 * unit,
                                    height: rect.height)).applying(t),
                        with: .color(Color.prune)
                    )
                }
            }
            for code in codes where boxes || code == selectedCode {
                let path = Path(code.path).applying(transform)
                let selected = code == selectedCode
                context.stroke(path, with: .color(.white.opacity(0.9)), lineWidth: selected ? 5 : 3)
                context.stroke(path, with: .color(.prune), lineWidth: selected ? 3 : 1.5)
                if selected { context.fill(path, with: .color(.prune.opacity(0.18))) }
            }
        }
    }
}
