// SPDX-License-Identifier: Apache-2.0
import CoreImage
import Foundation

// Exercise the Swift decoder and the four packages shipped with the iPhone app.
@main
struct MixedPageTest {
    static func main() async throws {
        let reader = Reader()
        func sample(_ name: String) async throws -> ResultPage {
            let url = URL(fileURLWithPath: "apps/shared/\(name).png")
            return try await reader.run(Data(contentsOf: url))
        }

        let sheet = try await sample("Codes")
        let codes = sheet.codes
        precondition(codes.map(\.type) == ["QR code", "Barcode"])
        precondition(codes[0].path.contains(CGPoint(x: 1005, y: 280)))
        precondition(codes[1].contains(CGPoint(x: 275, y: 470), padding: 18))
        precondition(sheet.lines.contains { $0.text == "9359076466588" })
        precondition(!sheet.lines.contains { $0.text == "LOT-FG8VCVG4X" })
        let image = CIImage(cgImage: sheet.image)
        let live = try await reader.live(image)
        precondition(live.codes.map(\.type) == codes.map(\.type))

        // Remove a finder pattern and several bars. Neither payload is required for localization.
        var damaged = image
        for box in [CGRect(x: 925, y: 200, width: 60, height: 60), CGRect(x: 256, y: 403, width: 36, height: 148)] {
            let rect = CGRect(x: box.minX, y: image.extent.height - box.maxY, width: box.width, height: box.height)
            damaged = CIImage(color: .white).cropped(to: rect).composited(over: damaged)
        }
        let partial = try await reader.live(damaged)
        precondition(partial.codes.map(\.type) == codes.map(\.type))
        for (code, ref) in zip(partial.codes, codes) {
            let box = ref.path.boundingBox
            precondition(code.path.contains(CGPoint(x: box.midX, y: box.midY)))
        }

        let qr = await codes[0].decode(in: sheet.image)
        let barcode = await codes[1].decode(in: sheet.image)
        precondition(qr == "LOT-FG8VCVG4X" && barcode == "9359076466588")

        let page = try await sample("Sample")
        precondition(page.codes.isEmpty)
        let lines = page.lines
        let expected = ["Bureau 421", "Caisse centrale", "Freight office", "Région Sud", "Sortie Nord"]
        precondition(lines.map(\.text) == expected, "Unexpected transcript: \(lines.map(\.text))")
        precondition(lines.map(\.mirrored) == [false, false, true, false, false])
        precondition(lines[1].transform.b > 0.9 && lines[3].transform.b < -0.9 && lines[4].transform.a < -0.9)
        for line in lines {
            precondition(line.words.map(\.text).joined(separator: " ") == line.text)
            precondition(line.words.allSatisfy { !$0.box.isEmpty && line.local.contains($0.box) })
        }
    }
}
