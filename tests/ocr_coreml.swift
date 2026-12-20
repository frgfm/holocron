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
        precondition(sheet.lines.contains { $0.text == "9359076466588" })
        precondition(!sheet.lines.contains { $0.text == "LOT-FG8VCVG4X" })
        let image = CIImage(cgImage: sheet.image)
        // Remove a finder pattern and several bars. Neither payload is required for localization.
        let h = image.extent.height
        var damaged = image
        for rect in [CGRect(x: 925, y: h - 260, width: 60, height: 60), CGRect(x: 256, y: h - 551, width: 36, height: 148)] {
            damaged = CIImage(color: .white).cropped(to: rect).composited(over: damaged)
        }
        for page in try await [sheet, reader.live(image), reader.live(damaged)] {
            precondition(page.codes.map(\.type) == ["QR code", "Barcode"])
            precondition(page.codes[0].path.contains(CGPoint(x: 1005, y: 280)))
            precondition(page.codes[1].path.contains(CGPoint(x: 275, y: 470)))
        }

        let qr = await sheet.codes[0].decode(in: sheet.image)
        let barcode = await sheet.codes[1].decode(in: sheet.image)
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
