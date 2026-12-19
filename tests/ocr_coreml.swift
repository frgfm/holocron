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
        precondition(codes.map(\.type) == ["QR code", "EAN-13"])
        precondition(codes.map(\.value) == ["LOT-FG8VCVG4X", "9359076466588"])
        precondition(codes[0].path.contains(CGPoint(x: 1005, y: 280)))
        precondition(codes[1].contains(CGPoint(x: 275, y: 470), padding: 18))
        precondition(sheet.lines.contains { $0.text == codes[1].value })
        precondition(!sheet.lines.contains { $0.text == codes[0].value })
        let live = try await reader.live(CIImage(cgImage: sheet.image))
        precondition(live.codes.map(\.value) == codes.map(\.value))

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
