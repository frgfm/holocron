// SPDX-License-Identifier: Apache-2.0
import Foundation
import ImageIO

// Exercise the Swift decoder and the four packages shipped with the iPhone app.
@main
struct MixedPageTest {
    static func main() async throws {
        let models = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        let engine = try await OCR(directory: models)
        let url = URL(fileURLWithPath: "apps/shared/Sample.png")
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw OCR.Failure.image }

        let lines = try await engine.recognize(engine.straighten(image))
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
