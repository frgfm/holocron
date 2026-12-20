// SPDX-License-Identifier: Apache-2.0
import Foundation

// Exercise the Swift decoder and the four packages shipped with the iPhone app.
@main
struct MixedPageTest {
    static func main() async throws {
        let url = URL(fileURLWithPath: "apps/shared/Sample.png")
        let lines = try await Reader().run(Data(contentsOf: url)).lines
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
