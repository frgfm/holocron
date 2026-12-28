// SPDX-License-Identifier: Apache-2.0
import Foundation

// Compile beside the exported models to run the iPhone selection rules on macOS.
@main
struct ScoreReceipts {
    struct Sample: Decodable {
        let image, split: String
        let fields: [String: String]
    }

    static func main() async throws {
        let auto = CommandLine.arguments.last == "--auto"
        guard CommandLine.arguments.count == (auto ? 3 : 2) else { throw CocoaError(.fileReadInvalidFileName) }
        let manifest = URL(fileURLWithPath: CommandLine.arguments[1])
        let root = manifest.deletingLastPathComponent()
        let images = root.appending(path: "images", directoryHint: .isDirectory).resolvingSymlinksInPath()
        let reader = Reader()
        var counts = ["pages": 0, "company": 0, "date": 0, "total": 0, "all": 0, "review": 0]
        for try await line in manifest.lines {
            let sample = try JSONDecoder().decode(Sample.self, from: Data(line.utf8))
            let image = root.appending(path: sample.image).resolvingSymlinksInPath()
            guard sample.split == "held", image.deletingLastPathComponent() == images,
                  Set(sample.fields.keys) == ["company", "date", "total"] else { throw CocoaError(.fileReadCorruptFile) }
            let page = try await reader.run(Data(contentsOf: image), receipt: auto ? nil : true)
            if auto { counts["routed", default: 0] += page.isReceipt ? 1 : 0 }
            let receipt = Receipt(page.lines)
            let predicted = ["company": receipt.merchant.value, "date": receipt.date.value, "total": receipt.amount.value]
            let matches = predicted.filter { $0.value.uppercased() == sample.fields[$0.key]?.uppercased() }
            for key in matches.keys { counts[key, default: 0] += 1 }
            counts["pages", default: 0] += 1
            if matches.count == 3 { counts["all", default: 0] += 1 }
            if receipt.row.isEmpty { counts["review", default: 0] += 1 }
        }
        guard counts["pages"] != 0 else { throw CocoaError(.fileReadCorruptFile) }
        try print(String(decoding: JSONEncoder().encode(counts), as: UTF8.self))
    }
}
