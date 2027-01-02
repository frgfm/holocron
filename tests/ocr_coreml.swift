// SPDX-License-Identifier: Apache-2.0
import CoreImage
import Foundation

// Exercise the Swift decoder with the app's Core ML bundle.
@main
struct MixedPageTest {
    static func main() async throws {
        let reader = Reader()
        let field = try await reader.live(CIImage(color: .white).cropped(to: CGRect(x: 0, y: 0, width: 320, height: 80)), field: true)
        precondition(field.lines.isEmpty && field.codes.isEmpty)
        func sample(_ name: String, receipt: Bool? = nil) async throws -> ResultPage {
            let url = URL(fileURLWithPath: "apps/shared/\(name).png")
            return try await reader.run(Data(contentsOf: url), receipt: receipt)
        }

        let scan = try await sample("Receipt", receipt: true)
        precondition(scan.lines.map(\.text).joined(separator: "\n").contains("REMISE\n-13,55\nTVA 5%\n6,10"))
        var expense = Receipt(scan.lines)
        precondition(expense.merchant.value.uppercased() == "ÉPICERIE DES LILAS")
        precondition(expense.date.value == "26/07/19" && expense.amount.value == "128,06")
        var flagged = scan.lines
        flagged[expense.amount.line!].weakDigit = true
        flagged[expense.date.line!].weakDigit = true
        let checked = Receipt(flagged)
        precondition(checked.amount.inferred && checked.date.inferred && checked.row.isEmpty)
        expense.amount.inferred = true
        precondition(expense.row.isEmpty)
        expense.amount.inferred = false
        precondition(expense.row.uppercased() == "ÉPICERIE DES LILAS\t26/07/19\t128,06")
        let still = try await sample("Receipt")
        let plain = try await sample("Receipt", receipt: false)
        precondition(!plain.isReceipt)
        let input = CIImage(cgImage: scan.image)
        let preview = try await reader.live(input)
        precondition(still.isReceipt == preview.isReceipt)
        let context = CIContext(options: [.workingColorSpace: NSNull()])
        let flipped = input.oriented(.down)
        let forced = try await reader.read(context.createCGImage(flipped, from: flipped.extent)!, receipt: true)
        precondition(Receipt(forced.lines).row.uppercased() == expense.row.uppercased())
        let page = try await sample("Sample")
        precondition(!page.isReceipt && page.codes.isEmpty)
        let crop = page.image.cropping(to: CGRect(x: 668, y: 124, width: 200, height: 64))!
        if FileManager.default.fileExists(atPath: Bundle.main.bundleURL.appendingPathComponent("router.mlmodelc").path) {
            let rect = CGRect(x: -360, y: -500, width: 720, height: 1000)
            let rows = CIImage(cgImage: crop).applyingFilter("CIAffineTile").cropped(to: rect.insetBy(dx: 60, dy: 40))
                .composited(over: CIImage(color: .white)).transformed(by: CGAffineTransform(rotationAngle: .pi - 0.02))
            let tilted = try await reader.read(context.createCGImage(rows, from: rect)!)
            let labels = tilted.lines.filter { $0.text.contains("Bureau") }
            precondition(tilted.image.colorSpace?.model == .rgb && labels.count > 1 && labels.first!.box.midY > labels.last!.box.midY)
            let inverted = try await reader.live(input.oriented(.down))
            precondition(still.isReceipt && inverted.isReceipt)
            precondition(Receipt(inverted.lines).row.uppercased() == expense.row.uppercased())
            let paper = input.transformed(by: CGAffineTransform(rotationAngle: -0.13))
            let frame = paper.extent.insetBy(dx: -45, dy: -58).integral
            let photo = try await reader.read(context.createCGImage(paper.composited(over: CIImage(color: .black)), from: frame)!)
            precondition(photo.image.width < Int(frame.width) && Receipt(photo.lines).amount.value == expense.amount.value)
        }
        for result in [still, preview] { precondition(Receipt(result.lines).row.uppercased() == expense.row.uppercased()) }
        let frame = input.extent.insetBy(dx: -248, dy: -240)
        let full = try await reader.live(input.composited(over: CIImage(color: .white)).cropped(to: frame))
        precondition(full.image.width == Int(frame.width) && full.image.height == Int(frame.height))
        let blue = CIColor(red: 173 / 255, green: 216 / 255, blue: 230 / 255)
        for (ink, paper) in [(blue, CIColor.white), (.white, .black), (.black, .white)] {
            let slip = CIImage(cgImage: scan.image).applyingFilter("CIFalseColor", parameters: [
                "inputColor0": ink, "inputColor1": paper,
            ])
            let framed = slip.composited(over: CIImage(color: paper == .white ? .black : .white))
            for rect in [slip.extent, slip.extent.insetBy(dx: -258, dy: -299)] {
                let result = try await reader.read(context.createCGImage(framed, from: rect)!, receipt: true)
                precondition(Receipt(result.lines).row.uppercased() == expense.row.uppercased())
            }
        }
        func slip(_ lines: String..., confidence: Float = 0.93) -> Receipt {
            Receipt(lines.enumerated().flatMap { i, row in
                row.split(separator: "|").enumerated().map { j, text in
                    OCR.Line(local: CGRect(x: j * 150, y: i * 20, width: 140, height: 15), transform: .identity,
                             confidence: confidence, text: String(text), words: [])
                }
            })
        }
        let us = slip("CAFÉ", "12/25/2026", "TOTAL 7.50")
        precondition(us.date.value == "12/25/2026" && us.date.inferred && us.amount.inferred && us.row.isEmpty)
        precondition(slip("02/29/23", "2026-13-01").date.value.isEmpty)
        precondition(slip("09/20/24", "26/07/19").date.value == "26/07/19")
        let hotel = slip("GRAND HOTEL", "TEL 12.05.21", "31 APR 2026", "29 FÉV 2024", "TOTAL EURO 100.00")
        precondition(hotel.merchant.value == "GRAND HOTEL" && hotel.date.value == "29 FÉV 2024")
        precondition(hotel.amount.value == "100.00" && slip("TOTAL 12.50 21.12.2026").amount.value == "12.50")
        precondition(slip("GRAND TOTAL", "TOTAL 3.40").amount.value.isEmpty)
        precondition(slip("TOTAL HT 7,00").amount.value.isEmpty && slip("À payer 8,40").amount.value == "8,40")
        precondition(slip("TOTAL CASH 10.00", "CHANGE 1.80").amount.value.isEmpty)
        precondition(slip("TOTAL|CASH|10.00").amount.value.isEmpty)
        precondition(slip("TOTAL|4|7.00").amount.value.isEmpty)
        precondition(slip("Total 6% supplies|12.00", "Item total|8.00").amount.value.isEmpty)
        precondition(slip("TOTAL|a1.50").amount.value.isEmpty && slip("PAYABLE|RM12.50").amount.value == "12.50")
        let rupiah = slip("STUDIO", "15/04/26", "ROLL|5.000", "TOTAL|15.000")
        precondition(rupiah.amount.value == "15.000" && rupiah.amount.inferred && rupiah.row.isEmpty)
        precondition(slip("A|5.000", "FEE|1.50", "TOTAL|15.000").amount.value.isEmpty)
        let cash = slip("TOTAL", "Cash 12.50", "Change 0.00")
        precondition(cash.amount.value == "12.50" && cash.amount.inferred && slip("Cash 12.50", "Change 0.00").amount.value.isEmpty)
        precondition(slip("LOYALTY CARD", "TOTAL 19.00", "Cash 10.00", "Change 1.80", confidence: 1).amount.inferred)
        precondition(slip("TOTAL", "Cash 4.00", "Cash 5.00", "Change 0.00").amount.value.isEmpty)
        precondition(slip("TOTAL", "Total payment 10.00", "Change 1.80").amount.value.isEmpty)
        precondition(slip("21.12.2026", "Cash 25.00", "Change 3.88").amount.value.isEmpty)
        precondition(slip("1 234.56", "Cash 250.00", "Change 15.44").amount.value.isEmpty)
        precondition(slip("0.456", "1.250", "0.832", "Total|12.50").amount.value == "12.50")
        let due = slip("1.00 x", "Subtotal|20.000", "Tax|2.000", "GRANDTOTAL|22.000")
        precondition(due.amount.value == "22.000" && due.amount.inferred)
        precondition(slip("1.00 x", "20.000", "2.000", "Total|22.000", "VAT|2.000").amount.value == "22.000")
        precondition(slip("1.00 x", "25.000", "Discount|-3.000", "Grand total|22.000").amount.value == "22.000")
        precondition(slip("1.00 x", "20.000", "Total|23.000", "Cash|24.000", "Fee|1.000").amount.value.isEmpty)
        precondition(slip("1.00 x", "Subtotal|20.000", "Tax|2.000", "GRANDTOTAL|23.000").amount.value.isEmpty)
        precondition(slip("1.00 x", "Subtotal|20.000", "Tax|2.000", "Grand total Rp|23000").amount.value.isEmpty)
        precondition(slip("1.00 x", "20.000", "5.000", "Total|28.000", "DPP|25.455", "Cash|50.000", "Change|22.000").amount.value == "28.000")
        precondition(slip("Total 10.00", "(123) VISA|19.00", confidence: 1).amount.inferred)
        let grouped = slip("TOTAL Rp|25.000")
        precondition(grouped.amount.value == "25.000" && grouped.amount.inferred && slip("TOTAL|25.000").amount.value.isEmpty)
        precondition(slip("GST payable (6%)|3.40", "GST Summary", "TOTAL|3.40").amount.value.isEmpty)
        precondition(slip("TOTAL", "TOTAL PAID 10.00", "Amount due 0.00").amount.value.isEmpty)
        precondition(slip("TOTAL|8.20", "Rounding|0.00", "Cash|10.00").amount.value == "8.20")
        precondition(slip("TOTAL 8.19", "Rounding 0.01", "Net tax 0.83").amount.value.isEmpty)
        precondition(slip("TOTAL 8.19", "Rounding 0.01").amount.value.isEmpty)
        let adjusted = slip("Total 8.19", "RND ADJ 0.01", "8.20", "Payment 10.00", "Change 1.80")
        precondition(adjusted.amount.value == "8.20" && adjusted.amount.inferred && adjusted.row.isEmpty)
        precondition(slip("Cash 10.00", "Change 1.80").amount.value.isEmpty)
        precondition(slip("AMOUNT DUE 15.00", "8.00", "Cash 10.00", "Change 2.00").amount.value == "15.00")
        precondition(slip("8.20", "Card 10.00", "Cash 10.00", "Change 1.80").amount.value.isEmpty)
        precondition(slip("TOTAL 8.19", "Rounded 0.01", "Net total 8.20").amount.value == "8.20")
        precondition(slip("TOTAL 8.19", "Rounded total 8.20").amount.value == "8.20")
        precondition(slip("TOTAL 8.21", "Round off -0.01", "Net amount 8.20").amount.value == "8.20")
        precondition(slip("TOTAL 8.20", "Cash 10.00", "Amount due 0.00").amount.value == "8.20")
        precondition(slip("TOTAL 8.20", "Total paid 10.00", "CHANGE 1.80").amount.value == "8.20")
        precondition(slip("GST included in total 1.75").amount.value.isEmpty)
        precondition(slip("NORD SARL(123456 A)").merchant.value == "NORD SARL")
        let ambiguous = slip("TEL 12.05.21", "5SOUS- TOTAL 8.00", "TOTAL 9.00", "TOTAL 10.00")
        precondition(ambiguous.date.value.isEmpty && ambiguous.amount.value.isEmpty && ambiguous.row.isEmpty)
        precondition(ambiguous.totals.map(\.value) == ["9.00", "10.00"])
        precondition(slip("TOTAL AFTER COUPONS 8.00", "TAX 0.80", "TOTAL 8.80").amount.value.isEmpty)
        let taxed = slip("GRAND TOTAL 54.20 TAX 4.20")
        precondition(taxed.amount.line == 0 && taxed.amount.value.isEmpty && taxed.totals.map(\.value) == ["54.20", "4.20"])

        let body = [10, 110].flatMap { x in
            stride(from: 40, to: 340, by: 15).map { CGRect(x: x, y: $0, width: 92, height: 12) }
        }
        var boxes = body
        boxes[4] = boxes[4].union(boxes.remove(at: 24))
        precondition(OCR.columns(boxes.reversed(), height: 380) == body)

        // The middle word wins from a different crop. Leave room to order it.
        let row = (0 ... 2).map { CGRect(x: 60 * $0, y: 0, width: 52, height: 15) }
        let sign = OCR.Line(local: row[0].union(row[2]), transform: .identity, confidence: 0.9,
                            text: "NEW YARK CITY", words: Array(zip(["NEW", "YARK", "CITY"], row)))
        let middle = OCR.Line(local: row[1], transform: .init(translationX: 5, y: 0), confidence: 0.99,
                              text: "YORK", words: [("YORK", row[1])])
        let words = OCR.signWords([sign, middle]).sorted { $0.box.minX < $1.box.minX }
        precondition(words.map(\.text) == ["NEW", "YORK", "CITY"])
        let faint = OCR.Line(local: row[1], transform: .identity, confidence: 0.86, text: "YORK", words: middle.words)
        var second = faint
        second.proposal = 1
        let votes: [Float] = [0.113, 0.109]
        precondition(OCR.signWords([faint, faint], weights: votes).isEmpty)
        precondition(OCR.signWords([faint, second], weights: votes).map(\.text) == ["YORK"])
        func word(_ text: String, _ score: Float) -> OCR.Line {
            OCR.Line(local: row[0], transform: .identity, confidence: score, text: text, words: [(text, row[0])])
        }
        let id = word("qÉ7-", 0.96)
        precondition(OCR.signWords([id, id], weights: [0.18, 0.13, -0.44]).map(\.text) == [id.text])
        var signal = word(id.text, 0.75)
        let calibrated: [Float] = [0.15, 0.11, -0.59]
        signal.letters = [0.75, 0.75, 0.75, 0.75]
        precondition(OCR.signWords([signal], weights: calibrated, glyphs: true).count == 1)
        signal.letters = [0.45, 0.85, 0.85, 0.85]
        precondition(OCR.signWords([signal], weights: calibrated, glyphs: true).isEmpty)
        var rank = calibrated + Array(repeating: Float(0), count: 81)
        rank[4] = 1; rank[10] = 0.1
        precondition(OCR.signWords([signal], weights: rank, glyphs: true).isEmpty)
        signal.clarity = 1
        precondition(OCR.signWords([signal], weights: rank, glyphs: true).first?.text == signal.text)
        let lower = word("qé7-", 0.65)
        precondition(OCR.signWords([signal, lower], weights: calibrated, glyphs: true).map(\.text) == [id.text])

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

        let label = try await reader.read(crop, field: true)
        precondition(label.lines.map(\.text) == ["Bureau 421"])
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
