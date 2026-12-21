// SPDX-License-Identifier: Apache-2.0
import CoreGraphics
import Foundation

struct Receipt: Equatable {
    struct Field: Equatable {
        var line: Int?
        var value = ""
        var inferred = false
    }

    private static let nonName = #/INVOICE|RECEIPT|TICKET|TEL\b|GST|THANK YOU|DUPLICATE/#
    private static let suffix = #/\b(SDN|BHD|ENTERPRISE|LTD|INC|SAS|SARL|EURL|LLC)\b/#
    private static let registration = #/\s+\(?\d{5,}-[A-Za-z]\)?$/#
    private static let calendarDate = #/(?:^|[^\d])([0-9O]{4}[.\/-][0-9O]{1,2}[.\/-][0-9O]{1,2}|[0-9O]{1,2}(?:[.\/-][0-9O]{1,2}[.\/-]|[.\/ -][A-ZÉÛ]{3}[.\/ -])(?:[0-9O]{4}|[0-9O]{2}))(?!\d)/#
    private static let exclude = #/SUB|SOUS|EXC|SAVING|PROMO|DISCOUNT|REMISE|CHANGE|(?:GST|TAX|TVA) (?:PAYABLE|TOTAL)|TOTAL (?:TAX|TVA|GST|ITEM|QTY)|TAXABLE/#
    private static let payable = #/GRAND TOTAL|NET [ÀA] PAYER|AMOUNT (?:DUE|PAYABLE|TO BE PAID)|TOTAL TTC|TOTAL DUE|BALANCE DUE|MONTANT [ÀA]/#
    private static let total = #/\b(?:[TI][O0]T[ A-Z]?[AE][LI1]|TOTL|TOTA L)\b/#
    private static let inclusive = #/INCL|WITH (?:TAX|GST)|INC\.? GST|GROSS/#
    private static let payment = #/^(?:CASH|CHANGE|TENDERED|PAID|RENDU|CARTE|CARD|VISA|MASTERCARD|TAX CODE)\b/#
    private static let price = #/(?:^|[^\d.,])([-−]?(?:[0-9O]{1,3}(?:[ ,.'’][0-9O]{3})+|[0-9O]+)[.,] ?[0-9O]{2})(?!\d)/#

    var merchant: Field
    var date: Field
    var amount: Field
    let totals: [Field]

    var row: String {
        guard !date.inferred, !amount.inferred else { return "" }
        let fields = [merchant, date, amount].map { $0.value.split(whereSeparator: \.isWhitespace).joined(separator: " ") }
        return fields.contains("") ? "" : fields.joined(separator: "\t")
    }

    init(_ lines: [OCR.Line]) {
        let order = lines.indices.sorted { lines[$0].box.minY < lines[$1].box.minY }
        let text = lines.map { $0.text.trimmingCharacters(in: .whitespaces) }
        let upper = text.map { $0.uppercased() }
        let names = order.prefix(7).filter { i in
            let s = upper[i]
            return s.filter(\.isLetter).count >= 3 && !s.contains(Self.nonName)
        }
        let shop = names.first { upper[$0].contains(Self.suffix) } ?? names.first
        merchant = shop.map { i in
            let name = text[i].replacing(Self.registration, with: "")
            return Field(line: i, value: name)
        } ?? Field()
        var issued: Field?, alternate: Field?
        var amounts: [Field] = []
        var priority = 0
        var paid = false, rounded = false
        for i in order {
            let s = upper[i]
            if issued == nil, !s.contains("EXP"), let (date, monthFirst) = Self.issueDate(s) {
                let check = monthFirst || !s.contains(date) || lines[i].confidence < 0.9
                let field = Field(line: i, value: date, inferred: check)
                if !monthFirst { issued = field }
                else if alternate == nil { alternate = field }
            }
            if s.contains(Self.payment), !amounts.isEmpty { paid = true }
            if s.contains("ROUND") || s.contains("ARRONDI") { rounded = true }
            guard !s.contains(Self.exclude) else { continue }
            let rank: Int
            if s.contains(Self.payable) { rank = 4 }
            else if s.contains(Self.total) { rank = rounded ? 4 : s.contains(Self.inclusive) ? 3 : 2 }
            else if s == "AMOUNT" || s.hasPrefix("AMT DUE") || s.hasPrefix("NET ") { rank = 1 }
            else { continue }
            guard rank >= priority, !paid || s.contains(Self.payable) else { continue }
            let label = lines[i].box
            let row = order.filter { j in
                let box = lines[j].box
                return box.midX >= label.midX && abs(box.midY - label.midY) < max(box.height, label.height) * 0.6
            }
            for j in row.sorted(by: { lines[$0].box.maxX > lines[$1].box.maxX }) {
                guard let match = upper[j].matches(of: Self.price).last else { continue }
                let raw = String(match.1)
                let value = raw.replacingOccurrences(of: "O", with: "0").replacingOccurrences(of: " ", with: "")
                if rank > priority { amounts = []; priority = rank }
                if !amounts.contains(where: { $0.value == value }) {
                    amounts.append(Field(line: j, value: value, inferred: raw.contains("O") || lines[j].confidence < 0.95))
                }
                break
            }
        }
        date = issued ?? alternate ?? Field()
        totals = amounts
        amount = amounts.count == 1 ? amounts[0] : Field()
    }

    private static func issueDate(_ s: String) -> (String, Bool)? {
        guard let match = s.firstMatch(of: calendarDate) else { return nil }
        let raw = match.1
        let parts = raw.split { "-./ ".contains($0) }
        guard parts.count == 3, let separator = raw.first(where: { "-./ ".contains($0) }) else { return nil }
        let digits = parts.map { $0.replacingOccurrences(of: "O", with: "0") }
        let yearFirst = digits[0].count == 4
        guard let day = Int(digits[yearFirst ? 2 : 0]), (1 ... 31).contains(day) else { return nil }
        let months = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC FÉV AVR MAI AOÛ DÉC"
        if parts[1].count == 3 {
            guard months.split(separator: " ").contains(parts[1]) else { return nil }
            return ([digits[0], String(parts[1]), digits[2]].joined(separator: String(separator)), false)
        }
        // Keep the printed order. A month-first fallback cannot displace an existing day-first date.
        guard let middle = Int(digits[1]), let year = Int(digits[yearFirst ? 0 : 2]) else { return nil }
        let monthFirst = middle > 12
        let date = DateComponents(year: year < 100 ? 2000 + year : year,
                                  month: monthFirst ? day : middle, day: monthFirst ? middle : day)
        guard !(monthFirst && yearFirst), date.isValidDate(in: Calendar(identifier: .gregorian)) else { return nil }
        return (digits.joined(separator: String(separator)), monthFirst)
    }
}
