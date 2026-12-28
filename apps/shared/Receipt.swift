// SPDX-License-Identifier: Apache-2.0
import CoreGraphics
import Foundation

struct Receipt: Equatable {
    struct Field: Equatable {
        var line: Int?
        var value = ""
        var inferred = false
    }

    private static let nonName = #/\b(?:INVOICE|RECEIPT|TICKET|T[EÉ]L|GST|THANK YOU|DUPLICATE)\b/#
    private static let suffix = #/\b(SDN|BHD|ENTERPRISE|LTD|INC|SAS|SARL|EURL|LLC)\b/#
    private static let registration = #/(?:\s*\(|\s+)\d{5,}[ –—-]+[A-Za-z]\)?[.,]?$/#
    private static let nonDate = #/\b(?:EXP|EXPIRY|EXPIRATION|T[EÉ]L(?:[EÉ]PHONE)?|PHONE|FAX)\b|\d+(?:\.\d+){3}/#
    private static let months: [Substring: Int] = [
        "JAN": 1, "FEB": 2, "FÉV": 2, "MAR": 3, "APR": 4, "AVR": 4, "MAY": 5, "MAI": 5,
        "JUN": 6, "JUL": 7, "AUG": 8, "AOÛ": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12, "DÉC": 12,
    ]
    private static let calendarDate = #/(?:^|[^\d])([0-9O]{4}[.\/-][0-9O]{1,2}[.\/-][0-9O]{1,2}|[0-9O]{1,2}(?:[.\/-][0-9O]{1,2}[.\/-]|[.\/ -][A-ZÉÛ]{3}[.\/ -])(?:[0-9O]{4}|[0-9O]{2}))(?!\d)/#
    private static let exclude = #/(?:SUB|SOUS)(?:TOT|\b)|\b(?:ITEMS?|SB\.?) TOTAL|\b(?:EXC|EXCL|EXCLUDING|HT|CHANGE)\b|SAVING|PROMO|DISCOUNT|REMISE|(?:GST|TAX|TVA|VAT) (?:PAYABLE|TOTAL)|(?:TOTAL|NETT?) (?:TAX|TVA|GST|ITEM|QTY)|TAXABLE|INCLUDED IN TOTAL|TOTAL \S{1,4} SUP+L|^\(TOTAL INCLUDED/#
    private static let payable = #/^PAYABLE\b(?!.*%)|GR *AND TOTAL|(?:NET *|\b)[ÀA] *PAYER|AMOUNT (?:DUE|PAYABLE|TO BE PAID)|TOTAL (?:DUE|PAYABLE|TTC)|BALANCE DUE|MONTANT (?:[ÀA]\b|TTC)/#
    private static let total = #/\b(?:[TI][O0]T[ A-Z]?[AE][LI1]|TOTL|TOTA L)\b/#
    private static let payment = #/^(?:(?:TOTAL )?(?:CASH|TENDERED|PAID|ESP[ÈE]CES)|CHANGE|RENDU|CARTE|CARD|VISA|MASTERCARD|TAX CODE|(?:GST|VAT|TAX) SUMMARY)\b/#
    private static let price = #/(?:^|[^\d.,A-Z/]|\b[A-Z]{2,3}(?!O))([-−]?(?:[0-9O]{1,3}(?:[ ,.'’][0-9O]{3})+|[0-9O]+)[.,] ?[0-9O]{2})(?!\d|[.,]\d|\s*%)/#
    private static let units = #/(?:^|\b(?:RP|IDR|VND|KRW) *[:.]? *)(\d{1,3}(?:[., ]\d{3})+|\d{4,})$/#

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
        // Compare positions in reading direction while retaining the original line indices.
        let inverted = lines.allSatisfy { $0.transform.a == -1 && $0.transform.d == -1 }
        let boxes = lines.map { inverted ? $0.box.applying(CGAffineTransform(scaleX: -1, y: -1)) : $0.box }
        let order = lines.indices.sorted { boxes[$0].minY < boxes[$1].minY }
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
        func prices(near i: Int) -> [Field] {
            var prices = [Field]()
            let label = boxes[i]
            let whole = upper[i].contains(#/\b(?:RP|IDR|VND|KRW)\b/#)
            for j in order {
                let box = boxes[j]
                guard box.midX >= label.midX, abs(box.midY - label.midY) < (box.height + label.height) * 0.25
                else { continue }
                // A detached digit can be the missing first digit of the amount.
                let s = upper[j]
                if j != i, s.contains(Self.exclude) || s.contains(Self.payment) || s.contains(#/^[0-9]{1,3}$/#) { return [] }
                for match in s.matches(of: whole ? Self.units : Self.price) {
                    let raw = String(match.1)
                    let value = whole ? raw : raw.replacing("O", with: "0").replacing(" ", with: "")
                    let check = whole || raw.contains("O") || raw.dropLast(3).contains(" ")
                        || lines[i].confidence < (upper[i].contains(Self.payable) ? 0.9 : 0.95) || lines[j].confidence < 0.95
                    prices.append(Field(line: j, value: value, inferred: check))
                }
            }
            return prices
        }
        var issued: Field?, alternate: Field?
        var amounts: [Field] = []
        var priority = 0
        var paid = false, rounded = false
        for i in order {
            let s = upper[i]
            if issued == nil, !s.contains(Self.nonDate),
               let (date, monthFirst) = s.matches(of: Self.calendarDate).lazy.compactMap({ Self.issueDate($0.1) }).first {
                let check = monthFirst || !s.contains(date) || lines[i].confidence < 0.9
                let field = Field(line: i, value: date, inferred: check)
                if !monthFirst { issued = field }
                else if alternate == nil { alternate = field }
            }
            guard !paid else { continue }
            if priority > 0, s.contains(#/^(?:(?:CASH )?ROUND(?:ING|ED)?|ARRONDI)\b/#) {
                // Keep the earlier total only for an explicit zero adjustment.
                rounded = true
                let delta = prices(near: i)
                if delta.count != 1 || !delta[0].value.contains(#/^[-−]?0[.,]00$/#) {
                    amounts.removeAll()
                } else if delta[0].inferred {
                    for j in amounts.indices { amounts[j].inferred = true }
                }
                if !s.contains(Self.total) { continue }
            }
            if s.contains(Self.payment) {
                paid = priority > 0 || s.contains(Self.total) || s.contains("SUMMARY")
                continue
            }
            guard !s.contains(Self.exclude) else { continue }
            let rank: Int
            if s.contains(Self.payable) { rank = 3 }
            else if s.contains(Self.total) || (rounded && s.contains(#/^NETT?\b/#)) { rank = rounded ? 3 : 2 }
            else if s == "AMOUNT" || s.hasPrefix("AMT DUE") || s.hasPrefix("NET ") { rank = 1 }
            else { continue }
            guard rank >= priority else { continue }
            // A missing grand total must not silently fall back to a lesser amount.
            if rank > priority { amounts = []; priority = rank }
            for price in prices(near: i) where !amounts.contains(where: { $0.value == price.value }) {
                amounts.append(price)
            }
        }
        date = issued ?? alternate ?? Field()
        totals = amounts
        // Show the shared source while the user chooses between prices on one line.
        let first = amounts.first?.line
        let source = amounts.allSatisfy { $0.line == first } ? first : nil
        amount = amounts.count == 1 ? amounts[0] : Field(line: source)
    }

    private static func issueDate(_ raw: Substring) -> (String, Bool)? {
        let parts = raw.split { "-./ ".contains($0) }
        guard parts.count == 3, let separator = raw.first(where: { "-./ ".contains($0) }) else { return nil }
        let digits = parts.map { $0.count == 3 ? $0 : $0.replacing("O", with: "0") }
        let yearFirst = digits[0].count == 4
        let printedYear = digits[yearFirst ? 0 : 2]
        guard let day = Int(digits[yearFirst ? 2 : 0]), let middle = Int(digits[1]) ?? months[parts[1]],
              let year = Int(printedYear), printedYear.count == 2 || year >= 1000 else { return nil }
        let monthFirst = middle > 12
        let date = DateComponents(year: year < 100 ? 2000 + year : year,
                                  month: monthFirst ? day : middle, day: monthFirst ? middle : day)
        guard !(monthFirst && yearFirst), date.isValidDate(in: Calendar(identifier: .gregorian)) else { return nil }
        return (digits.joined(separator: String(separator)), monthFirst)
    }
}
