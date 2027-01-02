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
    private static let payable = #/^PAYABLE\b(?!.*%)|\bGR *AND *TOTAL\b|(?:NET *|\b)[ÀA] *PAYER|AMOUNT (?:DUE|PAYABLE|TO BE PAID)|TOTAL (?:DUE|PAYABLE|TTC)|BALANCE DUE|MONTANT (?:[ÀA]\b|TTC)/#
    private static let total = #/\b(?:[TI][O0][TF][ A-Z]?[AE][LI1]|TOTL|TOTA L)\b/#
    private static let card = #/^(?:\([^)]+\) *)?(?:CARD|VISA|MASTERCARD|CARTE|CREDIT|DEBIT)\b/#
    private static let payment = #/^(?:(?:TOTAL )?(?:CASH|TUNAI|PAYMENT|TENDERED|PAID|ESP[ÈE]CES)|CHANGE|KEMBALI|RENDU|CARTE|CARD|VISA|MASTERCARD|TAX CODE|(?:GST|VAT|TAX) SUMMARY)\b/#
    private static let price = #/(?:^|[^\d.,A-Z/]|\b[A-Z]{2,3}(?!O))([-−]?(?:[0-9O]{1,3}(?:[ ,.'’][0-9O]{3})+|[0-9O]+)[.,] ?[0-9O]{2})(?!\d|[.,]\d|\s*%)/#
    private static let grouped = #/(?:^|\s)([-−]?[1-9]\d{0,2}(?:[.,]\d{3})+)$/#
    private static let units = #/(?:^|\b(?:RP|IDR|VND|KRW) *[:.]? *)(\d{1,3}(?:[., ]\d{3})+|\d{4,})$/#

    private static let change = #/^(?:CASH )?(?:CHANGE|KEMBALI|RENDU)\b/#
    private static let cash = #/^(?:TOTAL )?(?:CASH|TUNAI|PAYMENT|TENDERED|PAID|ESP[ÈE]CES)\b/#
    private static let rounding = #/^(?:(?:CASH )?ROUND(?:ING|ED)?|RND|ARRONDI)\b/#
    private static let unitMark = #/\b(?:RP|IDR|VND|KRW)\b/#
    private static let detached = #/^[0-9]{1,3}$/#
    private static let decimalPrice = #/^\d+(?:[.,'’]\d{3})*[.,]\d{2}$/#
    private static let charge = #/^(?:GST|TAX|VAT|TVA|FEE)\b(?! *INCL)/#
    private static let zero = #/^[-−]?0[.,]00$/#
    private static let net = #/^NETT?\b/#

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
        let entries = order.compactMap { i -> (line: Int, value: Int)? in
            guard let match = upper[i].firstMatch(of: Self.grouped), let value = Int(match.1.filter(\.isNumber)) else { return nil }
            return (i, match.1.first?.isNumber == true ? value : -value)
        }
        // Quantities can use decimals on receipts priced in whole units.
        let decimals = entries.count < 2 ? 0 : upper.count { $0.contains(Self.price) }
        let mixed = decimals > 0 && entries.count >= max(3, 2 * decimals)
        let wholeUnits = mixed || (decimals == 0 && entries.count >= 2)
        let currency = wholeUnits ? Self.grouped : Self.price
        func prices(near i: Int) -> [Field] {
            var prices = [Field]()
            let label = boxes[i]
            let whole = upper[i].contains(Self.unitMark)
            let pattern = whole ? Self.units : currency
            for j in order {
                let box = boxes[j]
                guard box.midX >= label.midX, abs(box.midY - label.midY) < (box.height + label.height) * (mixed ? 0.33 : 0.25)
                else { continue }
                // A detached digit can be the missing first digit of the amount.
                let s = upper[j]
                if j != i, s.contains(Self.exclude) || s.contains(Self.payment) || s.contains(Self.detached) { return [] }
                for match in s.matches(of: pattern) where !wholeUnits || match.1.first?.isNumber == true {
                    let raw = String(match.1)
                    let value = whole ? raw : raw.replacing("O", with: "0").replacing(" ", with: "")
                    let check = whole || wholeUnits || upper[i].contains("ANDTOTAL") || raw.contains("O") || raw.dropLast(3).contains(" ")
                        || lines[i].confidence < (upper[i].contains(Self.payable) ? 0.9 : 0.95) || lines[j].confidence < 0.95
                        || lines[i].revised || lines[j].revised || lines[j].weakDigit
                    prices.append(Field(line: j, value: value, inferred: check))
                }
            }
            return prices
        }
        var issued: Field?, alternate: Field?
        var amounts: [Field] = []
        var priority = 0
        var totalY = -CGFloat.infinity
        var paid = false, rounded = false
        for i in order {
            let s = upper[i]
            if issued == nil,
               let (date, monthFirst) = s.matches(of: Self.calendarDate).lazy.compactMap({ Self.issueDate($0.1) }).first,
               !s.contains(Self.nonDate) {
                let check = monthFirst || !s.contains(date) || lines[i].confidence < 0.9 || lines[i].revised || lines[i].weakDigit
                let field = Field(line: i, value: date, inferred: check)
                if !monthFirst { issued = field }
                else if alternate == nil { alternate = field }
            }
            guard !paid, s.contains(where: \.isLetter) else { continue }
            if priority > 0, s.contains(Self.rounding) {
                // Keep the earlier total only for an explicit zero adjustment.
                rounded = true
                let delta = prices(near: i)
                if delta.count != 1 || !delta[0].value.contains(Self.zero) {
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
            // A later total can include this charge. A tax breakdown alone should not erase the printed total.
            if mixed, priority == 2, s.contains(Self.charge), !s.contains(Self.exclude) { priority = 1 }
            let rank: Int
            if s.contains(Self.payable) { rank = 3 }
            else if s.contains(Self.total) || (rounded && s.contains(Self.net)) { rank = rounded ? 3 : 2 }
            else if s == "AMOUNT" || s.hasPrefix("AMT DUE") || s.hasPrefix("NET ") { rank = 1 }
            else { continue }
            guard rank >= priority, !s.contains(Self.exclude) else { continue }
            totalY = boxes[i].midY
            // A missing grand total must not silently fall back to a lesser amount.
            if rank > priority { amounts = []; priority = rank }
            for price in prices(near: i) where !amounts.contains(where: { $0.value == price.value }) {
                amounts.append(price)
            }
        }
        // Compare amounts only within the receipt's currency format.
        func minorUnits(_ price: Field) -> Int? {
            let digits = price.value
            let valid = wholeUnits ? digits.wholeMatch(of: Self.units) != nil : digits.contains(Self.decimalPrice)
            guard valid else { return nil }
            return Int(digits.filter(\.isNumber))
        }
        // Confirm a printed price with cash minus change. Keep an explicit amount due.
        let cards = order.filter { upper[$0].contains(Self.card) }.flatMap { prices(near: $0) }
        let change = order.filter { upper[$0].contains(Self.change) }
        var cashDue: Int?
        if cards.isEmpty, change.count == 1, let j = change.first {
            let cash = order.filter {
                boxes[$0].midY > totalY && boxes[$0].midY < boxes[j].midY && upper[$0].contains(Self.cash)
            }.flatMap { prices(near: $0) }
            let back = prices(near: j)
            if cash.count == 1, back.count == 1, let i = cash[0].line,
               let paid = minorUnits(cash[0]), let returned = minorUnits(back[0]), paid > returned {
                let due = paid - returned
                cashDue = due
                let weak = priority < 3 && amounts.count == 1 && amounts[0].inferred
                if amounts.isEmpty || (weak && minorUnits(amounts[0]) != due) {
                    for k in order.reversed() where boxes[k].maxY < boxes[i].midY {
                        if boxes[i].minY - boxes[k].maxY > 5 * max(boxes[i].height, boxes[k].height) { break }
                        if upper[k].contains(Self.exclude) { continue }
                        let text = upper[k].drop(while: { $0.isLetter || $0.isWhitespace })
                        let values = text.matches(of: currency).map { Field(line: k, value: String($0.1), inferred: true) }
                        if values.count == 1, minorUnits(values[0]) == due {
                            amounts = values
                            break
                        }
                    }
                    if amounts.isEmpty, priority > 0, returned == 0 {
                        amounts = [Field(line: cash[0].line, value: cash[0].value, inferred: true)]
                    }
                } else if amounts.count > 1, priority < 3, var match = amounts.first(where: { minorUnits($0) == due }) {
                    match.inferred = true
                    amounts = [match]
                } else if amounts.count == 1, minorUnits(amounts[0]) != due {
                    amounts[0].inferred = true
                }
            }
        }
        if amounts.count == 1, !amounts[0].inferred, let total = minorUnits(amounts[0]),
           cards.contains(where: { minorUnits($0) != total }) {
            amounts[0].inferred = true
        }
        // Check ambiguous totals against a repeat, preceding charges or cash minus change.
        if decimals > 0, amounts.count == 1,
           let line = amounts[0].line, let digits = amounts[0].value.wholeMatch(of: Self.units),
           let total = Int(digits.1.filter(\.isNumber)), !entries.contains(where: { $0.line != line && $0.value == total }) {
            var remaining = Decimal(total)
            for entry in entries.reversed() where boxes[entry.line].minY < boxes[line].minY {
                remaining -= Decimal(entry.value)
                if remaining <= 0 { break }
            }
            // One payment label may be unreadable. Require the other on the matching row.
            let i = entries.prefix { boxes[$0.line].minY <= boxes[line].minY }.count
            func labelled(_ j: Int, _ label: Regex<Substring>) -> Bool {
                order.contains { abs(boxes[$0].midY - boxes[entries[j].line].midY) < boxes[$0].height && upper[$0].contains(label) }
            }
            let match = cards.isEmpty && cashDue == nil && i + 1 < entries.count && entries[i + 1].value > 0 &&
                Decimal(entries[i].value) - Decimal(entries[i + 1].value) == Decimal(total) &&
                (labelled(i + 1, Self.change) || (labelled(i, Self.cash) && !labelled(i + 1, Self.charge)))
            if remaining != 0 && cashDue != total && !match { amounts.removeAll() }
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
