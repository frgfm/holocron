// SPDX-License-Identifier: Apache-2.0

import AVFoundation
import PDFKit
import PhotosUI
import SwiftUI
import VisionKit

@main
struct HolocronApp: App {
    var body: some Scene {
        WindowGroup { Scanner() }
    }
}

enum Source {
    case snap(Data)
    case frozen(ResultPage)
    case photo(PhotosPickerItem)
    case scan(VNDocumentCameraScan)
}

private struct Scanner: View {
    @State private var reader = Reader()
    @State private var live = false
    @State private var source: Source?
    var body: some View {
        Group {
            if let source {
                Review(reader: reader, source: source) { self.source = nil }
            } else {
                Capture(reader: reader, live: $live) { source = $0 }
            }
        }
        .background(Color(white: 0.045).ignoresSafeArea())
        .preferredColorScheme(.dark)
        .task { await reader.warmUp() }
    }
}

private struct Review: View {
    private enum Tab: String { case page = "Page", text = "Text", codes = "Codes", receipt = "Receipt" }

    let reader: Reader
    let source: Source
    let close: () -> Void
    @State private var receipt = Receipt([])
    @State private var index = 0
    @State private var page: ResultPage?
    @State private var whole: ResultPage?
    @State private var receiptOverride: Bool?
    @State private var choosing = false
    @State private var crop: CGImage?
    @State private var edited: String?
    @State private var tab = Tab.page
    @State private var error: String?
    @State private var copied = false
    @State private var bodyOnly = false
    @State private var boxes = true
    @State private var revision = 0
    @State private var selection: Int?
    @State private var selectedCode: Barcode?
    @State private var reading: Barcode?
    @State private var decoded: String?

    var body: some View {
        let hasReceipt = crop == nil && (page?.isReceipt == true || (receipt.date.line != nil && !receipt.totals.isEmpty))
        let lines = page?.lines.filter { hasReceipt || !bodyOnly || ($0.role != "header" && $0.role != "footer") } ?? []
        let codes = page?.codes ?? []
        let tabs: [Tab] = [.page, .text] + (hasReceipt ? [.receipt] : []) + (codes.isEmpty ? [] : [.codes])
        let showCodes = tab == .page && lines.isEmpty && !codes.isEmpty && selectedCode == nil
        let readCode = selectedCode != nil && (decoded ?? "").isEmpty
        let plate = lines.count == 1 && lines[0].role == "plate"
        let review = (crop != nil || plate) && tab == .page && (selection == nil || lines.count == 1) && selectedCode == nil
        let copy: (label: String, value: String) = if tab == .receipt {
            ("Copy expense", receipt.row)
        } else if selectedCode != nil {
            ("Copy code", decoded ?? "")
        } else if !review, let selection, lines.indices.contains(selection) {
            (lines[selection].role == "plate" ? "Copy plate" : "Copy line", lines[selection].text)
        } else {
            (plate ? "Copy plate" : "Copy text", edited ?? lines.map(\.text).joined(separator: "\n"))
        }
        let paste = { (options: [UIPasteboard.OptionsKey: Any]) in
            UIPasteboard.general.setItems([["public.utf8-plain-text": copy.value]], options: options)
            copied = true
        }
        VStack(spacing: 12) {
            HStack {
                Button { if crop != nil { restart() } else { close() } } label: {
                    Label(crop == nil ? "Camera" : "Whole image", systemImage: "chevron.left").frame(minHeight: 44)
                }
                Spacer()
                if case let .scan(scan) = source, scan.pageCount > 1, crop == nil {
                    Button { index -= 1 } label: {
                        Image(systemName: "chevron.left").frame(width: 36, height: 44)
                    }.disabled(index == 0)
                        .accessibilityLabel("Previous page")
                    Text("\(index + 1)/\(scan.pageCount)").monospacedDigit().font(.caption)
                    Button { index += 1 } label: { Image(systemName: "chevron.right").frame(
                        width: 36,
                        height: 44
                    ) }.disabled(index + 1 == scan.pageCount).accessibilityLabel("Next page")
                }
                if tab == .page, page != nil, crop == nil {
                    Button { choosing.toggle(); selection = nil; selectedCode = nil } label: {
                        Image(systemName: choosing ? "xmark" : "viewfinder").frame(width: 44, height: 44)
                    }.accessibilityLabel(choosing ? "Cancel selection" : "Select area")
                }
                Menu {
                    if tab != .codes, !choosing, !copy.value.isEmpty, !showCodes, !readCode {
                        Button("Copy across devices", systemImage: "laptopcomputer.and.iphone") {
                            paste([.expirationDate: Date().addingTimeInterval(120)])
                        }
                    }
                    if tab == .page { Toggle("Show highlights", isOn: $boxes) }
                    if !hasReceipt, tab != .codes, edited == nil { Toggle("Hide headers and footers", isOn: $bodyOnly) }
                    Divider()
                    if crop == nil, page != nil || error != nil {
                        if receiptOverride != false || error != nil {
                            Button("Read full page", systemImage: "doc") { restart(receipt: false) }
                        }
                        if page?.isReceipt != true {
                            Button("Extract expense", systemImage: "receipt") { restart(receipt: true) }
                        }
                    }
                    Button("Run again", systemImage: "arrow.clockwise") { restart(crop) }
                } label: { Image(systemName: "ellipsis").frame(width: 44, height: 44) }
                    .accessibilityLabel("Page options")
            }.font(.headline)
            Group {
                if let error {
                    ContentUnavailableView("Unable to read image", systemImage: "exclamationmark.triangle",
                                           description: Text(error))
                } else if let page {
                    if tab == .receipt {
                        expense(page)
                    } else if tab == .codes {
                        codeList(codes, in: page.image)
                    } else if tab == .text, let edited {
                        ScrollView { Text(verbatim: edited).textSelection(.enabled).padding() }
                    } else if tab == .text, lines.isEmpty {
                        Text(page.dense ? OCR.Failure.dense.localizedDescription : "No text found")
                            .foregroundStyle(.secondary)
                    } else if tab == .text {
                        Reconstruction(image: page.image, lines: lines).id(bodyOnly)
                    } else {
                        Proof(image: page.image, lines: lines, codes: codes, boxes: boxes, decoded: decoded,
                              selection: $selection, selectedCode: $selectedCode, choosing: choosing) { restart($0) }
                    }
                } else { ProgressView("Reading on device…").tint(Color.pruneLight) }
            }.clipShape(RoundedRectangle(cornerRadius: 8)).frame(maxWidth: .infinity, maxHeight: .infinity)
            if review && !choosing && !lines.isEmpty {
                HStack {
                    Image(systemName: "pencil").foregroundStyle(.secondary)
                    TextField("Check text", text: Binding(get: { copy.value }, set: { edited = $0; copied = false }),
                              axis: .vertical)
                        .font(.body.monospaced()).autocorrectionDisabled().textInputAutocapitalization(.never)
                        .lineLimit(1 ... 4).accessibilityLabel("Edit text to copy")
                }.padding(14).background(Color(white: 0.11), in: RoundedRectangle(cornerRadius: 12))
            }
            HStack(spacing: 14) {
                ForEach(tabs, id: \.self) { mode in
                    Button(mode.rawValue) { tab = mode; choosing = false; selection = nil; selectedCode = nil; copied = false }
                        .font(.body.weight(.medium)).frame(minWidth: 44, minHeight: 44)
                        .foregroundStyle(Color.white.opacity(tab == mode ? 1 : 0.6))
                        .overlay(alignment: .bottom) {
                            if tab == mode { Capsule().fill(Color.pruneLight).frame(height: 2) }
                        }
                        .accessibilityAddTraits(tab == mode ? .isSelected : [])
                }
                Spacer(minLength: 0)
                if let page {
                    let symbols = tab == .codes || showCodes || selectedCode != nil
                    let n = symbols ? codes.count : lines.count
                    let count = "\(n) \(symbols ? "code" : "line")\(n == 1 ? "" : "s")"
                    Text(hasReceipt ? "\(page.ms) ms" : "\(count)  ·  \(page.ms) ms")
                        .font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary)
                        .lineLimit(1).minimumScaleFactor(0.75)
                }
            }
            if choosing {
                Text("Drag around the text to read.").frame(height: 54)
            } else if tab != .codes {
                Button {
                    if showCodes { tab = .codes; return }
                    if readCode { reading = selectedCode; return }
                    paste([.localOnly: true])
                } label: {
                    Group {
                        if reading != nil { ProgressView() }
                        else if readCode { Label("Read code", systemImage: "viewfinder") }
                        else if showCodes { Label("Show codes", systemImage: "barcode.viewfinder") }
                        else { Label(copied ? "Copied" : copy.label, systemImage: copied ? "checkmark" : "doc.on.doc") }
                    }
                    .font(.headline).frame(maxWidth: .infinity, minHeight: 54)
                    .foregroundStyle(.white).background(Color.prune, in: RoundedRectangle(cornerRadius: 14))
                }
                .disabled(page == nil || reading != nil || decoded == "" || (copy.value.isEmpty && !readCode && !showCodes))
                .sensoryFeedback(.success, trigger: copied) { _, value in value }
            }
        }
        .padding(.horizontal, 18).padding(.bottom, 10).buttonStyle(.plain)
        .onChange(of: bodyOnly) { copied = false; selection = nil; edited = nil }
        .onChange(of: selection) { copied = false }
        .onChange(of: receipt) { copied = false }
        .onChange(of: selectedCode) { copied = false; reading = nil; decoded = nil }
        .onChange(of: index) { restart() }
        .task(id: reading) {
            guard let code = reading, code == selectedCode, let page else { return }
            let value = await code.decode(in: page.image)
            guard !Task.isCancelled, code == selectedCode else { return }
            decoded = value ?? ""
            reading = nil
        }
        .task(id: copied) {
            if copied { try? await Task.sleep(for: .seconds(1.7)); if !Task.isCancelled { copied = false } }
        }
        .task(id: revision) {
            do {
                let result: ResultPage
                if let crop { result = try await reader.read(crop, field: true) }
                else if let whole { page = whole; self.whole = nil; return }
                else {
                    result = switch source {
                    case let .frozen(frame): revision == 0 ? frame : try await reader.read(frame.image, receipt: receiptOverride)
                    case let .snap(data): try await reader.run(data, receipt: receiptOverride)
                    case let .photo(photo): try await reader.run(photo.loadTransferable(type: Data.self), receipt: receiptOverride)
                    case let .scan(scan):
                        try await reader.run(scan.imageOfPage(at: index).jpegData(compressionQuality: 0.97), receipt: receiptOverride)
                    }
                }
                guard !Task.isCancelled else { return }
                if crop == nil { receipt = Receipt(result.lines) }
                if receiptOverride == true { tab = .receipt }
                page = result
            } catch let cause {
                if !Task.isCancelled { error = cause.localizedDescription }
            }
        }
    }

    private func expense(_ page: ResultPage) -> some View {
        func field(_ name: String, _ binding: Binding<Receipt.Field>) -> some View {
            let value = binding.wrappedValue
            return VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(name).foregroundStyle(.secondary)
                    Spacer()
                    if value.inferred {
                        Button("Confirm digits", systemImage: "checkmark.circle") { binding.inferred.wrappedValue = false }
                            .accessibilityLabel("Confirm \(name.lowercased())").foregroundStyle(.orange)
                    }
                    if name == "Total", receipt.totals.count > 1 {
                        Menu("Choose amount") {
                            ForEach(receipt.totals, id: \.value) { total in
                                Button(total.value) { receipt.amount = total }
                            }
                        }.foregroundStyle(Color.pruneLight)
                    }
                }.font(.subheadline)
                TextField("Enter \(name.lowercased())", text: Binding(get: { binding.value.wrappedValue }, set: {
                    binding.value.wrappedValue = $0
                    binding.inferred.wrappedValue = false
                }))
                .accessibilityLabel(name).autocorrectionDisabled().textInputAutocapitalization(.never)
                .font(name == "Total" ? .title.bold() : .title3.weight(.medium))
                if let i = value.line {
                    let line = page.lines[i].box
                    let box = name == "Total" ? CGRect(x: 0, y: line.minY, width: CGFloat(page.image.width), height: line.height) : line
                    if let crop = page.image.cropping(to: box.insetBy(dx: -6, dy: -4).integral) {
                        Button { tab = .page; selection = i } label: {
                            HStack {
                                Image(decorative: crop, scale: 1, orientation: page.lines[i].transform.a == -1 ? .down : .up)
                                    .resizable().scaledToFit()
                                    .frame(maxHeight: 40).clipShape(RoundedRectangle(cornerRadius: 3))
                                Spacer(minLength: 10)
                                Image(systemName: "scope").foregroundStyle(Color.pruneLight)
                            }.frame(minHeight: 44).contentShape(Rectangle())
                        }.accessibilityLabel("Show \(name.lowercased()) on page")
                    }
                }
            }
        }
        return ScrollView {
            VStack(spacing: 18) {
                field("Merchant", $receipt.merchant)
                Divider()
                field("Date", $receipt.date)
                Divider()
                field("Total", $receipt.amount)
            }.padding(.vertical, 12)
        }.scrollDismissesKeyboard(.interactively)
    }

    private func codeList(_ codes: [Barcode], in image: CGImage) -> some View {
        List(codes.indices, id: \.self) { index in
            let code = codes[index]
            Button { tab = .page; selectedCode = code } label: {
                HStack(spacing: 14) {
                    if let crop = image.cropping(to: code.cropRect(in: image)) {
                        Image(decorative: crop, scale: 1).resizable().scaledToFit().frame(width: 96, height: 72)
                    }
                    Text(code.type).font(.headline)
                    Spacer(minLength: 0)
                    Image(systemName: "scope").foregroundStyle(.secondary)
                }.padding(.vertical, 8).contentShape(Rectangle())
            }.accessibilityHint("Show on page")
        }.listStyle(.plain)
    }

    private func restart(_ area: CGImage? = nil, receipt override: Bool? = nil) {
        if area != nil, crop == nil { whole = page }
        receiptOverride = override
        crop = area
        if area != nil { bodyOnly = false }
        edited = nil
        choosing = false
        if tab == .codes || tab == .receipt { tab = .page }
        if whole == nil { receipt = Receipt([]) }
        error = nil; page = nil; copied = false; selection = nil; selectedCode = nil; revision += 1
    }
}

// A one-page, in-memory PDF keeps glyphs selectable and sharp at any zoom.
private struct Reconstruction: UIViewRepresentable {
    let image: CGImage
    let lines: [OCR.Line]

    func makeUIView(context _: Context) -> PDFView {
        let bounds = CGRect(x: 0, y: 0, width: image.width, height: image.height)
        let data = UIGraphicsPDFRenderer(bounds: bounds).pdfData { renderer in
            renderer.beginPage()
            let cg = renderer.cgContext
            for line in lines {
                let font = UIFont.systemFont(ofSize: 24, weight: line.role == "title" ? .semibold : .regular)
                let runs = line.words.enumerated().map { i, word in
                    let text = word.text + (i + 1 < line.words.count ? " " : "")
                    let string = NSAttributedString(string: text, attributes: [
                        .font: font, .foregroundColor: UIColor.black,
                    ])
                    let run = CTLineCreateWithAttributedString(string)
                    return (run, CTLineGetBoundsWithOptions(run, .useGlyphPathBounds), word.box)
                }
                // Fit words horizontally but share a baseline and vertical scale across the line.
                let glyphs = runs.reduce(CGRect.null) { $0.union($1.1) }
                guard glyphs.height > 0 else { continue }
                cg.saveGState()
                cg.concatenate(line.transform)
                // Keep the line's angle, but make reflected print readable.
                if line.mirrored {
                    cg.translateBy(x: 2 * line.local.midX, y: 0)
                    cg.scaleBy(x: -1, y: 1)
                }
                for (run, ink, word) in runs where ink.width > 0 && word.width > 0 {
                    let margin = min(word.height * 0.035, word.width * 0.04)
                    let box = word.insetBy(dx: margin, dy: 0)
                    let sy = min(box.height / glyphs.height, line.local.height / font.lineHeight)
                    cg.saveGState()
                    cg.translateBy(x: box.minX, y: box.midY + glyphs.midY * sy)
                    cg.scaleBy(x: box.width / ink.width, y: -sy)
                    cg.textMatrix = .identity
                    cg.textPosition = CGPoint(x: -ink.minX, y: 0)
                    CTLineDraw(run, cg)
                    cg.restoreGState()
                }
                cg.restoreGState()
            }
        }
        let view = PDFView()
        view.backgroundColor = .clear
        view.displayMode = .singlePage
        view.displaysPageBreaks = false
        view.pageShadowsEnabled = false
        view.document = PDFDocument(data: data)
        view.autoScales = true
        return view
    }

    func updateUIView(_: PDFView, context _: Context) {}
}

private struct Proof: View {
    let image: CGImage
    let lines: [OCR.Line]
    let codes: [Barcode]
    let boxes: Bool
    let decoded: String?
    @Binding var selection: Int?
    @Binding var selectedCode: Barcode?
    let choosing: Bool
    let read: (CGImage) -> Void
    @GestureState private var area: CGRect?

    private var preview: (text: String, box: CGRect)? {
        if let code = selectedCode {
            let detail = decoded.map { $0.isEmpty ? "Couldn’t read this code" : $0 }
            return (detail ?? code.type, code.path.boundingBox)
        }
        guard let selection, lines.indices.contains(selection) else { return nil }
        return (lines[selection].text, lines[selection].box)
    }

    var body: some View {
        Image(decorative: image, scale: 1).resizable().aspectRatio(contentMode: .fit)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .overlay {
                GeometryReader { geo in
                    let size = geo.size
                    let highlights = Highlights(lines: lines, size: CGSize(width: image.width, height: image.height),
                                                selection: selection, boxes: boxes, codes: codes, selectedCode: selectedCode)
                    let transform = highlights.transform(in: size)
                    let s = transform.a
                    let drag = DragGesture(minimumDistance: 0)
                        .updating($area) { value, area, _ in
                            if choosing { area = CGRect(origin: value.startLocation, size: value.translation).standardized }
                        }
                        .onEnded { value in
                            guard choosing, s > 0 else { return }
                            let box = CGRect(origin: value.startLocation, size: value.translation).standardized
                                .intersection(CGRect(origin: .zero, size: highlights.size).applying(transform))
                            guard box.width > 8, box.height > 6,
                                  let crop = image.cropping(to: box.applying(transform.inverted()).integral) else { return }
                            read(crop)
                        }
                    highlights.opacity(choosing ? 0 : 1)
                        .overlay { if let area { Path(area).stroke(Color.pruneLight, lineWidth: 3) } }
                        .contentShape(Rectangle())
                        .gesture(drag.onChanged { value in
                            guard !choosing, s > 0 else { return }
                            let p = value.location.applying(transform.inverted())
                            if let code = codes.first(where: { $0.path.contains(p) }) {
                                selection = nil
                                selectedCode = code
                                return
                            }
                            let line = lines.indices.compactMap { i -> (Int, CGFloat)? in
                                let q = p.applying(lines[i].transform.inverted())
                                let bounds = lines[i].local
                                guard bounds.insetBy(dx: -8 / s, dy: -6 / s).contains(q) else { return nil }
                                return (i, abs(bounds.midY - q.y))
                            }.min { $0.1 < $1.1 }?.0
                            let code = line == nil ? codes.first { $0.contains(p, padding: 10 / s) } : nil
                            if line != nil || code != nil || value.translation == .zero { selection = line; selectedCode = code }
                        })
                    if let preview {
                        Text(verbatim: preview.text)
                            .font(.system(.title3)).minimumScaleFactor(0.75)
                            .lineLimit(5).padding(14).frame(maxWidth: .infinity)
                            .background(Color(white: 0.1), in: RoundedRectangle(cornerRadius: 8))
                            .padding(10).frame(
                                maxHeight: .infinity,
                                alignment: preview.box.applying(transform).midY < size.height / 2 ? .bottom : .top
                            )
                            .allowsHitTesting(false)
                    }
                }
            }
            .sensoryFeedback(.selection, trigger: selection)
            .accessibilityLabel(preview?.text ?? "Scanned page. Select Text to read the transcript.")
            .accessibilityHint(codes.isEmpty ? "" : "Select Codes to explore detected symbols.")
    }
}
