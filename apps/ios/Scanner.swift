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

struct ResultPage {
    let image: CGImage
    let lines: [OCR.Line]
    let ms: Int
}

actor Reader {
    // A rapid mode change can start another scan while the models are loading.
    private var loading: Task<OCR, Error>?
    private lazy var context = CIContext(options: [.cacheIntermediates: false])

    func run(_ data: Data?) async throws -> ResultPage {
        guard let data, let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true,
                  kCGImageSourceCreateThumbnailWithTransform: true,
                  kCGImageSourceThumbnailMaxPixelSize: 2560,
              ] as CFDictionary) else { throw OCR.Failure.image }
        return try await read(image)
    }

    func live(_ frame: CIImage) async throws -> ResultPage {
        let edge = max(frame.extent.width, frame.extent.height)
        let scale = min(1, 1920 / edge)
        let scaled = frame.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let image = context.createCGImage(scaled, from: scaled.extent, format: .RGBA8,
                                                colorSpace: CGColorSpaceCreateDeviceRGB(), deferred: false)
        else { throw OCR.Failure.image }
        // Keep the line coordinates in the same orientation as the preview.
        return try await read(image, straighten: false)
    }

    private func models() async throws -> OCR {
        if let loading { return try await loading.value }
        let task = Task { try await OCR(directory: Bundle.main.bundleURL) }
        loading = task
        do { return try await task.value }
        catch { loading = nil; throw error }
    }

    func read(_ image: CGImage, straighten: Bool = true) async throws -> ResultPage {
        try Task.checkCancellation()
        let engine = try await models()
        try Task.checkCancellation()
        let start = CACurrentMediaTime()
        let upright = straighten ? try await engine.straighten(image) : image
        let lines = try await engine.recognize(upright)
        return ResultPage(image: upright, lines: lines, ms: Int((CACurrentMediaTime() - start) * 1000))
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
    }
}

private struct Review: View {
    let reader: Reader
    let source: Source
    let close: () -> Void
    @State private var index = 0
    @State private var page: ResultPage?
    @State private var textMode = false
    @State private var error: String?
    @State private var copied = false
    @State private var bodyOnly = false
    @State private var boxes = true
    @State private var revision = 0
    @State private var selection: Int?

    var body: some View {
        let lines = page?.lines.filter { !bodyOnly || ($0.role != "header" && $0.role != "footer") } ?? []
        let text = lines.map(\.text).joined(separator: "\n")
        let selected = selection.flatMap { lines.indices.contains($0) ? lines[$0].text : nil }
        VStack(spacing: 12) {
            HStack {
                Button(action: close) { Label("Camera", systemImage: "chevron.left").frame(minHeight: 44) }
                Spacer()
                if case let .scan(scan) = source, scan.pageCount > 1 {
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
                Menu {
                    if !textMode { Toggle("Show detected lines", isOn: $boxes) }
                    Toggle("Hide headers and footers", isOn: $bodyOnly)
                    Divider()
                    Button("Run again", systemImage: "arrow.clockwise") { restart() }
                } label: { Image(systemName: "ellipsis").frame(width: 44, height: 44) }
                    .accessibilityLabel("Page options")
            }.font(.headline)
            Group {
                if let error {
                    ContentUnavailableView("Unable to read image", systemImage: "exclamationmark.triangle",
                                           description: Text(error))
                } else if let page {
                    if textMode && lines.isEmpty {
                        Text("No text found").foregroundStyle(.secondary)
                    } else if textMode {
                        Reconstruction(image: page.image, lines: lines).id(bodyOnly)
                    } else {
                        Proof(image: page.image, lines: lines, boxes: boxes, selection: $selection)
                    }
                } else { ProgressView("Reading on device…").tint(Color.pruneLight) }
            }.clipShape(RoundedRectangle(cornerRadius: 8)).frame(maxWidth: .infinity, maxHeight: .infinity)
            HStack(spacing: 18) {
                ForEach([false, true], id: \.self) { mode in
                    Button(mode ? "Text" : "Page") { textMode = mode; selection = nil; copied = false }
                        .font(.body.weight(.medium)).frame(minWidth: 44, minHeight: 44)
                        .foregroundStyle(Color.white.opacity(textMode == mode ? 1 : 0.6))
                        .overlay(alignment: .bottom) {
                            if textMode == mode { Capsule().fill(Color.pruneLight).frame(height: 2) }
                        }
                        .accessibilityAddTraits(textMode == mode ? .isSelected : [])
                }
                Spacer(minLength: 0)
                if let page {
                    Text("\(lines.count) lines  ·  \(page.ms) ms")
                        .font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary)
                        .lineLimit(1).minimumScaleFactor(0.75)
                }
            }
            Button {
                UIPasteboard.general.setItems(
                    [["public.utf8-plain-text": selected ?? text]],
                    options: [.localOnly: true]
                )
                copied = true; selection = nil
            } label: {
                Label(
                    copied ? "Copied" : selected == nil ? "Copy text" : "Copy line",
                    systemImage: copied ? "checkmark" : "doc.on.doc"
                )
                .font(.headline).frame(maxWidth: .infinity, minHeight: 54)
                .foregroundStyle(.white).background(Color.prune, in: RoundedRectangle(cornerRadius: 14))
            }.disabled(text.isEmpty).sensoryFeedback(.success, trigger: copied) { _, value in value }
        }
        .padding(.horizontal, 18).padding(.bottom, 10).buttonStyle(.plain)
        .onChange(of: bodyOnly) { copied = false; selection = nil }
        .onChange(of: selection) { if selection != nil { copied = false }}
        .onChange(of: index) { restart() }
        .task(id: copied) {
            if copied { try? await Task.sleep(for: .seconds(1.7)); if !Task.isCancelled { copied = false } }
        }
        .task(id: revision) {
            do {
                let result: ResultPage
                switch source {
                case let .frozen(frame):
                    result = revision == 0 ? frame : try await reader.read(frame.image)
                case let .snap(data): result = try await reader.run(data)
                case let .photo(photo):
                    result = try await reader.run(photo.loadTransferable(type: Data.self))
                case let .scan(scan):
                    result = try await reader.run(scan.imageOfPage(at: index).jpegData(compressionQuality: 0.97))
                }
                if !Task.isCancelled { page = result }
            } catch let cause {
                if !Task.isCancelled { error = cause.localizedDescription }
            }
        }
    }

    private func restart() { error = nil; page = nil; copied = false; selection = nil; revision += 1 }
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
                for (run, ink, word) in runs where ink.width > 0 && word.width > 0 {
                    let margin = min(word.height * 0.035, word.width * 0.04)
                    let box = word.insetBy(dx: margin, dy: 0)
                    let sy = min(box.height / glyphs.height, line.box.height / font.lineHeight)
                    cg.saveGState()
                    cg.translateBy(x: box.minX, y: box.midY + glyphs.midY * sy)
                    cg.scaleBy(x: box.width / ink.width, y: -sy)
                    cg.textMatrix = .identity
                    cg.textPosition = CGPoint(x: -ink.minX, y: 0)
                    CTLineDraw(run, cg)
                    cg.restoreGState()
                }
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

struct Highlights: View {
    let lines: [OCR.Line]
    let size: CGSize
    let selection: Int?
    var boxes = true

    var body: some View {
        Canvas { context, bounds in
            let frame = AVMakeRect(aspectRatio: size, insideRect: CGRect(origin: .zero, size: bounds))
            let scale = frame.width / size.width
            let transform = CGAffineTransform(a: scale, b: 0, c: 0, d: scale, tx: frame.minX, ty: frame.minY)
            context.clip(to: Path(frame))
            for i in lines.indices where boxes || i == selection {
                let rect = lines[i].box.applying(transform).insetBy(dx: -1, dy: -1)
                context.fill(Path(rect), with: .color(Color.prune.opacity(i == selection ? 0.36 : 0.13)))
                if selection == i {
                    context.fill(
                        Path(CGRect(x: max(0, rect.minX - 5), y: rect.minY, width: 4, height: rect.height)),
                        with: .color(Color.prune)
                    )
                }
            }
        }
    }
}

private struct Proof: View {
    let image: CGImage
    let lines: [OCR.Line]
    let boxes: Bool
    @Binding var selection: Int?
    var body: some View {
        Image(decorative: image, scale: 1).resizable().aspectRatio(contentMode: .fit)
            .overlay {
                GeometryReader { geo in
                    let size = geo.size
                    let s = size.width / CGFloat(image.width)
                    let transform = CGAffineTransform(scaleX: s, y: s)
                    Highlights(lines: lines, size: CGSize(width: image.width, height: image.height), selection: selection, boxes: boxes)
                        .contentShape(Rectangle())
                        .gesture(DragGesture(minimumDistance: 0).onChanged { value in
                            let p = value.location.applying(transform.inverted())
                            let line = lines.indices
                                .filter { lines[$0].box.insetBy(dx: -8 / s, dy: -6 / s).contains(p) }
                                .min { abs(lines[$0].box.midY - p.y) < abs(lines[$1].box.midY - p.y) }
                            if line != nil || value.translation == .zero { selection = line }
                        })
                    if let selection, lines.indices.contains(selection) {
                        let line = lines[selection]
                        Text(line.text)
                            .font(.system(.title3)).minimumScaleFactor(0.75)
                            .lineLimit(5).padding(14).frame(maxWidth: .infinity)
                            .background(Color(white: 0.1), in: RoundedRectangle(cornerRadius: 8))
                            .padding(10).frame(
                                maxHeight: .infinity,
                                alignment: line.box.midY * s < size.height / 2 ? .bottom : .top
                            )
                            .allowsHitTesting(false)
                    }
                }
            }
            .sensoryFeedback(.selection, trigger: selection)
            .accessibilityLabel("Scanned page. Select Text to read the transcript.")
    }
}
