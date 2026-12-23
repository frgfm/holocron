// SPDX-License-Identifier: Apache-2.0

import AVFoundation
import PhotosUI
import SwiftUI
import VisionKit

// A frame is accepted only when the reader is waiting for one. The preview
// runs independently, even when OCR takes longer than the sampling interval.
private final class Frames: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let pipe = AsyncStream<CVPixelBuffer>.makeStream(bufferingPolicy: .bufferingNewest(0))

    func captureOutput(_: AVCaptureOutput, didOutput sample: CMSampleBuffer, from _: AVCaptureConnection) {
        if let buffer = CMSampleBufferGetImageBuffer(sample) { pipe.continuation.yield(buffer) }
    }
}

// Only the session queue touches camera hardware. Published state and the
// pending capture callback belong to the main thread.
private final class Camera: NSObject, ObservableObject, AVCapturePhotoCaptureDelegate, @unchecked Sendable {
    enum Status { case starting, ready, shooting, denied, unavailable }
    @Published private(set) var status = Status.starting
    @Published private(set) var lit = false
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "Holocron.camera")
    private let output = AVCapturePhotoOutput()
    private let video = AVCaptureVideoDataOutput()
    private var feed: Frames?
    private var device: AVCaptureDevice?
    private var receive: ((Data?) -> Void)?

    @MainActor weak var preview: AVCaptureVideoPreviewLayer?
    @Published var focusMark: CGPoint?

    @MainActor func start() async {
        #if targetEnvironment(simulator)
            status = .unavailable
        #else
            let permitted = await AVCaptureDevice.requestAccess(for: .video)
            guard !Task.isCancelled else { return }
            guard permitted else { status = .denied; return }
            status = .starting
            queue.async { [self] in
                if !session.isRunning, device != nil || configure() { session.startRunning() }
                let running = session.isRunning
                DispatchQueue.main.async { self.status = running ? .ready : .unavailable }
            }
        #endif
    }

    private func configure() -> Bool {
        guard let back = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: back), session.canAddInput(input) else { return false }
        session.beginConfiguration()
        session.sessionPreset = .photo
        session.addInput(input)
        guard session.canAddOutput(output) else {
            session.removeInput(input)
            session.commitConfiguration()
            return false
        }
        session.addOutput(output)
        if session.canAddOutput(video) {
            video.alwaysDiscardsLateVideoFrames = true
            session.addOutput(video)
        }
        session.commitConfiguration()
        if let photo = output.connection(with: .video), photo.isVideoRotationAngleSupported(90) {
            photo.videoRotationAngle = 90
        }
        // Core Image rotates only the frames accepted by the reader.
        if let frames = video.connection(with: .video) {
            if frames.isVideoRotationAngleSupported(0) { frames.videoRotationAngle = 0 }
            frames.isEnabled = false
        }
        device = back
        return true
    }

    func stream(_ frames: Frames, enabled: Bool) {
        queue.async { [self] in
            guard enabled || feed === frames else { return }
            guard let connection = video.connection(with: .video) else {
                frames.pipe.continuation.finish()
                return
            }
            feed?.pipe.continuation.finish()
            feed = enabled ? frames : nil
            video.setSampleBufferDelegate(feed, queue: enabled ? queue : nil)
            connection.isEnabled = enabled
        }
    }

    func stop() {
        queue.async { [self] in
            if session.isRunning { session.stopRunning() }
            DispatchQueue.main.async { self.lit = false; self.focusMark = nil }
        }
    }

    private func adjust(_ change: @escaping (AVCaptureDevice) -> Void) {
        queue.async { [self] in
            guard session.isRunning, let device, (try? device.lockForConfiguration()) != nil else { return }
            defer { device.unlockForConfiguration() }
            change(device)
        }
    }

    func light() {
        let enabled = !lit
        adjust { device in
            guard device.isTorchAvailable else { return }
            device.torchMode = enabled ? .on : .off
            DispatchQueue.main.async { self.lit = enabled }
        }
    }

    @MainActor func focus(at tap: CGPoint? = nil, resetBy source: AVCaptureDevice? = nil) {
        guard status == .ready, let preview else { return }
        var target = CGPoint(x: 0.5, y: 0.5)
        if let tap {
            // Exclude the letterbox and let AVFoundation account for sensor rotation.
            let video = preview.layerRectConverted(fromMetadataOutputRect: CGRect(x: 0, y: 0, width: 1, height: 1))
            guard video.contains(tap) else { return }
            target = preview.captureDevicePointConverted(fromLayerPoint: tap)
        } else if focusMark != nil { return }
        adjust { [target] device in
            if tap == nil {
                guard device === source, device.isSubjectAreaChangeMonitoringEnabled,
                      !device.isAdjustingFocus else { return }
            }
            let single = tap != nil && device.isFocusModeSupported(.autoFocus)
            let mode: AVCaptureDevice.FocusMode = single ? .autoFocus : .continuousAutoFocus
            guard device.isFocusPointOfInterestSupported, device.isFocusModeSupported(mode) else { return }
            device.focusPointOfInterest = target
            device.focusMode = mode
            if device.isExposurePointOfInterestSupported, device.isExposureModeSupported(.continuousAutoExposure) {
                device.exposurePointOfInterest = target
                device.exposureMode = .continuousAutoExposure
            }
            device.isSubjectAreaChangeMonitoringEnabled = tap != nil
            DispatchQueue.main.async { self.focusMark = tap }
        }
    }

    func take(_ completion: @escaping (Data?) -> Void) {
        guard status == .ready else { return }
        status = .shooting
        receive = completion
        queue.async { [self] in
            guard session.isRunning else { finish(nil); return }
            output.capturePhoto(with: AVCapturePhotoSettings(), delegate: self)
        }
    }

    func photoOutput(_: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        finish(error == nil ? photo.fileDataRepresentation() : nil)
    }

    func photoOutput(
        _: AVCapturePhotoOutput,
        didFinishCaptureFor _: AVCaptureResolvedPhotoSettings,
        error: Error?
    ) {
        if error != nil { finish(nil) }
    }

    private func finish(_ data: Data?) {
        DispatchQueue.main.async {
            guard let receive = self.receive else { return }
            self.receive = nil
            self.status = .ready
            receive(data)
        }
    }
}

private struct Preview: UIViewRepresentable {
    let camera: Camera
    final class Surface: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var video: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context _: Context) -> Surface {
        let view = Surface()
        view.video.session = camera.session
        view.video.videoGravity = .resizeAspect
        if let connection = view.video.connection, connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90
        }
        camera.preview = view.video
        return view
    }

    func updateUIView(_: Surface, context _: Context) {}
}

enum ScanMode: String, CaseIterable {
    case photo = "Photo", receipt = "Receipt", live = "Live", field = "Field"
}

private extension CGRect {
    var field: CGRect {
        let w = min(width, 3 * height) * 0.9
        return CGRect(x: midX - w / 2, y: midY - w / 6, width: w, height: w / 3)
    }
}

struct Capture: View {
    @StateObject private var camera = Camera()
    @Environment(\.scenePhase) private var phase
    @Environment(\.openURL) private var openURL
    @State private var document = false
    @State private var photo: PhotosPickerItem?
    @State private var picking = false
    @State private var failed = false
    @State private var result: ResultPage?
    @State private var frameSize = CGSize(width: 3, height: 4)
    @State private var liveError: String?
    #if targetEnvironment(simulator)
        @State private var frame: Data?
    #endif
    let reader: Reader
    @Binding var mode: ScanMode
    let accept: (Source) -> Void

    private var live: Bool { mode == .live || mode == .field }
    private var active: Bool { phase == .active && !document && !picking }
    private var ready: Bool { camera.status == .ready || camera.status == .shooting }
    #if targetEnvironment(simulator)
        private var reading: Bool { active && live && frame != nil }
    #else
        private var reading: Bool { active && live && ready }
    #endif

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 9) {
                Menu {
                    Button("Try mixed directions", systemImage: "text.viewfinder") { sample("Sample") }
                    Button("Try barcodes and QR", systemImage: "qrcode") { sample("Codes") }
                    Button("Try a receipt", systemImage: "receipt") { sample("Receipt") }
                    let info = Bundle.main.infoDictionary
                    Text("\(info?["CFBundleShortVersionString"] as? String ?? "") · Build \(info?["CFBundleVersion"] as? String ?? "")")
                } label: {
                    HStack(spacing: 9) {
                        Image("Holocron").resizable().frame(width: 31, height: 31)
                            .foregroundStyle(Color.pruneLight).accessibilityHidden(true)
                        Text("Holocron").font(.title3.weight(.semibold)).tracking(-0.6)
                        Image(systemName: "chevron.down").font(.caption2.weight(.bold)).foregroundStyle(.secondary)
                    }
                }.accessibilityLabel("Holocron")
                Spacer()
                #if targetEnvironment(simulator)
                    Text("Simulator").font(.caption.monospaced()).foregroundStyle(.secondary)
                #else
                    if ready {
                        Button { camera.light() } label: {
                            Image(systemName: camera.lit ? "flashlight.on.fill" : "flashlight.off.fill")
                                .foregroundStyle(camera.lit ? Color.pruneLight : .white)
                                .frame(width: 44, height: 44)
                        }.accessibilityLabel(camera.lit ? "Turn off light" : "Turn on light")
                    }
                #endif
            }.frame(height: 54).padding(.horizontal, 18)
            ZStack {
                Color(white: 0.10)
                #if targetEnvironment(simulator)
                    if let frame, let image = UIImage(data: frame) {
                        Image(uiImage: image).resizable().scaledToFit()
                    } else {
                        Button { picking = true } label: {
                            Label("Load a photo into the viewfinder", systemImage: "photo")
                                .font(.subheadline).foregroundStyle(.secondary).padding()
                        }
                    }
                #else
                    if ready { Preview(camera: camera).allowsHitTesting(false) }
                    if camera.status == .starting { ProgressView().tint(Color.pruneLight) }
                    if camera.status == .denied || camera.status == .unavailable {
                        VStack(spacing: 12) {
                            Text(camera.status == .denied ? "Allow camera access" : "Camera unavailable")
                                .font(.headline)
                            if camera.status == .denied {
                                Button("Open Settings") {
                                    if let url = URL(string: UIApplication.openSettingsURLString) {
                                        openURL(url)
                                    }
                                }
                            } else {
                                Button("Try again") { Task { await camera.start() } }
                            }
                        }.tint(Color.pruneLight).buttonStyle(.bordered)
                    }
                #endif
                if reading {
                    LiveOverlay(page: result, error: liveError, frame: mode == .field ? frameSize : nil)
                        .allowsHitTesting(false)
                } else {
                    FrameGuide().stroke(
                        .white.opacity(0.9),
                        style: StrokeStyle(lineWidth: 2, lineCap: .round)
                    )
                    .shadow(color: .black.opacity(0.45), radius: 2)
                    .padding(.horizontal, 24).padding(.vertical, 42).allowsHitTesting(false)
                }
                if camera.status == .shooting { Color.black.opacity(0.4) }
            }
            .overlay {
                if let tap = camera.focusMark {
                    RoundedRectangle(cornerRadius: 10).stroke(Color.pruneLight, lineWidth: 2)
                        .shadow(color: .black, radius: 2).frame(width: 64, height: 64)
                        .position(tap).allowsHitTesting(false)
                        .task(id: tap) {
                            try? await Task.sleep(for: .seconds(1))
                            if !Task.isCancelled { withAnimation { camera.focusMark = nil } }
                        }
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 18))
            .contentShape(Rectangle())
            .onTapGesture { tap in camera.focus(at: tap) }
            HStack(spacing: 0) {
                ForEach(ScanMode.allCases, id: \.self) { choice in
                    Button { mode = choice } label: {
                        Text(choice.rawValue)
                            .font(.subheadline.weight(mode == choice ? .bold : .medium))
                            .foregroundStyle(mode == choice ? Color.pruneLight : Color.white.opacity(0.65))
                            .frame(minWidth: 66, minHeight: 44).contentShape(Rectangle())
                    }.accessibilityAddTraits(mode == choice ? .isSelected : [])
                }
            }.disabled(camera.status == .shooting).sensoryFeedback(.selection, trigger: mode)
            HStack {
                Button { picking = true } label: { tool("photo", "Photos") }
                Spacer()
                Button(action: capture) {
                    Circle().fill(live ? Color.prune : .white).frame(width: 62, height: 62).padding(5)
                        .overlay(Circle().strokeBorder(Color.pruneLight, lineWidth: 3))
                        .overlay {
                            if live { Image(systemName: "pause.fill").font(.title2).foregroundStyle(.white) }
                        }
                }.accessibilityLabel(live ? "Freeze text" : "Capture text")
                    .disabled(live && result == nil)
                #if !targetEnvironment(simulator)
                    .disabled(!ready)
                #endif
                    .opacity(live && result == nil ? 0.45 : 1)
                Spacer()
                #if targetEnvironment(simulator)
                    Button { frame = nil; photo = nil } label: { tool("xmark.circle", "Clear") }
                        .disabled(frame == nil)
                #else
                    if VNDocumentCameraViewController.isSupported {
                        Button { document = true } label: { tool("doc.on.doc", "Pages") }.disabled(!ready)
                    } else { Color.clear.frame(width: 72, height: 56) }
                #endif
            }.padding(.horizontal, 24).disabled(camera.status == .shooting)
                .frame(height: 94)
        }
        .buttonStyle(.plain)
        .task(id: reading ? mode : nil) {
            result = nil
            liveError = nil
            guard reading else { return }
            do {
                #if targetEnvironment(simulator)
                    guard let frame, let image = CIImage(data: frame, options: [.applyOrientationProperty: true])
                    else { throw OCR.Failure.image }
                    try await readLive(image)
                #else
                    let frames = Frames()
                    camera.stream(frames, enabled: true)
                    defer { camera.stream(frames, enabled: false) }
                    for await buffer in frames.pipe.stream {
                        let next = ContinuousClock.now + .milliseconds(mode == .field ? 66 : 200)
                        try await readLive(CIImage(cvPixelBuffer: buffer).oriented(.right))
                        try await Task.sleep(until: next, clock: .continuous)
                    }
                    if !Task.isCancelled { liveError = "Live unavailable. Switch to Photo." }
                #endif
            } catch {
                if !Task.isCancelled { result = nil; liveError = error.localizedDescription }
            }
        }
        .photosPicker(isPresented: $picking, selection: $photo, matching: .images)
        #if targetEnvironment(simulator)
            .task(id: photo) {
                frame = nil
                guard let photo else { return }
                guard let data = try? await photo.loadTransferable(type: Data.self),
                      UIImage(data: data) != nil
                else {
                    if !Task.isCancelled { failed = true }
                    return
                }
                if !Task.isCancelled { frame = data }
            }
        #else
            .onChange(of: photo) { if let photo { accept(.photo(photo, field: mode == .field)) } }
        #endif
            .task(id: active) { if active { await camera.start() } else { camera.stop() }}
            .onDisappear { camera.stop() }
            .onReceive(NotificationCenter.default.publisher(for: AVCaptureDevice.subjectAreaDidChangeNotification)) {
                camera.focus(resetBy: $0.object as? AVCaptureDevice)
            }
            .alert("Capture failed", isPresented: $failed) { Button("OK", role: .cancel) {}}
            .fullScreenCover(isPresented: $document) {
                DocumentScanner { scan, error in
                    document = false
                    if let scan, scan.pageCount > 0 { accept(.scan(scan)) }
                    failed = error != nil
                }.ignoresSafeArea()
            }
    }

    private func readLive(_ image: CIImage) async throws {
        do {
            let field = mode == .field
            let page = try await reader.live(field ? image.cropped(to: image.extent.field.integral) : image, field: field)
            try Task.checkCancellation()
            frameSize = image.extent.size
            result = page
            liveError = nil
        } catch OCR.Failure.dense {
            try Task.checkCancellation()
            result = nil
            liveError = OCR.Failure.dense.localizedDescription
        }
    }

    private func sample(_ name: String) {
        guard let url = Bundle.main.url(forResource: name, withExtension: "png"),
              let data = try? Data(contentsOf: url) else { failed = true; return }
        mode = name == "Receipt" ? .receipt : .photo
        accept(.snap(data))
    }

    private func capture() {
        if live {
            if let result { accept(.frozen(result)) }
            return
        }
        #if targetEnvironment(simulator)
            if let frame { accept(.snap(frame)) } else { picking = true }
        #else
            camera.take { data in
                if let data { accept(.snap(data)) } else { failed = true }
            }
        #endif
    }

    private func tool(_ symbol: String, _ name: String) -> some View {
        VStack(spacing: 7) {
            Image(systemName: symbol).font(.title2)
            Text(name).font(.caption.weight(.medium))
        }.frame(width: 72, height: 60).contentShape(Rectangle())
    }
}

private struct LiveOverlay: View {
    let page: ResultPage?
    let error: String?
    let frame: CGSize?

    var body: some View {
        let size = CGSize(width: page?.image.width ?? 1, height: page?.image.height ?? 1)
        let lines = page?.lines ?? []
        let center = CGPoint(x: size.width / 2, y: size.height / 2)
        func distance(_ line: OCR.Line) -> CGFloat {
            let p = center.applying(line.transform.inverted())
            let dx = max(0, abs(line.local.midX - p.x) - line.local.width / 2)
            return hypot(dx, line.local.midY - p.y)
        }
        let codes = page?.codes ?? []
        let code = codes.first { $0.contains(center, padding: size.width * 0.02) } ?? (lines.isEmpty ? codes.first : nil)
        let index = code == nil ? lines.indices.min { distance(lines[$0]) < distance(lines[$1]) } : nil
        let caption = code?.type ?? index.map { lines[$0].text }
        return GeometryReader { geo in
            let bounds = CGRect(origin: .zero, size: geo.size)
            let rect = frame.map { AVMakeRect(aspectRatio: $0, insideRect: bounds).field } ?? bounds
            Highlights(lines: lines, size: size, selection: index, codes: codes, selectedCode: code)
                .overlay { if frame != nil { FrameGuide().stroke(.white, lineWidth: 2).shadow(radius: 2) } }
                .frame(width: rect.width, height: rect.height).position(x: bounds.midX, y: bounds.midY)
        }
            .overlay(alignment: .bottom) {
                Text(error ?? caption ?? (page == nil ? "Reading…" : "No text found"))
                    .font(.body.weight(.medium)).lineLimit(2).minimumScaleFactor(0.8)
                    .padding(.vertical, 10).padding(.horizontal, 14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.black.opacity(0.85), in: RoundedRectangle(cornerRadius: 10))
                    .padding(10)
            }
    }
}

private struct FrameGuide: Shape {
    func path(in r: CGRect) -> Path {
        var path = Path()
        for x in [r.minX, r.maxX] {
            for y in [r.minY, r.maxY] {
                let corner = CGPoint(x: x, y: y)
                path.move(to: CGPoint(x: x + (x == r.minX ? 24 : -24), y: y))
                path.addArc(tangent1End: corner, tangent2End: CGPoint(x: x, y: r.midY), radius: 9)
                path.addLine(to: CGPoint(x: x, y: y + (y == r.minY ? 24 : -24)))
            }
        }
        return path
    }
}

private struct DocumentScanner: UIViewControllerRepresentable {
    let finish: (VNDocumentCameraScan?, Error?) -> Void
    func makeCoordinator() -> Delegate { Delegate(finish) }
    func makeUIViewController(context: Context) -> VNDocumentCameraViewController {
        let view = VNDocumentCameraViewController()
        view.delegate = context.coordinator
        return view
    }

    func updateUIViewController(_: VNDocumentCameraViewController, context _: Context) {}
    final class Delegate: NSObject, VNDocumentCameraViewControllerDelegate {
        let finish: (VNDocumentCameraScan?, Error?) -> Void
        init(_ finish: @escaping (VNDocumentCameraScan?, Error?) -> Void) { self.finish = finish }
        func documentCameraViewController(
            _: VNDocumentCameraViewController,
            didFinishWith scan: VNDocumentCameraScan
        ) { finish(scan, nil) }
        func documentCameraViewControllerDidCancel(_: VNDocumentCameraViewController) { finish(nil, nil) }

        func documentCameraViewController(_: VNDocumentCameraViewController, didFailWithError error: Error) {
            finish(nil, error)
        }
    }
}
