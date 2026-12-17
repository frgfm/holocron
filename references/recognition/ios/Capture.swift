// SPDX-License-Identifier: Apache-2.0

import AVFoundation
import PhotosUI
import SwiftUI
import VisionKit

extension Color {
    static let prune = Color(red: 120 / 255, green: 48 / 255, blue: 94 / 255)
    static let pruneLight = Color(red: 174 / 255, green: 121 / 255, blue: 165 / 255)
}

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

    @MainActor func start() async {
        #if targetEnvironment(simulator)
            status = .unavailable
        #else
            let permitted = await AVCaptureDevice.requestAccess(for: .video)
            guard !Task.isCancelled else { return }
            guard permitted else { status = .denied; return }
            status = .starting
            queue.async { [self] in
                if device == nil {
                    guard let back = AVCaptureDevice.default(
                        .builtInWideAngleCamera,
                        for: .video,
                        position: .back
                    ),
                        let input = try? AVCaptureDeviceInput(device: back), session.canAddInput(input)
                    else {
                        DispatchQueue.main.async { self.status = .unavailable }
                        return
                    }
                    session.beginConfiguration()
                    session.sessionPreset = .photo
                    session.addInput(input)
                    guard session.canAddOutput(output) else {
                        session.removeInput(input)
                        session.commitConfiguration()
                        DispatchQueue.main.async { self.status = .unavailable }
                        return
                    }
                    session.addOutput(output)
                    if session.canAddOutput(video) {
                        video.alwaysDiscardsLateVideoFrames = true
                        session.addOutput(video)
                    }
                    session.commitConfiguration()
                    device = back
                    if let connection = video.connection(with: .video) {
                        // Rotate only the frames accepted by the reader, in Core Image.
                        if connection.isVideoRotationAngleSupported(0) { connection.videoRotationAngle = 0 }
                        connection.isEnabled = false
                    }
                    if let connection = output.connection(with: .video),
                       connection.isVideoRotationAngleSupported(90)
                    {
                        connection.videoRotationAngle = 90
                    }
                }
                if !session.isRunning { session.startRunning() }
                let running = session.isRunning
                DispatchQueue.main.async { self.status = running ? .ready : .unavailable }
            }
        #endif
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
            DispatchQueue.main.async { self.lit = false }
        }
    }

    func light() {
        let enabled = !lit
        queue.async { [self] in
            guard let device, device.isTorchAvailable,
                  (try? device.lockForConfiguration()) != nil else { return }
            defer { device.unlockForConfiguration() }
            device.torchMode = enabled ? .on : .off
            DispatchQueue.main.async { self.lit = enabled }
        }
    }

    func focus(_ point: CGPoint? = nil) {
        queue.async { [self] in
            let mode: AVCaptureDevice.FocusMode = point == nil ? .continuousAutoFocus : .autoFocus
            guard let device, device.isFocusPointOfInterestSupported, device.isFocusModeSupported(mode),
                  (try? device.lockForConfiguration()) != nil else { return }
            defer { device.unlockForConfiguration() }
            device.focusPointOfInterest = point ?? CGPoint(x: 0.5, y: 0.5)
            device.focusMode = mode
            device.isSubjectAreaChangeMonitoringEnabled = point != nil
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
        var focus: ((CGPoint) -> Void)?
        @objc func tap(_ gesture: UITapGestureRecognizer) {
            let p = gesture.location(in: self)
            focus?(video.captureDevicePointConverted(fromLayerPoint: p))
            let mark = UIView(frame: CGRect(x: p.x - 30, y: p.y - 30, width: 60, height: 60))
            mark.isUserInteractionEnabled = false
            mark.layer.borderColor = UIColor(Color.prune).cgColor
            mark.layer.borderWidth = 1.5
            mark.layer.cornerRadius = 9
            addSubview(mark)
            UIView
                .animate(withDuration: 0.35, delay: 0.4) { mark.alpha = 0 } completion: { _ in
                    mark.removeFromSuperview()
                }
        }
    }

    func makeUIView(context _: Context) -> Surface {
        let view = Surface()
        view.video.session = camera.session
        view.video.videoGravity = .resizeAspect
        if let connection = view.video.connection, connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90
        }
        view.focus = { camera.focus($0) }
        view.addGestureRecognizer(UITapGestureRecognizer(target: view, action: #selector(Surface.tap)))
        return view
    }

    func updateUIView(_: Surface, context _: Context) {}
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
    @State private var liveError: String?
    #if targetEnvironment(simulator)
        @State private var frame: Data?
    #endif
    let reader: Reader
    @Binding var live: Bool
    let accept: (Source) -> Void

    private var active: Bool { phase == .active && !document && !picking }
    private var ready: Bool { camera.status == .ready || camera.status == .shooting }
    private var reading: Bool {
        #if targetEnvironment(simulator)
            active && live && frame != nil
        #else
            active && live && ready
        #endif
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 9) {
                Image("Holocron").resizable().frame(width: 31, height: 31)
                    .foregroundStyle(Color.pruneLight).accessibilityHidden(true)
                Text("Holocron").font(.title3.weight(.semibold)).tracking(-0.6)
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
                    if ready { Preview(camera: camera) }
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
                    LiveOverlay(page: result, error: liveError).allowsHitTesting(false)
                } else {
                    FrameGuide().stroke(
                        .white.opacity(0.9),
                        style: StrokeStyle(lineWidth: 2, lineCap: .round)
                    )
                    .shadow(color: .black.opacity(0.45), radius: 2)
                    .padding(.horizontal, 24).padding(.vertical, 42).allowsHitTesting(false)
                }
                if camera.status == .shooting { Color.black.opacity(0.4) }
            }.clipShape(RoundedRectangle(cornerRadius: 18))
            HStack(spacing: 0) {
                ForEach([false, true], id: \.self) { mode in
                    Button { live = mode } label: {
                        Text(mode ? "Live" : "Photo")
                            .font(.subheadline.weight(live == mode ? .bold : .medium))
                            .foregroundStyle(live == mode ? Color.pruneLight : Color.white.opacity(0.65))
                            .frame(minWidth: 76, minHeight: 44).contentShape(Rectangle())
                    }.accessibilityAddTraits(live == mode ? .isSelected : [])
                }
            }.disabled(camera.status == .shooting).sensoryFeedback(.selection, trigger: live)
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
        .task(id: reading) {
            result = nil
            liveError = nil
            guard reading else { return }
            do {
                #if targetEnvironment(simulator)
                    guard let frame, let image = CIImage(
                        data: frame,
                        options: [.applyOrientationProperty: true]
                    )
                    else { throw OCR.Failure.image }
                    let page = try await reader.live(image)
                    if !Task.isCancelled { result = page }
                #else
                    let frames = Frames()
                    camera.stream(frames, enabled: true)
                    defer { camera.stream(frames, enabled: false) }
                    for await buffer in frames.pipe.stream {
                        let next = ContinuousClock.now + .milliseconds(200)
                        do {
                            let page = try await reader.live(CIImage(cvPixelBuffer: buffer).oriented(.right))
                            try Task.checkCancellation()
                            result = page
                            liveError = nil
                        } catch OCR.Failure.dense {
                            try Task.checkCancellation()
                            result = nil
                            liveError = OCR.Failure.dense.localizedDescription
                        }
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
            .onChange(of: photo) { if let photo { accept(.photo(photo)) } }
        #endif
            .task(id: active) { if active { await camera.start() } else { camera.stop() }}
            .onDisappear { camera.stop() }
            .onReceive(NotificationCenter.default
                .publisher(for: AVCaptureDevice.subjectAreaDidChangeNotification))
            { _ in
                camera.focus()
            }
            .alert("Capture failed", isPresented: $failed) { Button("OK", role: .cancel) {}}
            .fullScreenCover(isPresented: $document) {
                DocumentScanner { result in
                    document = false
                    switch result {
                    case let .success(scan):
                        if let scan, scan.pageCount > 0 { accept(.scan(scan)) }
                    case .failure: failed = true
                    }
                }.ignoresSafeArea()
            }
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

    var body: some View {
        let size = CGSize(width: page?.image.width ?? 1, height: page?.image.height ?? 1)
        let lines = page?.lines ?? []
        func distance(_ box: CGRect) -> CGFloat {
            let dx = max(0, abs(box.midX - size.width / 2) - box.width / 2)
            return hypot(dx, box.midY - size.height / 2)
        }
        let index = lines.indices.min { distance(lines[$0].box) < distance(lines[$1].box) }
        return GeometryReader { geo in
            let rect = AVMakeRect(aspectRatio: size, insideRect: CGRect(origin: .zero, size: geo.size))
            Highlights(lines: lines, scale: rect.width / size.width, selection: index)
                .frame(width: rect.width, height: rect.height)
                .position(x: rect.midX, y: rect.midY)
        }
        .overlay(alignment: .bottom) {
            Text(error ?? index.map { lines[$0].text } ?? (page == nil ? "Reading…" : "No text found"))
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
    let finish: (Result<VNDocumentCameraScan?, Error>) -> Void
    func makeCoordinator() -> Delegate { Delegate(finish) }
    func makeUIViewController(context: Context) -> VNDocumentCameraViewController {
        let view = VNDocumentCameraViewController()
        view.delegate = context.coordinator
        return view
    }

    func updateUIViewController(_: VNDocumentCameraViewController, context _: Context) {}
    final class Delegate: NSObject, VNDocumentCameraViewControllerDelegate {
        let finish: (Result<VNDocumentCameraScan?, Error>) -> Void
        init(_ finish: @escaping (Result<VNDocumentCameraScan?, Error>) -> Void) { self.finish = finish }
        func documentCameraViewController(
            _: VNDocumentCameraViewController,
            didFinishWith scan: VNDocumentCameraScan
        ) { finish(.success(scan)) }
        func documentCameraViewControllerDidCancel(_: VNDocumentCameraViewController) { finish(.success(nil))
        }

        func documentCameraViewController(_: VNDocumentCameraViewController, didFailWithError error: Error) {
            finish(.failure(error))
        }
    }
}
