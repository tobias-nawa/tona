// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import AVFoundation
import SwiftUI
import UIKit

public struct QRScannerView: View {
    public let hint: String
    public let cancelLabel: String
    public let deniedMessage: String
    public let openSettingsLabel: String
    public let onScanned: (String) -> Void
    public let onCancel: () -> Void

    @State private var authorizationStatus: AVAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .video)

    public init(
        hint: String,
        cancelLabel: String,
        deniedMessage: String,
        openSettingsLabel: String,
        onScanned: @escaping (String) -> Void,
        onCancel: @escaping () -> Void
    ) {
        self.hint = hint
        self.cancelLabel = cancelLabel
        self.deniedMessage = deniedMessage
        self.openSettingsLabel = openSettingsLabel
        self.onScanned = onScanned
        self.onCancel = onCancel
    }

    public var body: some View {
        ZStack {
            Color(hex: 0x0C0F15).ignoresSafeArea()

            if authorizationStatus == .authorized {
                QRCameraPreviewRepresentable(onCodeFound: onScanned)
                    .ignoresSafeArea()
            }

            VStack {
                HStack {
                    Text("QR")
                        .font(TonaFont.mono(.caption, weight: .semibold))
                        .foregroundStyle(Color(hex: 0xE5E8EE))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Color(hex: 0x1D222C))
                        .clipShape(Capsule())
                    Spacer()
                    Button(cancelLabel, action: onCancel)
                        .font(TonaFont.footnote(weight: .medium))
                        .foregroundStyle(Color(hex: 0xE5E8EE))
                        .padding(.horizontal, 14)
                        .frame(minHeight: 36)
                        .background(Color(hex: 0x1D222C))
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                }
                .padding(.horizontal, 16)
                .padding(.top, 16)

                Spacer()

                switch authorizationStatus {
                case .authorized:
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(Color(hex: 0x64A8D8), lineWidth: 2.5)
                        .frame(width: 224, height: 224)

                    Text(hint)
                        .font(TonaFont.footnote())
                        .foregroundStyle(Color(hex: 0xE5E8EE))
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 36)
                        .padding(.top, 18)

                case .notDetermined:
                    ProgressView()
                        .tint(Color(hex: 0x64A8D8))

                case .denied, .restricted:
                    VStack(spacing: 16) {
                        Image(systemName: "camera.fill")
                            .font(TonaFont.title(weight: .regular))
                            .foregroundStyle(Color(hex: 0x64A8D8))
                        Text(deniedMessage)
                            .font(TonaFont.subheadline())
                            .foregroundStyle(Color(hex: 0xC4CBD6))
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 32)
                        Button(openSettingsLabel) {
                            if let settingsURL = URL(string: UIApplication.openSettingsURLString) {
                                UIApplication.shared.open(settingsURL)
                            }
                        }
                        .font(TonaFont.subheadline(weight: .semibold))
                        .foregroundStyle(Color(hex: 0xF3F7FA))
                        .padding(.horizontal, 18)
                        .frame(height: 42)
                        .background(Color(hex: 0x1D557A))
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                    }

                @unknown default:
                    EmptyView()
                }

                Spacer()
            }
        }
        .task {
            let status = AVCaptureDevice.authorizationStatus(for: .video)
            authorizationStatus = status
            if status == .notDetermined {
                let granted = await AVCaptureDevice.requestAccess(for: .video)
                authorizationStatus = granted ? .authorized : .denied
            }
        }
    }
}

private struct QRCameraPreviewRepresentable: UIViewControllerRepresentable {
    let onCodeFound: (String) -> Void

    func makeUIViewController(context: Context) -> QRScannerController {
        let controller = QRScannerController()
        controller.onCodeFound = onCodeFound
        return controller
    }

    func updateUIViewController(_ uiViewController: QRScannerController, context: Context) {}
}

private final class WeakMetadataDelegateBox: @unchecked Sendable {
    weak var value: (any AVCaptureMetadataOutputObjectsDelegate)?

    init(_ value: any AVCaptureMetadataOutputObjectsDelegate) {
        self.value = value
    }
}

private final class QRSessionCoordinator: @unchecked Sendable {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "com.tobiasnawa.tona.mobile.qr.session")
    private var isConfigured = false
    private var isActive = false

    func configure(delegate: any AVCaptureMetadataOutputObjectsDelegate) {
        let delegateBox = WeakMetadataDelegateBox(delegate)
        queue.async { [weak self] in
            guard let self, let delegate = delegateBox.value, !self.isConfigured else { return }
            self.session.beginConfiguration()
            defer { self.session.commitConfiguration() }

            guard let device = AVCaptureDevice.default(for: .video),
                  let input = try? AVCaptureDeviceInput(device: device),
                  self.session.canAddInput(input) else {
                return
            }
            self.session.addInput(input)

            let output = AVCaptureMetadataOutput()
            guard self.session.canAddOutput(output) else { return }
            self.session.addOutput(output)
            output.setMetadataObjectsDelegate(delegate, queue: .main)
            output.metadataObjectTypes = [.qr]
            self.isConfigured = true

            if self.isActive && !self.session.isRunning {
                self.session.startRunning()
            }
        }
    }

    func start() {
        queue.async { [weak self] in
            guard let self else { return }
            self.isActive = true
            guard self.isConfigured, !self.session.isRunning else { return }
            self.session.startRunning()
        }
    }

    func stop() {
        queue.async { [weak self] in
            guard let self else { return }
            self.isActive = false
            guard self.session.isRunning else { return }
            self.session.stopRunning()
        }
    }
}

private final class QRScannerController: UIViewController, AVCaptureMetadataOutputObjectsDelegate {
    var onCodeFound: ((String) -> Void)?
    private let sessionCoordinator = QRSessionCoordinator()
    private var previewLayer: AVCaptureVideoPreviewLayer?
    private var didEmit = false

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black

        let layer = AVCaptureVideoPreviewLayer(session: sessionCoordinator.session)
        layer.videoGravity = .resizeAspectFill
        layer.frame = view.bounds
        view.layer.addSublayer(layer)
        previewLayer = layer

        sessionCoordinator.configure(delegate: self)
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        previewLayer?.frame = view.bounds
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        sessionCoordinator.start()
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        sessionCoordinator.stop()
    }

    func metadataOutput(
        _ output: AVCaptureMetadataOutput,
        didOutput metadataObjects: [AVMetadataObject],
        from connection: AVCaptureConnection
    ) {
        guard !didEmit,
              let readable = metadataObjects.first as? AVMetadataMachineReadableCodeObject,
              let value = readable.stringValue,
              !value.isEmpty else {
            return
        }
        didEmit = true
        sessionCoordinator.stop()
        onCodeFound?(value)
    }
}
