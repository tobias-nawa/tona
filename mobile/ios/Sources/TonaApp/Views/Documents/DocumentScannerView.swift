// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import UIKit
import VisionKit

public struct DocumentScannerView: View {
    public let onCompletedPDF: (Data) -> Void
    public let onCancel: () -> Void

    @EnvironmentObject private var appState: AppState

    public var body: some View {
        if VNDocumentCameraViewController.isSupported {
            VisionKitScannerRepresentable(onCompletedPDF: onCompletedPDF, onCancel: onCancel)
                .ignoresSafeArea()
        } else {
            VStack(spacing: 16) {
                Image(systemName: "doc.viewfinder")
                    .font(.system(size: 36))
                    .foregroundStyle(TonaPalette.dark.accent)
                Text(appState.t("docs.scannerUnavailable"))
                    .font(.system(size: 14))
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 32)
                Button(appState.t("common.close"), action: onCancel)
                    .buttonStyle(TonaPrimaryButtonStyle())
            }
        }
    }
}

private struct VisionKitScannerRepresentable: UIViewControllerRepresentable {
    let onCompletedPDF: (Data) -> Void
    let onCancel: () -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(onCompletedPDF: onCompletedPDF, onCancel: onCancel)
    }

    func makeUIViewController(context: Context) -> VNDocumentCameraViewController {
        let controller = VNDocumentCameraViewController()
        controller.delegate = context.coordinator
        return controller
    }

    func updateUIViewController(_ uiViewController: VNDocumentCameraViewController, context: Context) {}

    final class Coordinator: NSObject, VNDocumentCameraViewControllerDelegate {
        let onCompletedPDF: (Data) -> Void
        let onCancel: () -> Void

        init(onCompletedPDF: @escaping (Data) -> Void, onCancel: @escaping () -> Void) {
            self.onCompletedPDF = onCompletedPDF
            self.onCancel = onCancel
        }

        func documentCameraViewControllerDidCancel(_ controller: VNDocumentCameraViewController) {
            onCancel()
        }

        func documentCameraViewController(
            _ controller: VNDocumentCameraViewController,
            didFailWithError error: Error
        ) {
            onCancel()
        }

        func documentCameraViewController(
            _ controller: VNDocumentCameraViewController,
            didFinishWith scan: VNDocumentCameraScan
        ) {
            let pdfData = renderPDF(from: scan)
            onCompletedPDF(pdfData)
        }

        private func renderPDF(from scan: VNDocumentCameraScan) -> Data {
            let renderer = UIGraphicsPDFRenderer(bounds: CGRect(x: 0, y: 0, width: 595, height: 842))
            return renderer.pdfData { context in
                for index in 0..<scan.pageCount {
                    let image = scan.imageOfPage(at: index)
                    let pageBounds = CGRect(x: 0, y: 0, width: 595, height: 842)
                    context.beginPage(withBounds: pageBounds, pageInfo: [:])
                    let fitted = aspectFitRect(imageSize: image.size, in: pageBounds)
                    image.draw(in: fitted)
                }
            }
        }

        private func aspectFitRect(imageSize: CGSize, in bounds: CGRect) -> CGRect {
            guard imageSize.width > 0, imageSize.height > 0 else { return bounds }
            let scale = min(bounds.width / imageSize.width, bounds.height / imageSize.height)
            let w = imageSize.width * scale
            let h = imageSize.height * scale
            return CGRect(x: (bounds.width - w) / 2, y: (bounds.height - h) / 2, width: w, height: h)
        }
    }
}
