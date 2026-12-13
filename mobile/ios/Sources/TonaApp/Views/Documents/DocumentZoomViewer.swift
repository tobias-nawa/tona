// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import PDFKit
import SwiftUI
import TonaCore
import UIKit

public struct DocumentZoomViewer: View {
    public let document: TonaDocument
    public let initialImage: UIImage?

    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme

    @State private var currentPage: Int = 1
    @State private var pageImage: UIImage?
    @State private var zoomScale: CGFloat = 1.0

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        let totalPages = max(1, document.pageCount ?? 1)
        VStack(spacing: 0) {
            HStack {
                Button(appState.t("common.done")) { dismiss() }
                    .font(TonaFont.subheadline(weight: .semibold))
                    .foregroundStyle(palette.accent)
                Spacer()
                if totalPages > 1 {
                    HStack(spacing: 10) {
                        Button {
                            currentPage = max(1, currentPage - 1)
                        } label: {
                            Image(systemName: "chevron.left")
                        }
                        .disabled(currentPage <= 1)

                        Text("\(currentPage) / \(totalPages)")
                            .font(TonaFont.mono(.footnote))
                            .foregroundStyle(palette.inkSoft)

                        Button {
                            currentPage = min(totalPages, currentPage + 1)
                        } label: {
                            Image(systemName: "chevron.right")
                        }
                        .disabled(currentPage >= totalPages)
                    }
                    .foregroundStyle(palette.ink)
                    Spacer()
                }
                HStack(spacing: 8) {
                    Button("-") { zoomScale = max(0.8, zoomScale - 0.2) }
                        .frame(width: 32, height: 32)
                        .background(palette.sheet)
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                    Text("\(Int(zoomScale * 100))%")
                        .font(TonaFont.mono(.caption))
                        .foregroundStyle(palette.inkSoft)
                        .frame(minWidth: 42)
                    Button("+") { zoomScale = min(2.5, zoomScale + 0.2) }
                        .frame(width: 32, height: 32)
                        .background(palette.sheet)
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                }
                .foregroundStyle(palette.ink)
            }
            .padding(.horizontal, 16)
            .frame(height: 52)
            .background(palette.sheet)
            .overlay(alignment: .bottom) { Divider().overlay(palette.lineSubtle) }

            if let image = pageImage ?? initialImage {
                PinchZoomImageView(image: image, externalScale: zoomScale)
                    .background(palette.shell)
            } else {
                ScrollView([.horizontal, .vertical]) {
                    fallbackPaperPage
                        .scaleEffect(zoomScale)
                        .padding(24)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(palette.shell)
            }
        }
        .background(palette.shell.ignoresSafeArea())
        .task(id: currentPage) {
            let requestedPage = currentPage
            guard !Task.isCancelled else { return }
            if let data = await workspaceVM.fetchPageData(
                documentID: document.id,
                page: requestedPage,
                isOnline: appState.isHostReachable
            ) {
                guard !Task.isCancelled else { return }
                let decoded = await Task.detached(priority: .userInitiated) {
                    UIImage(data: data)
                }.value
                if !Task.isCancelled, requestedPage == currentPage, let decoded {
                    pageImage = decoded
                }
            }
        }
    }

    private var fallbackPaperPage: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(document.displayTitle)
                .font(TonaFont.headline(weight: .bold))
                .foregroundStyle(Color(hex: 0x102A43))
            Text("\(document.origName) \u{00B7} \(document.docDate)")
                .font(TonaFont.mono(.caption2))
                .foregroundStyle(Color(hex: 0x505D6D))
            Divider()
            Text(document.summary ?? "")
                .font(TonaFont.subheadline())
                .foregroundStyle(Color(hex: 0x1B2431))
            ForEach(document.lineItems ?? []) { row in
                HStack {
                    Text(row.service).foregroundStyle(Color(hex: 0x1B2431))
                    Spacer()
                    Text(row.formattedAmount)
                        .font(TonaFont.mono(.footnote, weight: .semibold))
                        .foregroundStyle(Color(hex: 0x0F1722))
                }
                .font(TonaFont.footnote())
                Divider()
            }
            HStack {
                Text(appState.t("docs.total")).fontWeight(.bold)
                Spacer()
                Text(document.displayAmount).font(TonaFont.mono(.subheadline, weight: .bold))
            }
            .foregroundStyle(Color(hex: 0x0F1722))
            .padding(.top, 6)
        }
        .padding(22)
        .frame(width: 332, alignment: .leading)
        .background(Color.white)
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Color(hex: 0xD5DCE6), lineWidth: 1))
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .shadow(color: Color.black.opacity(0.12), radius: 12, y: 4)
    }
}

private struct PinchZoomImageView: UIViewRepresentable {
    let image: UIImage
    let externalScale: CGFloat

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> UIScrollView {
        let scrollView = UIScrollView()
        scrollView.minimumZoomScale = 0.8
        scrollView.maximumZoomScale = 4.0
        scrollView.delegate = context.coordinator
        scrollView.showsVerticalScrollIndicator = false
        scrollView.showsHorizontalScrollIndicator = false

        let imageView = UIImageView(image: image)
        imageView.contentMode = .scaleAspectFit
        imageView.translatesAutoresizingMaskIntoConstraints = false
        scrollView.addSubview(imageView)
        NSLayoutConstraint.activate([
            imageView.widthAnchor.constraint(equalTo: scrollView.frameLayoutGuide.widthAnchor),
            imageView.heightAnchor.constraint(equalTo: scrollView.frameLayoutGuide.heightAnchor),
            imageView.leadingAnchor.constraint(equalTo: scrollView.contentLayoutGuide.leadingAnchor),
            imageView.trailingAnchor.constraint(equalTo: scrollView.contentLayoutGuide.trailingAnchor),
            imageView.topAnchor.constraint(equalTo: scrollView.contentLayoutGuide.topAnchor),
            imageView.bottomAnchor.constraint(equalTo: scrollView.contentLayoutGuide.bottomAnchor),
        ])
        context.coordinator.imageView = imageView
        return scrollView
    }

    func updateUIView(_ uiView: UIScrollView, context: Context) {
        context.coordinator.imageView?.image = image
        if abs(uiView.zoomScale - externalScale) > 0.05 {
            uiView.setZoomScale(externalScale, animated: true)
        }
    }

    final class Coordinator: NSObject, UIScrollViewDelegate {
        weak var imageView: UIImageView?
        func viewForZooming(in scrollView: UIScrollView) -> UIView? { imageView }
    }
}
