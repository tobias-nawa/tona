// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import ImageIO
import SwiftUI
import TonaCore
import UIKit

private enum DocDetailTab: String, CaseIterable, Identifiable {
    case summary
    case items
    var id: String { rawValue }
}

public struct DocumentDetailView: View {
    public let document: TonaDocument

    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.colorScheme) private var scheme

    @State private var detailTab: DocDetailTab = .summary
    @State private var previewImage: UIImage?
    @State private var showZoomViewer = false
    @State private var askText = ""
    @FocusState private var askFocused: Bool

    public init(document: TonaDocument) {
        self.document = document
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(document.displayTitle)
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundStyle(palette.ink)
                        Text("\(document.origName) \u{00B7} \(document.folder) \u{00B7} \(document.docDate)")
                            .font(.system(size: 12, design: .monospaced))
                            .foregroundStyle(palette.muted)
                    }

                    previewCard(palette: palette)

                    TonaSegmentedControl(items: DocDetailTab.allCases, selection: $detailTab) { tab in
                        tab == .summary ? appState.t("docs.summary") : appState.t("docs.lineItems")
                    }

                    if detailTab == .summary {
                        summaryBlock(palette: palette)
                    } else {
                        lineItemsTable(palette: palette)
                    }
                }
                .padding(16)
            }
            .scrollDismissesKeyboard(.interactively)
            .onTapGesture { askFocused = false }

            stickyAskBar(palette: palette)
        }
        .background(palette.sheet.ignoresSafeArea())
        .navigationBarTitleDisplayMode(.inline)
        .toolbarBackground(palette.sheet, for: .navigationBar)
        .toolbarBackground(.visible, for: .navigationBar)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Text(document.displayAmount)
                    .font(.system(size: 13, weight: .semibold, design: .monospaced))
                    .foregroundStyle(palette.muted)
            }
        }
        .task {
            if let data = await workspaceVM.fetchPreviewData(documentID: document.id, isOnline: appState.isHostReachable) {
                let decoded = await Task.detached(priority: .userInitiated) {
                    Self.decodeThumbnail(from: data, maxPixelSize: 600)
                }.value
                if let decoded {
                    previewImage = decoded
                }
            }
        }
        .fullScreenCover(isPresented: $showZoomViewer) {
            DocumentZoomViewer(document: document, initialImage: previewImage)
        }
    }

    private func previewCard(palette: TonaPalette) -> some View {
        Button {
            showZoomViewer = true
        } label: {
            HStack(spacing: 14) {
                if let previewImage {
                    Image(uiImage: previewImage)
                        .resizable()
                        .scaledToFill()
                        .frame(width: 78, height: 102)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .stroke(Color(hex: 0xD5DCE6), lineWidth: 1)
                        )
                } else {
                    paperPlaceholderThumb
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text(appState.t("docs.previewTitle"))
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(palette.ink)
                    Text(appState.t("docs.previewSub"))
                        .font(.system(size: 12.5))
                        .foregroundStyle(palette.muted)
                    Text("\(document.pageCount ?? 1) pp \u{00B7} \((document.fileExt ?? "pdf").uppercased())")
                        .font(.system(size: 12, weight: .medium, design: .monospaced))
                        .foregroundStyle(palette.accent)
                        .padding(.top, 4)
                }
                Spacer()
                Image(systemName: "chevron.right")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(palette.faint)
            }
            .padding(14)
            .background(palette.subpane)
            .overlay(
                RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous)
                    .stroke(palette.line, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
        }
        .buttonStyle(.plain)
    }

    private var paperPlaceholderThumb: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(String(document.displayTitle.prefix(14)))
                .font(.system(size: 7.5, weight: .bold))
                .foregroundStyle(Color(hex: 0x102A43))
                .lineLimit(1)
            RoundedRectangle(cornerRadius: 1.5).fill(Color(hex: 0xD5DCE6)).frame(height: 3)
            RoundedRectangle(cornerRadius: 1.5).fill(Color(hex: 0xD5DCE6)).frame(width: 48, height: 3)
            RoundedRectangle(cornerRadius: 1.5).fill(Color(hex: 0xD5DCE6)).frame(width: 36, height: 3)
            RoundedRectangle(cornerRadius: 1.5).fill(Color(hex: 0xD5DCE6)).frame(height: 3)
            Spacer()
            Text(document.displayAmount)
                .font(.system(size: 8, weight: .bold, design: .monospaced))
                .foregroundStyle(Color(hex: 0x0F1722))
        }
        .padding(7)
        .frame(width: 78, height: 102)
        .background(Color.white)
        .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).stroke(Color(hex: 0xD5DCE6), lineWidth: 1))
        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        .shadow(color: Color.black.opacity(0.08), radius: 3, y: 1)
    }

    private func summaryBlock(palette: TonaPalette) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(appState.t("docs.summary"))
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundStyle(palette.muted)
            Text(document.summary ?? appState.t("docs.noSummary"))
                .font(.system(size: 14))
                .lineSpacing(4)
                .foregroundStyle(palette.inkBody)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(palette.subpane)
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
    }

    private func lineItemsTable(palette: TonaPalette) -> some View {
        VStack(spacing: 0) {
            ForEach(document.lineItems ?? []) { row in
                HStack(alignment: .firstTextBaseline, spacing: 12) {
                    Text(row.service)
                        .font(.system(size: 13.5))
                        .foregroundStyle(palette.inkBody)
                    Spacer()
                    Text(row.formattedAmount)
                        .font(.system(size: 13.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(palette.ink)
                }
                .padding(.vertical, 10)
                Divider().overlay(palette.lineSubtle)
            }
        }
    }

    private func stickyAskBar(palette: TonaPalette) -> some View {
        let online = appState.isHostReachable
        return VStack(spacing: 8) {
            Divider().overlay(palette.lineSubtle)
            if !online {
                HostOnlyNoticeBanner(message: appState.t("hostOnly.notice"), accessibilityID: "doc.hostOnlyBanner")
                    .padding(.horizontal, 12)
                    .padding(.top, 8)
            }
            HStack(spacing: 8) {
                TextField(appState.t("docs.askPlaceholder"), text: $askText)
                    .font(.system(size: 16))
                    .foregroundStyle(palette.ink)
                    .focused($askFocused)
                    .disabled(!online)
                    .onSubmit { sendAsk() }
                Button(action: sendAsk) {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(palette.ctaInk)
                        .frame(width: 34, height: 34)
                        .background(online ? palette.cta : palette.muted.opacity(0.45))
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                }
                .disabled(!online || askText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(palette.sheet)
            .overlay(
                RoundedRectangle(cornerRadius: TonaRadius.lg, style: .continuous)
                    .stroke(palette.lineStrong, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.lg, style: .continuous))
            .padding(.horizontal, 12)
            .padding(.bottom, 10)
        }
        .background(palette.sheet)
    }

    private func sendAsk() {
        let q = askText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        askFocused = false
        askText = ""
        appState.askInChat(prompt: appState.t("docs.askPromptPrefix", args: ["name": document.origName, "question": q]))
    }

    private nonisolated static func decodeThumbnail(from data: Data, maxPixelSize: Int) -> UIImage? {
        autoreleasepool {
            let sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
            guard let source = CGImageSourceCreateWithData(data as CFData, sourceOptions as CFDictionary) else {
                return UIImage(data: data)
            }
            let thumbOptions: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceShouldCacheImmediately: true,
                kCGImageSourceShouldCache: false,
                kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
            ]
            guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbOptions as CFDictionary) else {
                return UIImage(data: data)
            }
            return UIImage(cgImage: cgImage)
        }
    }
}
