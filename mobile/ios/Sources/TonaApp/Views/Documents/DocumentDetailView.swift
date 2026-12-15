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
    @Environment(\.dismiss) private var dismiss

    @State private var detailTab: DocDetailTab = .summary
    @State private var hydratedDocument: TonaDocument?
    @State private var previewImage: UIImage?
    @State private var showZoomViewer = false
    @State private var isUnavailable = false
    @State private var syncEvictTask: Task<Void, Never>?
    @State private var askText = ""
    @FocusState private var askFocused: Bool

    private var activeDocument: TonaDocument {
        if let hydrated = hydratedDocument, hydrated.id == document.id {
            return hydrated
        }
        return document
    }

    public init(document: TonaDocument) {
        self.document = document
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(activeDocument.displayTitle)
                            .font(TonaFont.title3())
                            .foregroundStyle(palette.ink)
                        Text("\(activeDocument.origName) \u{00B7} \(activeDocument.folder) \u{00B7} \(activeDocument.docDate)")
                            .font(TonaFont.mono(.caption))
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
                Text(activeDocument.displayAmount)
                    .font(TonaFont.mono(.footnote, weight: .semibold))
                    .foregroundStyle(palette.muted)
            }
        }
        .task(id: document.id) {
            await loadDocument()
        }
        .onChange(of: appState.syncSnapshot.lastSyncDate) { _, newDate in
            guard newDate != nil else { return }
            syncEvictTask?.cancel()
            syncEvictTask = Task { await reconcileAfterSync() }
        }
        .onDisappear {
            syncEvictTask?.cancel()
            syncEvictTask = nil
        }
        .fullScreenCover(isPresented: $showZoomViewer) {
            DocumentZoomViewer(document: activeDocument, initialImage: previewImage)
                .tonaPrivacyCurtain()
        }
    }

    private func evictUnavailableDocument() {
        hydratedDocument = nil
        previewImage = nil
        showZoomViewer = false
        isUnavailable = true
        workspaceVM.removeSearchHit(kind: "document", src: document.id)
        dismiss()
    }

    private func loadDocument() async {
        syncEvictTask?.cancel()
        syncEvictTask = nil
        hydratedDocument = nil
        previewImage = nil
        showZoomViewer = false
        isUnavailable = false
        let requestedID = document.id
        if document.isLocalScope {
            evictUnavailableDocument()
            return
        }
        if appState.isHostReachable {
            guard let detailed = await workspaceVM.fetchDocument(
                id: requestedID,
                isOnline: true,
                forceRemote: true
            ) else {
                guard !Task.isCancelled, requestedID == document.id else { return }
                evictUnavailableDocument()
                return
            }
            guard !Task.isCancelled, detailed.id == document.id else { return }
            hydratedDocument = detailed
        }
        guard !Task.isCancelled, !isUnavailable else { return }
        if let data = await workspaceVM.fetchPreviewData(documentID: requestedID, isOnline: appState.isHostReachable) {
            let decoded = await Task.detached(priority: .userInitiated) {
                Self.decodeThumbnail(from: data, maxPixelSize: 600)
            }.value
            if !Task.isCancelled, !isUnavailable, requestedID == document.id, let decoded {
                previewImage = decoded
            }
        }
    }

    private func reconcileAfterSync() async {
        guard !appState.isDemoMode, !appState.isUITesting, !isUnavailable else { return }
        let requestedID = document.id
        if let cached = await appState.offlineStore.cachedDocument(id: requestedID) {
            guard !Task.isCancelled, requestedID == document.id, !isUnavailable else { return }
            hydratedDocument = hydratedDocument.map { cached.preservingDetails(from: $0) } ?? cached
            return
        }
        guard !Task.isCancelled, requestedID == document.id, !isUnavailable else { return }
        if appState.isHostReachable {
            if let detailed = await workspaceVM.fetchDocument(
                id: requestedID,
                isOnline: true,
                forceRemote: true
            ) {
                guard !Task.isCancelled, detailed.id == document.id, !isUnavailable else { return }
                hydratedDocument = detailed
                return
            }
        }
        guard !Task.isCancelled, requestedID == document.id, !isUnavailable else { return }
        evictUnavailableDocument()
    }

    private func previewCard(palette: TonaPalette) -> some View {
        Button {
            guard !isUnavailable else { return }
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
                        .font(TonaFont.subheadline(weight: .semibold))
                        .foregroundStyle(palette.ink)
                    Text(appState.t("docs.previewSub"))
                        .font(TonaFont.footnote())
                        .foregroundStyle(palette.muted)
                    Text(appState.t("docs.pagesWithExt", args: [
                        "n": String(activeDocument.pageCount ?? 1),
                        "ext": (activeDocument.fileExt ?? "pdf").uppercased(),
                    ]))
                        .font(TonaFont.mono(.caption, weight: .medium))
                        .foregroundStyle(palette.accent)
                        .padding(.top, 4)
                }
                Spacer()
                Image(systemName: "chevron.right")
                    .font(TonaFont.caption(weight: .semibold))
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
        .disabled(isUnavailable)
    }

    private var paperPlaceholderThumb: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(String(activeDocument.displayTitle.prefix(14)))
                .font(TonaFont.caption2(weight: .bold))
                .minimumScaleFactor(0.6)
                .foregroundStyle(Color(hex: 0x102A43))
                .lineLimit(1)
            RoundedRectangle(cornerRadius: 1.5).fill(Color(hex: 0xD5DCE6)).frame(height: 3)
            RoundedRectangle(cornerRadius: 1.5).fill(Color(hex: 0xD5DCE6)).frame(width: 48, height: 3)
            RoundedRectangle(cornerRadius: 1.5).fill(Color(hex: 0xD5DCE6)).frame(width: 36, height: 3)
            RoundedRectangle(cornerRadius: 1.5).fill(Color(hex: 0xD5DCE6)).frame(height: 3)
            Spacer()
            Text(activeDocument.displayAmount)
                .font(TonaFont.mono(.caption2, weight: .bold))
                .minimumScaleFactor(0.6)
                .lineLimit(1)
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
                .font(TonaFont.caption2(weight: .semibold))
                .foregroundStyle(palette.muted)
            Text(activeDocument.summary ?? appState.t("docs.noSummary"))
                .font(TonaFont.subheadline())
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
            ForEach(activeDocument.lineItems ?? []) { row in
                HStack(alignment: .firstTextBaseline, spacing: 12) {
                    Text(row.service)
                        .font(TonaFont.subheadline())
                        .foregroundStyle(palette.inkBody)
                    Spacer()
                    Text(row.formattedAmount)
                        .font(TonaFont.mono(.subheadline, weight: .medium))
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
                    .font(TonaFont.body())
                    .foregroundStyle(palette.ink)
                    .focused($askFocused)
                    .disabled(!online)
                    .onSubmit { sendAsk() }
                Button(action: sendAsk) {
                    Image(systemName: "arrow.up")
                        .font(TonaFont.subheadline(weight: .semibold))
                        .foregroundStyle(palette.ctaInk)
                        .frame(width: 34, height: 34)
                        .background(online ? palette.cta : palette.muted.opacity(0.45))
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(!online || askText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .accessibilityLabel(appState.t("common.send"))
                .accessibilityIdentifier("doc.detail.sendButton")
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
        appState.askInChat(prompt: appState.t("docs.askPromptPrefix", args: ["name": activeDocument.origName, "question": q]))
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
