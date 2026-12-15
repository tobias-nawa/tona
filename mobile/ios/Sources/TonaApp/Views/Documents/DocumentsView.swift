// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct DocumentsView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.colorScheme) private var scheme

    @State private var navigationPath: [TonaDocument] = []
    @State private var showScanner = false
    @State private var scanSessionGeneration: UInt64?

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        NavigationStack(path: $navigationPath) {
            VStack(spacing: 0) {
                folderStrip(palette: palette)
                Divider().overlay(palette.lineSubtle)

                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        if !appState.isHostReachable {
                            HostOnlyNoticeBanner(
                                message: appState.t("hostOnly.docsHint"),
                                accessibilityID: "docs.offlineNotice"
                            )
                            .padding(.top, 12)
                            .padding(.bottom, 6)
                        }

                        if !workspaceVM.pendingUploads.isEmpty {
                            pendingUploadsSection(palette: palette)
                        }

                        ForEach(workspaceVM.documents) { doc in
                            NavigationLink(value: doc) {
                                docRow(doc, palette: palette)
                            }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("doc.row.\(doc.id)")
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.bottom, 24)
                }
                .refreshable {
                    await workspaceVM.loadDocuments(
                        isOnline: appState.isHostReachable,
                        isDemoMode: appState.isDemoMode || appState.isUITesting
                    )
                }
            }
            .background(palette.sheet.ignoresSafeArea())
            .navigationTitle(appState.t("docs.heading"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(palette.sheet, for: .navigationBar)
            .toolbarBackground(.visible, for: .navigationBar)
            .navigationDestination(for: TonaDocument.self) { doc in
                DocumentDetailView(document: doc)
            }
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        scanSessionGeneration = workspaceVM.currentSessionGeneration
                        showScanner = true
                    } label: {
                        Label(appState.t("docs.scan"), systemImage: "doc.viewfinder")
                    }
                    .tint(palette.accent)
                    .accessibilityIdentifier("docs.scanButton")
                }
            }
            .fullScreenCover(isPresented: $showScanner) {
                DocumentScannerView(
                    onCompletedPDF: { pdfData in
                        showScanner = false
                        let capturedGen = scanSessionGeneration ?? workspaceVM.currentSessionGeneration
                        guard !appState.showOnboarding, workspaceVM.currentSessionGeneration == capturedGen else {
                            return
                        }
                        Task {
                            let result = await workspaceVM.uploadScannedDocument(
                                filename: "scan.pdf",
                                pdfData: pdfData,
                                isOnline: appState.isHostReachable,
                                isDemoMode: appState.isDemoMode,
                                expectedSessionGeneration: capturedGen
                            )
                            guard !appState.showOnboarding, workspaceVM.currentSessionGeneration == capturedGen else {
                                return
                            }
                            if let doc = result.document {
                                appState.showToast(appState.t("docs.savedToast", args: ["folder": doc.folder]))
                                navigationPath = [doc]
                            } else if result.queued {
                                appState.showToast(appState.t("docs.queuedToast", args: ["name": "scan.pdf"]))
                            } else {
                                appState.showToast(workspaceVM.errorMessage ?? appState.t("chat.uploadFailedToast"))
                            }
                        }
                    },
                    onCancel: { showScanner = false }
                )
                .tonaPrivacyCurtain()
            }
            .onChange(of: appState.showOnboarding) { _, onboarding in
                if onboarding {
                    showScanner = false
                }
            }
            .onChange(of: appState.pendingDocumentID) { _, newID in
                openPendingDocument(id: newID)
            }
            .onAppear {
                openPendingDocument(id: appState.pendingDocumentID)
            }
        }
    }

    private func pendingUploadsSection(palette: TonaPalette) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(appState.t("docs.pendingUploadsTitle"))
                .font(TonaFont.caption(weight: .semibold))
                .foregroundStyle(palette.muted)
                .padding(.top, 12)
            ForEach(workspaceVM.pendingUploads) { item in
                HStack(spacing: 10) {
                    Image(systemName: "arrow.up.doc")
                        .font(TonaFont.callout())
                        .foregroundStyle(palette.accent)
                        .frame(width: 34, height: 34)
                        .background(palette.activeSoft)
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.filename)
                            .font(TonaFont.subheadline(weight: .medium))
                            .foregroundStyle(palette.ink)
                            .lineLimit(1)
                        Text(appState.t("docs.queuedBadge"))
                            .font(TonaFont.caption2())
                            .foregroundStyle(palette.accent)
                            .accessibilityIdentifier("docs.queuedBadge")
                    }
                    Spacer()
                }
                .padding(10)
                .background(palette.subpane)
                .overlay(
                    RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                        .stroke(palette.line, lineWidth: 1)
                )
                .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
            }
            Divider().overlay(palette.lineSubtle).padding(.top, 6)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("docs.pendingUploadsSection")
    }

    private func folderStrip(palette: TonaPalette) -> some View {
        let folders = ["all"] + workspaceVM.documentFolders
        return ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(folders, id: \.self) { folder in
                    let active = workspaceVM.selectedFolder == folder
                    Button {
                        workspaceVM.selectedFolder = folder
                        Task {
                            await workspaceVM.loadDocuments(
                                isOnline: appState.isHostReachable,
                                isDemoMode: appState.isDemoMode || appState.isUITesting
                            )
                        }
                    } label: {
                        Text(folder == "all" ? appState.t("docs.all") : folder)
                            .font(TonaFont.footnote(weight: active ? .semibold : .medium))
                            .foregroundStyle(active ? palette.accent : palette.inkSoft)
                            .padding(.horizontal, 12)
                            .frame(minHeight: 30)
                            .background(active ? palette.activeSoft : palette.surface)
                            .overlay(
                                Capsule().stroke(active ? palette.accent : Color.clear, lineWidth: 1)
                            )
                            .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
        }
    }

    private func docRow(_ doc: TonaDocument, palette: TonaPalette) -> some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Image(systemName: "doc.text")
                    .font(TonaFont.callout())
                    .foregroundStyle(palette.inkSoft)
                    .frame(width: 36, height: 36)
                    .background(palette.surface)
                    .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))

                VStack(alignment: .leading, spacing: 2) {
                    Text(doc.displayTitle)
                        .font(TonaFont.subheadline(weight: .medium))
                        .foregroundStyle(palette.ink)
                        .lineLimit(1)
                    Text(doc.folder)
                        .font(TonaFont.caption())
                        .foregroundStyle(palette.muted)
                }

                Spacer(minLength: 8)

                VStack(alignment: .trailing, spacing: 2) {
                    Text(doc.displayAmount)
                        .font(TonaFont.mono(.footnote, weight: .semibold))
                        .foregroundStyle(palette.ink)
                    Text(doc.docDate)
                        .font(TonaFont.caption2())
                        .foregroundStyle(palette.muted)
                }

                Image(systemName: "chevron.right")
                    .font(TonaFont.caption(weight: .semibold))
                    .foregroundStyle(palette.faint)
            }
            .frame(minHeight: 60)
            .contentShape(Rectangle())
            Divider().overlay(palette.lineSubtle)
        }
    }

    private func openPendingDocument(id: String?) {
        guard let id else { return }
        appState.pendingDocumentID = nil
        Task {
            if let doc = await workspaceVM.fetchDocument(id: id, isOnline: appState.isHostReachable) {
                navigationPath = [doc]
            }
        }
    }
}
