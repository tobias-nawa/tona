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

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        NavigationStack(path: $navigationPath) {
            VStack(spacing: 0) {
                folderStrip(palette: palette)
                Divider().overlay(palette.lineSubtle)

                ScrollView {
                    LazyVStack(spacing: 0) {
                        ForEach(workspaceVM.documents) { doc in
                            NavigationLink(value: doc) {
                                docRow(doc, palette: palette)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.bottom, 24)
                }
                .refreshable { await workspaceVM.loadDocuments() }
            }
            .background(palette.sheet.ignoresSafeArea())
            .navigationTitle(appState.t("docs.heading"))
            .navigationBarTitleDisplayMode(.inline)
            .navigationDestination(for: TonaDocument.self) { doc in
                DocumentDetailView(document: doc)
            }
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(appState.t("docs.heading"))
                            .font(.system(size: 20, weight: .semibold))
                            .foregroundStyle(palette.ink)
                        Text("\(workspaceVM.documents.count)")
                            .font(.system(size: 12.5, weight: .medium, design: .monospaced))
                            .foregroundStyle(palette.muted)
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showScanner = true
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "doc.viewfinder")
                                .font(.system(size: 13))
                            Text(appState.t("docs.scan"))
                                .font(.system(size: 13, weight: .medium))
                        }
                        .foregroundStyle(palette.ctaInk)
                        .padding(.horizontal, 10)
                        .frame(height: 34)
                        .background(palette.cta)
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                    }
                }
            }
            .fullScreenCover(isPresented: $showScanner) {
                DocumentScannerView(
                    onCompletedPDF: { pdfData in
                        showScanner = false
                        Task {
                            if let doc = await workspaceVM.uploadScannedDocument(filename: "scan.pdf", pdfData: pdfData) {
                                appState.showToast("Saved & auto-filed to \(doc.folder)")
                                navigationPath = [doc]
                            }
                        }
                    },
                    onCancel: { showScanner = false }
                )
            }
            .onChange(of: appState.pendingDocumentID) { _, newID in
                openPendingDocument(id: newID)
            }
            .onAppear {
                openPendingDocument(id: appState.pendingDocumentID)
            }
        }
    }

    private func folderStrip(palette: TonaPalette) -> some View {
        let folders = ["all"] + workspaceVM.documentFolders
        return ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(folders, id: \.self) { folder in
                    let active = workspaceVM.selectedFolder == folder
                    Button {
                        workspaceVM.selectedFolder = folder
                        Task { await workspaceVM.loadDocuments() }
                    } label: {
                        Text(folder == "all" ? appState.t("docs.all") : folder)
                            .font(.system(size: 12.5, weight: active ? .semibold : .medium))
                            .foregroundStyle(active ? palette.accent : palette.inkSoft)
                            .padding(.horizontal, 12)
                            .frame(height: 30)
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
                    .font(.system(size: 15))
                    .foregroundStyle(palette.inkSoft)
                    .frame(width: 36, height: 36)
                    .background(palette.surface)
                    .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))

                VStack(alignment: .leading, spacing: 2) {
                    Text(doc.displayTitle)
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(palette.ink)
                        .lineLimit(1)
                    Text(doc.folder)
                        .font(.system(size: 12))
                        .foregroundStyle(palette.muted)
                }

                Spacer(minLength: 8)

                VStack(alignment: .trailing, spacing: 2) {
                    Text(doc.displayAmount)
                        .font(.system(size: 13, weight: .semibold, design: .monospaced))
                        .foregroundStyle(palette.ink)
                    Text(doc.docDate)
                        .font(.system(size: 11.5))
                        .foregroundStyle(palette.muted)
                }

                Image(systemName: "chevron.right")
                    .font(.system(size: 12, weight: .semibold))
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
            if let doc = await workspaceVM.fetchDocument(id: id) {
                navigationPath = [doc]
            }
        }
    }
}
