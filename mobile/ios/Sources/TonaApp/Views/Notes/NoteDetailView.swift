// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct NoteDetailView: View {
    public let notePath: String

    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.colorScheme) private var scheme

    @State private var page: NotePage?
    @State private var bodyText: String = ""
    @State private var versions: [NoteVersion] = []
    @State private var showHistory = false
    @State private var versionIndex: Double = 0
    @State private var isEditing = false

    public init(notePath: String) {
        self.notePath = notePath
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(spacing: 0) {
            if showHistory && !versions.isEmpty {
                versionScrubber(palette: palette)
            }

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    Text(page?.name ?? notePath)
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundStyle(palette.ink)

                    if isEditing {
                        TextEditor(text: $bodyText)
                            .font(.system(size: 13.5, design: .monospaced))
                            .foregroundStyle(palette.ink)
                            .scrollContentBackground(.hidden)
                            .padding(10)
                            .frame(minHeight: 380)
                            .background(palette.subpane)
                            .overlay(
                                RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                                    .stroke(palette.lineStrong, lineWidth: 1)
                            )
                            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                    } else {
                        Text(bodyText)
                            .font(.system(size: 14.5))
                            .lineSpacing(5)
                            .foregroundStyle(palette.inkBody)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                .padding(16)
            }
        }
        .background(palette.sheet.ignoresSafeArea())
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                Button(appState.t("notes.versionHistory")) {
                    withAnimation(.easeInOut(duration: 0.14)) {
                        showHistory.toggle()
                    }
                }
                .font(.system(size: 13.5, weight: .medium))
                .foregroundStyle(palette.inkSoft)

                Button(isEditing ? appState.t("common.done") : appState.t("notes.edit")) {
                    toggleEditMode()
                }
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(palette.accent)
            }
        }
        .task {
            await loadNote()
        }
    }

    private func versionScrubber(palette: TonaPalette) -> some View {
        let idx = min(max(0, Int(versionIndex.rounded())), versions.count - 1)
        let currentVer = versions[idx]
        return VStack(spacing: 6) {
            HStack {
                Text(appState.t("notes.versionHistory"))
                    .font(.system(size: 12))
                    .foregroundStyle(palette.muted)
                Spacer()
                Text(currentVer.displayLabel)
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundStyle(palette.accent)
            }
            if versions.count > 1 {
                Slider(
                    value: $versionIndex,
                    in: 0...Double(versions.count - 1),
                    step: 1
                )
                .tint(palette.accent)
                .onChange(of: versionIndex) { _, newValue in
                    let target = min(max(0, Int(newValue.rounded())), versions.count - 1)
                    let versionID = versions[target].id
                    Task {
                        if let text = await workspaceVM.fetchNoteVersionText(path: notePath, versionID: versionID) {
                            bodyText = text
                        }
                    }
                }
            }
            Divider().overlay(palette.lineSubtle)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(palette.subpane)
    }

    private func loadNote() async {
        async let fetchedPage = workspaceVM.fetchNotePage(path: notePath)
        async let fetchedVersions = workspaceVM.fetchNoteVersions(path: notePath)
        let (loadedPage, loadedVersions) = await (fetchedPage, fetchedVersions)
        page = loadedPage
        bodyText = loadedPage?.text ?? ""
        versions = loadedVersions
        versionIndex = Double(max(0, loadedVersions.count - 1))
    }

    private func toggleEditMode() {
        if isEditing, let current = page {
            Task {
                if let saved = await workspaceVM.saveNotePage(path: current.path, text: bodyText, rev: current.rev) {
                    page = saved
                    versions = await workspaceVM.fetchNoteVersions(path: notePath)
                    versionIndex = Double(max(0, versions.count - 1))
                    await workspaceVM.loadNotes()
                }
            }
        }
        isEditing.toggle()
    }
}
