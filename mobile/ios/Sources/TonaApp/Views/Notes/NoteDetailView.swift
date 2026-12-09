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
        let isPendingSync = appState.syncSnapshot.pendingNotePaths.contains(notePath)
        let matchingConflict = appState.syncSnapshot.conflictNotices.first { $0.originalPath == notePath }

        VStack(spacing: 0) {
            if showHistory && !versions.isEmpty {
                versionScrubber(palette: palette)
            }

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if let conflict = matchingConflict {
                        NoteConflictBanner(
                            notice: conflict,
                            onOpenCopy: { appState.openNote(path: conflict.conflictCopyPath) },
                            onDismiss: { Task { await appState.dismissConflictNotice(id: conflict.id) } }
                        )
                    }

                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(page?.name ?? notePath)
                            .font(.system(size: 20, weight: .semibold))
                            .foregroundStyle(palette.ink)
                        Spacer()
                        if isPendingSync {
                            Text(appState.t("sync.pendingBadge"))
                                .font(.system(size: 11.5, weight: .semibold))
                                .foregroundStyle(palette.accent)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(palette.activeSoft)
                                .clipShape(Capsule())
                                .accessibilityIdentifier("note.pendingSyncBadge")
                        }
                    }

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
                            .accessibilityIdentifier("note.editor")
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
        .toolbarBackground(palette.sheet, for: .navigationBar)
        .toolbarBackground(.visible, for: .navigationBar)
        .scrollDismissesKeyboard(.interactively)
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                if !versions.isEmpty {
                    Button {
                        withAnimation(.easeInOut(duration: 0.14)) {
                            showHistory.toggle()
                        }
                    } label: {
                        Image(systemName: "clock.arrow.circlepath")
                    }
                    .accessibilityLabel(appState.t("notes.versionHistory"))
                }

                Button(isEditing ? appState.t("common.done") : appState.t("notes.edit")) {
                    toggleEditMode()
                }
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(palette.accent)
                .accessibilityIdentifier("note.editButton")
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
                        if let text = await workspaceVM.fetchNoteVersionText(
                            path: notePath,
                            versionID: versionID,
                            isOnline: appState.isHostReachable
                        ) {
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
        let online = appState.isHostReachable
        async let fetchedPage = workspaceVM.fetchNotePage(path: notePath, isOnline: online)
        async let fetchedVersions = workspaceVM.fetchNoteVersions(path: notePath, isOnline: online)
        let (loadedPage, loadedVersions) = await (fetchedPage, fetchedVersions)
        page = loadedPage
        bodyText = loadedPage?.text ?? ""
        versions = loadedVersions
        versionIndex = Double(max(0, loadedVersions.count - 1))
    }

    private func toggleEditMode() {
        if isEditing {
            let currentName = page?.name ?? notePath
            let currentRev = page?.rev ?? "1"
            let pathToSave = page?.path ?? notePath
            Task {
                if let saved = await workspaceVM.saveNotePage(
                    path: pathToSave,
                    name: currentName,
                    text: bodyText,
                    rev: currentRev
                ) {
                    page = saved
                    versions = await workspaceVM.fetchNoteVersions(path: notePath, isOnline: appState.isHostReachable)
                    versionIndex = Double(max(0, versions.count - 1))
                }
            }
        }
        isEditing.toggle()
    }
}
