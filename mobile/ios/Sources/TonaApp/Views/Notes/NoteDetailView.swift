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
    @State private var editBaselineText: String = ""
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
                            .font(TonaFont.title3())
                            .foregroundStyle(palette.ink)
                        Spacer()
                        if isPendingSync {
                            Text(appState.t("sync.pendingBadge"))
                                .font(TonaFont.caption2(weight: .semibold))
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
                            .font(TonaFont.mono(.subheadline))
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
                        MarkdownBodyView(markdown: bodyText, palette: palette)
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
                            if showHistory {
                                closeHistoryAndRestoreCurrent()
                            } else {
                                showHistory = true
                            }
                        }
                    } label: {
                        Image(systemName: "clock.arrow.circlepath")
                    }
                    .accessibilityLabel(appState.t("notes.versionHistory"))
                }

                Button(isEditing ? appState.t("common.done") : appState.t("notes.edit")) {
                    toggleEditMode()
                }
                .font(TonaFont.subheadline(weight: .semibold))
                .foregroundStyle(palette.accent)
                .accessibilityIdentifier("note.editButton")
            }
        }
        .task(id: notePath) {
            await loadNote()
        }
    }

    private func versionScrubber(palette: TonaPalette) -> some View {
        let idx = min(max(0, Int(versionIndex.rounded())), versions.count - 1)
        let currentVer = versions[idx]
        return VStack(spacing: 6) {
            HStack {
                Text(appState.t("notes.versionHistory"))
                    .font(TonaFont.caption())
                    .foregroundStyle(palette.muted)
                Spacer()
                Text(currentVer.displayLabel)
                    .font(TonaFont.mono(.caption, weight: .semibold))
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
                    let target = min(max(0, Int(newValue.rounded())), max(0, versions.count - 1))
                    guard versions.indices.contains(target) else { return }
                    let selected = versions[target]
                    if selected.id == NoteVersion.currentSentinelID {
                        bodyText = page?.text ?? ""
                        return
                    }
                    let expectedIndex = target
                    Task {
                        if let text = await workspaceVM.fetchNoteVersionText(
                            path: notePath,
                            versionID: selected.id,
                            isOnline: appState.isHostReachable
                        ) {
                            if !isEditing && showHistory && Int(versionIndex.rounded()) == expectedIndex {
                                bodyText = text
                            }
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

    private func closeHistoryAndRestoreCurrent() {
        showHistory = false
        versionIndex = Double(max(0, versions.count - 1))
        bodyText = page?.text ?? ""
    }

    private func loadNote() async {
        showHistory = false
        isEditing = false
        let online = appState.isHostReachable
        async let fetchedPage = workspaceVM.fetchNotePage(path: notePath, isOnline: online)
        async let fetchedVersions = workspaceVM.fetchNoteVersions(path: notePath, isOnline: online)
        let (loadedPage, loadedVersions) = await (fetchedPage, fetchedVersions)
        page = loadedPage
        bodyText = loadedPage?.text ?? ""
        versions = NoteVersion.chronologicalTimeline(
            from: loadedVersions,
            currentLabel: appState.t("notes.versionCurrent")
        )
        versionIndex = Double(max(0, versions.count - 1))
    }

    private func toggleEditMode() {
        if isEditing {
            isEditing = false
            guard bodyText != editBaselineText else { return }
            let currentName = page?.name ?? notePath
            let currentRev = page?.rev ?? ""
            let currentSyncRev = page?.syncRev
            let pathToSave = page?.path ?? notePath
            let textToSave = bodyText
            Task {
                if let saved = await workspaceVM.saveNotePage(
                    path: pathToSave,
                    name: currentName,
                    text: textToSave,
                    rev: currentRev,
                    syncRev: currentSyncRev
                ) {
                    page = saved
                    let loadedVersions = await workspaceVM.fetchNoteVersions(
                        path: notePath,
                        isOnline: appState.isHostReachable
                    )
                    versions = NoteVersion.chronologicalTimeline(
                        from: loadedVersions,
                        currentLabel: appState.t("notes.versionCurrent")
                    )
                    versionIndex = Double(max(0, versions.count - 1))
                }
            }
        } else {
            if showHistory || (!versions.isEmpty && Int(versionIndex.rounded()) != versions.count - 1) {
                closeHistoryAndRestoreCurrent()
            }
            editBaselineText = bodyText
            isEditing = true
        }
    }
}
