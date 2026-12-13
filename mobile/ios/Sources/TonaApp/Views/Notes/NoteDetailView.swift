// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct NoteDetailView: View {
    public let notePath: String

    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.colorScheme) private var scheme
    @Environment(\.scenePhase) private var scenePhase

    @State private var page: NotePage?
    @State private var bodyText: String = ""
    @State private var editBaselineText: String = ""
    @State private var versions: [NoteVersion] = []
    @State private var showHistory = false
    @State private var versionIndex: Double = 0
    @State private var isEditing = false
    @State private var isReloading = false
    @State private var isBodyLoaded = false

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
                .disabled(!isEditing && (isReloading || !isBodyLoaded))
                .accessibilityIdentifier("note.editButton")
            }
        }
        .task(id: notePath) {
            await loadNote()
        }
        .onDisappear {
            commitPendingEdit(exitEditing: true)
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .inactive || newPhase == .background {
                commitPendingEdit(exitEditing: false)
            }
        }
        .onChange(of: appState.syncSnapshot) { _, _ in
            Task {
                await reloadIfInvalidated()
            }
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
        if page == nil {
            isBodyLoaded = false
        }
        Task {
            await reloadIfInvalidated()
        }
    }

    private func loadNote() async {
        commitPendingEdit(exitEditing: true)
        showHistory = false
        isEditing = false
        isBodyLoaded = false
        isReloading = true
        defer { isReloading = false }
        let online = appState.isHostReachable
        async let fetchedPage = workspaceVM.fetchNotePage(path: notePath, isOnline: online)
        async let fetchedVersions = workspaceVM.fetchNoteVersions(path: notePath, isOnline: online)
        let (loadedPage, loadedVersions) = await (fetchedPage, fetchedVersions)
        let targetPath = loadedPage?.path ?? notePath
        let needsFetch = await workspaceVM.noteNeedsRemoteFetch(path: targetPath)
        page = loadedPage
        isBodyLoaded = loadedPage != nil && !needsFetch
        if !isEditing {
            bodyText = loadedPage?.text ?? ""
            editBaselineText = bodyText
        }
        versions = NoteVersion.chronologicalTimeline(
            from: loadedVersions,
            currentLabel: appState.t("notes.versionCurrent")
        )
        versionIndex = Double(max(0, versions.count - 1))
    }

    private func commitPendingEdit(exitEditing: Bool) {
        guard isEditing, isBodyLoaded, let outgoingPage = page, bodyText != editBaselineText else {
            return
        }
        let pathToSave = outgoingPage.path
        let nameToSave = outgoingPage.name
        let revToSave = outgoingPage.rev
        let syncRevToSave = outgoingPage.syncRev
        let textToSave = bodyText
        editBaselineText = textToSave
        if exitEditing {
            isEditing = false
        }
        let vm = workspaceVM
        Task {
            let saved = await vm.saveNotePage(
                path: pathToSave,
                name: nameToSave,
                text: textToSave,
                rev: revToSave,
                syncRev: syncRevToSave
            )
            if !exitEditing, let saved, page?.path == pathToSave {
                page = saved
            }
        }
    }

    private func refreshVersions(isOnline: Bool) async {
        let loadedVersions = await workspaceVM.fetchNoteVersions(path: notePath, isOnline: isOnline)
        versions = NoteVersion.chronologicalTimeline(
            from: loadedVersions,
            currentLabel: appState.t("notes.versionCurrent")
        )
        versionIndex = Double(max(0, versions.count - 1))
    }

    private func reloadIfInvalidated() async {
        guard !isEditing, !isReloading else { return }
        let cleanPath = page?.path ?? notePath
        let needsReload = await workspaceVM.noteNeedsRemoteFetch(path: cleanPath)
        guard needsReload else {
            isBodyLoaded = page != nil
            return
        }
        isBodyLoaded = false
        guard appState.isHostReachable else { return }
        isReloading = true
        defer { isReloading = false }
        let refreshed = await workspaceVM.fetchNotePage(path: cleanPath, isOnline: true)
        let stillNeedsFetch = await workspaceVM.noteNeedsRemoteFetch(path: cleanPath)
        let loaded = refreshed != nil && !stillNeedsFetch
        isBodyLoaded = loaded
        if loaded, let refreshed {
            page = refreshed
            if !isEditing && !showHistory {
                bodyText = refreshed.text
            }
            await refreshVersions(isOnline: true)
        }
    }

    private func toggleEditMode() {
        if isEditing {
            finishEditingAndSave()
        } else {
            beginEditingIfLoaded()
        }
    }

    private func finishEditingAndSave() {
        isEditing = false
        guard bodyText != editBaselineText else {
            Task {
                await reloadIfInvalidated()
            }
            return
        }
        let currentName = page?.name ?? notePath
        let currentRev = page?.rev ?? ""
        let currentSyncRev = page?.syncRev
        let pathToSave = page?.path ?? notePath
        let textToSave = bodyText
        editBaselineText = textToSave
        let priorConflictIDs = Set(
            appState.syncSnapshot.conflictNotices
                .filter { $0.originalPath == pathToSave }
                .map(\.id)
        )
        isReloading = true
        Task {
            defer { isReloading = false }
            guard let saved = await workspaceVM.saveNotePage(
                path: pathToSave,
                name: currentName,
                text: textToSave,
                rev: currentRev,
                syncRev: currentSyncRev
            ) else {
                let needsFetch = await workspaceVM.noteNeedsRemoteFetch(path: pathToSave)
                isBodyLoaded = page != nil && !needsFetch
                return
            }
            let online = appState.isHostReachable
            let hasNewConflict = appState.syncSnapshot.conflictNotices.contains {
                $0.originalPath == pathToSave && !priorConflictIDs.contains($0.id)
            }
            let needsReload = await workspaceVM.noteNeedsRemoteFetch(path: pathToSave)
            var resolved = saved
            if online && (saved.text.isEmpty || hasNewConflict || needsReload) {
                if let refreshed = await workspaceVM.fetchNotePage(
                    path: pathToSave,
                    isOnline: true,
                    forceRemote: hasNewConflict
                ) {
                    resolved = refreshed
                }
            }
            let finalNeedsFetch = await workspaceVM.noteNeedsRemoteFetch(path: pathToSave)
            isBodyLoaded = !finalNeedsFetch
            page = resolved
            if !isEditing && !showHistory {
                bodyText = resolved.text
            }
            await refreshVersions(isOnline: online)
        }
    }

    private func beginEditingIfLoaded() {
        guard !isReloading, isBodyLoaded else { return }
        let cleanPath = page?.path ?? notePath
        isReloading = true
        Task {
            defer { isReloading = false }
            guard !isEditing else { return }
            let needsFetch = await workspaceVM.noteNeedsRemoteFetch(path: cleanPath)
            if needsFetch {
                isBodyLoaded = false
                guard appState.isHostReachable else { return }
                let refreshed = await workspaceVM.fetchNotePage(path: cleanPath, isOnline: true)
                let stillNeedsFetch = await workspaceVM.noteNeedsRemoteFetch(path: cleanPath)
                let loaded = refreshed != nil && !stillNeedsFetch
                isBodyLoaded = loaded
                guard loaded, let refreshed else { return }
                page = refreshed
                await refreshVersions(isOnline: true)
            }
            if showHistory || (!versions.isEmpty && Int(versionIndex.rounded()) != versions.count - 1) {
                showHistory = false
                versionIndex = Double(max(0, versions.count - 1))
                bodyText = page?.text ?? ""
            } else if let currentText = page?.text {
                bodyText = currentText
            }
            editBaselineText = bodyText
            isEditing = true
        }
    }
}
