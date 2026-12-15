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
    @Environment(\.dismiss) private var dismiss

    @State private var page: NotePage?
    @State private var bodyText: String = ""
    @State private var editBaselineText: String = ""
    @State private var versions: [NoteVersion] = []
    @State private var showHistory = false
    @State private var versionIndex: Double = 0
    @State private var isEditing = false
    @State private var isReloading = false
    @State private var reloadPending = false
    @State private var isBodyLoaded = false
    @State private var activePath: String
    @State private var loadGeneration = UUID()
    @State private var editSessionGeneration: UInt64?
    @State private var saveTask: Task<Void, Never>?
    @State private var reloadTask: Task<Void, Never>?
    @State private var editTask: Task<Void, Never>?
    @State private var versionPreviewTask: Task<Void, Never>?

    public init(notePath: String) {
        self.notePath = notePath
        _activePath = State(initialValue: notePath)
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
                            if showHistory { closeHistoryAndRestoreCurrent() } else { showHistory = true }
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
        .onChange(of: notePath) { _, newPath in
            commitPendingEdit(exitEditing: true)
            cancelPendingTasks()
            loadGeneration = UUID()
            activePath = newPath
        }
        .onDisappear {
            commitPendingEdit(exitEditing: true)
            loadGeneration = UUID()
            cancelPendingTasks()
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .inactive || newPhase == .background {
                commitPendingEdit(exitEditing: false)
            }
        }
        .onChange(of: appState.syncSnapshot) { _, _ in
            scheduleReload()
        }
        .onChange(of: isReloading) { _, nowReloading in
            // A sync change that arrived mid-reload would otherwise be lost.
            guard !nowReloading, reloadPending else { return }
            reloadPending = false
            scheduleReload()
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
                Slider(value: $versionIndex, in: 0...Double(versions.count - 1), step: 1)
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
                        let generation = loadGeneration
                        let expectedPath = activePath
                        versionPreviewTask?.cancel()
                        versionPreviewTask = Task {
                            let text = await workspaceVM.fetchNoteVersionText(
                                path: expectedPath, versionID: selected.id, isOnline: appState.isHostReachable
                            )
                            guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
                            if let text {
                                if !isEditing && showHistory && Int(versionIndex.rounded()) == expectedIndex { bodyText = text }
                            } else if await appState.offlineStore.cachedNote(path: expectedPath) == nil {
                                guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
                                dismissUnavailableNote()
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

    private func endReload(_ generation: UUID, path expectedPath: String) {
        if isCurrent(generation, path: expectedPath) { isReloading = false }
    }

    private func scheduleReload() { reloadTask?.cancel(); reloadTask = Task { await reloadIfInvalidated() } }

    private func isCurrent(_ generation: UUID, path expectedPath: String) -> Bool {
        loadGeneration == generation && activePath == expectedPath
    }

    private func cancelPendingTasks() {
        saveTask?.cancel(); saveTask = nil
        reloadTask?.cancel(); reloadTask = nil
        editTask?.cancel(); editTask = nil
        versionPreviewTask?.cancel(); versionPreviewTask = nil
    }

    private func closeHistoryAndRestoreCurrent() {
        showHistory = false
        versionIndex = Double(max(0, versions.count - 1))
        bodyText = page?.text ?? ""
        if page == nil { isBodyLoaded = false }
        scheduleReload()
    }

    private func clearUnavailableNote() {
        page = nil
        isEditing = false
        isBodyLoaded = false
        bodyText = ""
        editBaselineText = ""
        versions = []
        versionIndex = 0
        showHistory = false
    }

    private func dismissUnavailableNote() {
        clearUnavailableNote()
        dismiss()
    }

    private func loadNote() async {
        commitPendingEdit(exitEditing: true)
        cancelPendingTasks()
        let generation = UUID()
        let expectedPath = notePath
        let sessionGen = workspaceVM.currentSessionGeneration
        loadGeneration = generation
        activePath = expectedPath
        editSessionGeneration = sessionGen
        showHistory = false
        isEditing = false
        isBodyLoaded = false
        isReloading = true
        defer { endReload(generation, path: expectedPath) }
        let online = appState.isHostReachable
        let loadedPage = await workspaceVM.fetchNotePage(path: expectedPath, isOnline: online)
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        guard let loadedPage else {
            dismissUnavailableNote()
            return
        }
        let needsFetch = await workspaceVM.noteNeedsRemoteFetch(path: loadedPage.path)
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        page = loadedPage
        isBodyLoaded = !needsFetch
        if !isEditing {
            bodyText = loadedPage.text
            editBaselineText = bodyText
        }
        await refreshVersions(isOnline: online, path: expectedPath, generation: generation)
    }

    private func commitPendingEdit(exitEditing: Bool) {
        guard isEditing, isBodyLoaded, let outgoingPage = page, bodyText != editBaselineText, !workspaceVM.refusesOversizedNote(bodyText) else {
            return
        }
        guard !appState.showOnboarding,
              let capturedSessionGen = editSessionGeneration,
              workspaceVM.currentSessionGeneration == capturedSessionGen else {
            if exitEditing { isEditing = false }
            return
        }
        let generation = loadGeneration
        let expectedPath = activePath
        let pathToSave = outgoingPage.path
        let textToSave = bodyText
        let previousBaseline = editBaselineText
        editBaselineText = textToSave
        if exitEditing { isEditing = false }
        let vm = workspaceVM
        Task {
            let saved = await vm.saveNotePage(
                path: pathToSave, name: outgoingPage.name, text: textToSave,
                rev: outgoingPage.rev, syncRev: outgoingPage.syncRev, expectedSessionGeneration: capturedSessionGen
            )
            guard !exitEditing, !Task.isCancelled, isCurrent(generation, path: expectedPath),
                  page?.path == pathToSave else { return }
            // A failed save keeps the text and the old baseline so the next commit retries it.
            if let saved { page = saved } else { editBaselineText = previousBaseline }
        }
    }

    private func refreshVersions(isOnline: Bool, path expectedPath: String, generation: UUID) async {
        let loadedVersions = await workspaceVM.fetchNoteVersions(path: expectedPath, isOnline: isOnline)
        var isCached = true
        if isOnline { isCached = await appState.offlineStore.cachedNote(path: NotePage.stripLineFragment(expectedPath)) != nil }
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        guard isCached else { return dismissUnavailableNote() }
        versions = NoteVersion.chronologicalTimeline(from: loadedVersions, currentLabel: appState.t("notes.versionCurrent"))
        versionIndex = Double(max(0, versions.count - 1))
    }

    private func reloadIfInvalidated() async {
        if isReloading { reloadPending = true }
        guard !isEditing, !isReloading else { return }
        let generation = loadGeneration
        let expectedPath = activePath
        let cleanPath = NotePage.stripLineFragment(page?.path ?? expectedPath)
        let isCached = await appState.offlineStore.cachedNote(path: cleanPath) != nil
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        if !isCached {
            if page != nil { dismissUnavailableNote() }
            return
        }
        let needsReload = await workspaceVM.noteNeedsRemoteFetch(path: cleanPath)
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        guard needsReload else {
            isBodyLoaded = page != nil
            return
        }
        isBodyLoaded = false
        guard appState.isHostReachable else { return }
        isReloading = true
        defer { endReload(generation, path: expectedPath) }
        let refreshed = await workspaceVM.fetchNotePage(path: cleanPath, isOnline: true)
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        let stillNeedsFetch = await workspaceVM.noteNeedsRemoteFetch(path: cleanPath)
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        let loaded = refreshed != nil && !stillNeedsFetch
        isBodyLoaded = loaded
        if loaded, let refreshed {
            page = refreshed
            if !isEditing && !showHistory { bodyText = refreshed.text }
            await refreshVersions(isOnline: true, path: expectedPath, generation: generation)
        } else if refreshed == nil {
            dismissUnavailableNote()
        }
    }

    private func toggleEditMode() {
        if isEditing { finishEditingAndSave() } else { beginEditingIfLoaded() }
    }

    private func finishEditingAndSave() {
        guard !workspaceVM.refusesOversizedNote(bodyText) else { return }
        isEditing = false
        guard bodyText != editBaselineText else {
            scheduleReload()
            return
        }
        let capturedSessionGen = editSessionGeneration ?? workspaceVM.currentSessionGeneration
        guard !appState.showOnboarding, workspaceVM.currentSessionGeneration == capturedSessionGen else { return }
        let generation = loadGeneration
        let expectedPath = activePath
        let currentName = page?.name ?? expectedPath
        let currentRev = page?.rev ?? ""
        let currentSyncRev = page?.syncRev
        let pathToSave = NotePage.stripLineFragment(page?.path ?? expectedPath)
        let textToSave = bodyText
        let previousBaseline = editBaselineText
        editBaselineText = textToSave
        let priorConflictIDs = Set(appState.syncSnapshot.conflictNotices.filter { $0.originalPath == pathToSave }.map(\.id))
        isReloading = true
        saveTask?.cancel()
        saveTask = Task {
            defer { endReload(generation, path: expectedPath) }
            let saved = await workspaceVM.saveNotePage(
                path: pathToSave, name: currentName, text: textToSave,
                rev: currentRev, syncRev: currentSyncRev, expectedSessionGeneration: capturedSessionGen
            )
            guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
            await resolvePostSave(
                saved: saved, pathToSave: pathToSave, expectedPath: expectedPath,
                generation: generation, priorConflictIDs: priorConflictIDs, previousBaseline: previousBaseline
            )
        }
    }

    private func resolvePostSave(
        saved: NotePage?, pathToSave: String, expectedPath: String, generation: UUID,
        priorConflictIDs: Set<String>, previousBaseline: String
    ) async {
        let isCachedAfterSave = await appState.offlineStore.cachedNote(path: pathToSave) != nil
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        guard let saved else {
            // The save was refused: stay in the editor with the typed text instead of dismissing it.
            guard editSessionGeneration == workspaceVM.currentSessionGeneration else { return dismissUnavailableNote() }
            editBaselineText = previousBaseline
            isEditing = true
            return
        }
        guard isCachedAfterSave else { return dismissUnavailableNote() }
        let online = appState.isHostReachable
        let hasNewConflict = hasNewConflictNotice(path: pathToSave, priorConflictIDs: priorConflictIDs)
        let needsReload = await workspaceVM.noteNeedsRemoteFetch(path: pathToSave)
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        let resolved = await resolveSavedPage(
            saved: saved, pathToSave: pathToSave, online: online, hasNewConflict: hasNewConflict, needsReload: needsReload
        )
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        guard let resolved else {
            dismissUnavailableNote()
            return
        }
        let finalNeedsFetch = await workspaceVM.noteNeedsRemoteFetch(path: pathToSave)
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
        isBodyLoaded = !finalNeedsFetch
        page = resolved
        if !isEditing && !showHistory { bodyText = resolved.text }
        await refreshVersions(isOnline: online, path: expectedPath, generation: generation)
    }

    private func hasNewConflictNotice(path: String, priorConflictIDs: Set<String>) -> Bool {
        appState.syncSnapshot.conflictNotices.contains {
            $0.originalPath == path && !priorConflictIDs.contains($0.id)
        }
    }

    private func resolveSavedPage(
        saved: NotePage, pathToSave: String, online: Bool, hasNewConflict: Bool, needsReload: Bool
    ) async -> NotePage? {
        var resolved = saved
        if online && (saved.text.isEmpty || hasNewConflict || needsReload) {
            guard let refreshed = await workspaceVM.fetchNotePage(
                path: pathToSave, isOnline: true, forceRemote: hasNewConflict
            ) else { return nil }
            resolved = refreshed
        }
        guard await appState.offlineStore.cachedNote(path: pathToSave) != nil else { return nil }
        return resolved
    }

    private func beginEditingIfLoaded() {
        guard !isReloading, isBodyLoaded else { return }
        let generation = loadGeneration
        let expectedPath = activePath
        let cleanPath = NotePage.stripLineFragment(page?.path ?? expectedPath)
        isReloading = true
        editTask?.cancel()
        editTask = Task {
            defer { endReload(generation, path: expectedPath) }
            guard !isEditing else { return }
            let needsFetch = await workspaceVM.noteNeedsRemoteFetch(path: cleanPath)
            guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
            if needsFetch {
                let ready = await reloadBeforeEdit(cleanPath: cleanPath, expectedPath: expectedPath, generation: generation)
                guard ready, !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }
            }
            if showHistory || (!versions.isEmpty && Int(versionIndex.rounded()) != versions.count - 1) {
                showHistory = false
                versionIndex = Double(max(0, versions.count - 1))
                bodyText = page?.text ?? ""
            } else if let currentText = page?.text {
                bodyText = currentText
            }
            editBaselineText = bodyText
            editSessionGeneration = workspaceVM.currentSessionGeneration
            isEditing = true
        }
    }

    private func reloadBeforeEdit(cleanPath: String, expectedPath: String, generation: UUID) async -> Bool {
        isBodyLoaded = false
        let isCached = await appState.offlineStore.cachedNote(path: cleanPath) != nil
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return false }
        guard isCached else {
            dismissUnavailableNote()
            return false
        }
        guard appState.isHostReachable else { return false }
        let refreshed = await workspaceVM.fetchNotePage(path: cleanPath, isOnline: true)
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return false }
        guard let refreshed else {
            let stillCached = await appState.offlineStore.cachedNote(path: cleanPath) != nil
            guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return false }
            if !stillCached { dismissUnavailableNote() }
            return false
        }
        let stillNeedsFetch = await workspaceVM.noteNeedsRemoteFetch(path: cleanPath)
        guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return false }
        isBodyLoaded = !stillNeedsFetch
        guard isBodyLoaded else { return false }
        page = refreshed
        await refreshVersions(isOnline: true, path: expectedPath, generation: generation)
        return !Task.isCancelled && isCurrent(generation, path: expectedPath)
    }
}
