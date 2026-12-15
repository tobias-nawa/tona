// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

extension OfflineWorkspaceStore {
    public func cacheRemoteSnapshot(
        todos: [TodoItem]? = nil,
        notes: [CachedNote]? = nil,
        documents: [TonaDocument]? = nil,
        chats: [ChatMeta]? = nil,
        expectedStoreGeneration: UInt64? = nil
    ) throws {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return }
        if let todos { replaceRemoteTodosSnapshot(todos) }
        if let notes { replaceRemoteNotesSnapshot(notes) }
        if let documents { mergeRemoteDocuments(documents) }
        if let chats {
            let previousByID = Dictionary(state.chats.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
            let visible = Self.deduplicateKeepingLatest(chats.filter { !$0.isDeleted && !$0.isLocalScope })
            let visibleIDs = Set(visible.map(\.id))
            var staleIDs = Set<String>()
            for chat in visible {
                let metaChanged = previousByID[chat.id].map { $0.updated != chat.updated || $0.title != chat.title } ?? false
                let detailChanged = state.chatDetails[chat.id].map { $0.updated != chat.updated || $0.title != chat.title } ?? false
                if metaChanged || detailChanged {
                    staleIDs.insert(chat.id)
                }
            }
            state.chats = visible
            state.chatDetails = state.chatDetails.filter { visibleIDs.contains($0.key) && !staleIDs.contains($0.key) }
            state.canvasWidgets = state.canvasWidgets.filter { visibleIDs.contains($0.key) && !staleIDs.contains($0.key) }
        }
        scheduleCoalescedPersist()
    }

    public func cacheChatDetail(
        _ detail: ChatDetail,
        widgets: [CanvasWidget]? = nil,
        expectedStoreGeneration: UInt64? = nil
    ) throws {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return }
        if detail.isLocalScope {
            state.chatDetails.removeValue(forKey: detail.id)
            state.canvasWidgets.removeValue(forKey: detail.id)
            state.chats.removeAll { $0.id == detail.id }
            scheduleCoalescedPersist()
            return
        }
        let filtered = detail.filteringLocalScope()
        state.chatDetails[filtered.id] = filtered
        if let idx = state.chats.firstIndex(where: { $0.id == filtered.id }) {
            state.chats[idx] = filtered.meta
        } else {
            state.chats.insert(filtered.meta, at: 0)
        }
        if let widgets {
            state.canvasWidgets[filtered.id] = widgets.filter { !$0.isLocalScope }
        }
        scheduleCoalescedPersist()
    }

    public func cacheNotePage(
        _ page: NotePage,
        expectedStoreGeneration: UInt64? = nil
    ) throws {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return }
        if page.isLocalScope {
            evictNoteArtifacts(path: page.path)
            scheduleCoalescedPersist()
            return
        }
        let existing = state.notes[page.path]
        if pendingNotePaths().contains(page.path) {
            if var preserved = existing {
                if !page.name.isEmpty {
                    preserved.name = page.name
                }
                state.notes[page.path] = preserved
                scheduleCoalescedPersist()
            }
            return
        }
        let resolvedSyncRev: Int64
        if let remoteSync = page.syncRev, remoteSync > 0 {
            resolvedSyncRev = remoteSync
        } else if let existingSync = existing?.syncRev, existingSync > 0 {
            resolvedSyncRev = existingSync
        } else if let parsed = Int64(page.rev), parsed > 0 {
            resolvedSyncRev = parsed
        } else {
            resolvedSyncRev = 0
        }
        state.notes[page.path] = CachedNote(
            path: page.path,
            name: page.name,
            text: page.text,
            rev: page.rev,
            syncRev: resolvedSyncRev,
            contentRev: page.rev,
            updatedAt: existing?.updatedAt ?? Date(),
            updatedLabel: existing?.updatedLabel,
            snippet: existing?.snippet,
            bodyLoaded: true
        )
        scheduleCoalescedPersist()
    }

    public func cachedDocument(id: String) -> TonaDocument? {
        ensureLoaded()
        return state.documents.first(where: { $0.id == id && !$0.isDeleted && !$0.isLocalScope })
    }

    public func cacheDocument(
        _ document: TonaDocument,
        expectedStoreGeneration: UInt64? = nil
    ) throws {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return }
        if document.isLocalScope {
            state.documents.removeAll { $0.id == document.id }
            scheduleCoalescedPersist()
            return
        }
        if let idx = state.documents.firstIndex(where: { $0.id == document.id }) {
            state.documents[idx] = document.preservingDetails(from: state.documents[idx])
        } else {
            state.documents.insert(document, at: 0)
        }
        scheduleCoalescedPersist()
    }

    public func evictDocument(
        id: String,
        expectedStoreGeneration: UInt64? = nil
    ) throws {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return }
        state.documents.removeAll { $0.id == id }
        scheduleCoalescedPersist()
    }

    public func evictChat(
        id: String,
        expectedStoreGeneration: UInt64? = nil
    ) throws {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return }
        state.chats.removeAll { $0.id == id }
        state.chatDetails.removeValue(forKey: id)
        state.canvasWidgets.removeValue(forKey: id)
        scheduleCoalescedPersist()
    }

    public func evictNote(
        path: String,
        expectedStoreGeneration: UInt64? = nil
    ) throws {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return }
        evictNoteArtifacts(path: path)
        scheduleCoalescedPersist()
    }

    internal func evictNoteArtifacts(path: String) {
        let cleanPath = NotePage.stripLineFragment(path)
        state.notes.removeValue(forKey: cleanPath)
        state.conflictNotices.removeAll {
            NotePage.stripLineFragment($0.originalPath) == cleanPath
                || NotePage.stripLineFragment($0.conflictCopyPath) == cleanPath
        }
        state.rejectedOps.removeAll {
            $0.kind == .noteSave && NotePage.stripLineFragment($0.entityID) == cleanPath
        }
    }

    internal func scrubRejectedTodoOps(id: String) {
        state.rejectedOps.removeAll { $0.kind != .noteSave && $0.entityID == id }
    }

    /// Filters search hits down to entities that remain cached and visible (non-deleted, non-local).
    public func filterAvailableSearchHits(_ hits: [SearchHit]) -> [SearchHit] {
        ensureLoaded()
        guard !hits.isEmpty else { return [] }
        let visibleDocIDs = Set(state.documents.filter { !$0.isDeleted && !$0.isLocalScope }.map(\.id))
        let visibleChatIDs = Set(state.chats.filter { !$0.isDeleted && !$0.isLocalScope }.map(\.id))
        return hits.filter { hit in
            guard !hit.isLocalScope else { return false }
            switch hit.kind {
            case "note":
                let cleanPath = NotePage.stripLineFragment(hit.src)
                guard let note = state.notes[cleanPath] else { return false }
                return note.deletedAt == nil && !note.isLocalScope
            case "document":
                return visibleDocIDs.contains(hit.src)
            case "chat":
                return visibleChatIDs.contains(hit.src)
            default:
                return false
            }
        }
    }

    private func replaceRemoteTodosSnapshot(_ incoming: [TodoItem]) {
        let pendingTodoIDs = Set(state.outbox.filter { $0.kind != .noteSave }.map(\.entityID))
        let incomingSharedIDs = Set(incoming.filter { !$0.isLocalScope && !$0.isDeleted }.map(\.id))
        let kept = state.todos.filter { todo in
            !todo.isLocalScope && (
                pendingTodoIDs.contains(todo.id)
                    || (!todo.isDeleted && incomingSharedIDs.contains(todo.id))
            )
        }
        let keptIDs = Set(kept.map(\.id))
        let removedIDs = state.todos.map(\.id).filter { !keptIDs.contains($0) }
        state.todos = kept
        for id in removedIDs {
            scrubRejectedTodoOps(id: id)
        }
        mergeRemoteTodos(incoming)
        state.todos = SyncMerge.assignMissingSortKeys(state.todos)
    }

    private func replaceRemoteNotesSnapshot(_ incoming: [CachedNote]) {
        let pendingPaths = pendingNotePaths()
        let incomingSharedPaths = Set(
            incoming
                .filter { !$0.isLocalScope && !$0.isDeleted }
                .map(\.path)
        )
        let removedPaths = state.notes.keys.filter { !pendingPaths.contains($0) && !incomingSharedPaths.contains($0) }
        for path in removedPaths {
            evictNoteArtifacts(path: path)
        }
        mergeRemoteNotes(incoming)
        let droppedPaths = state.notes.compactMap { path, note -> String? in
            ((!note.isLocalScope && !note.isDeleted) || pendingPaths.contains(path)) ? nil : path
        }
        for path in droppedPaths {
            evictNoteArtifacts(path: path)
        }
    }

    internal func mergeRemoteDocuments(_ incoming: [TonaDocument]) {
        let existingByID = Dictionary(state.documents.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        state.documents = Self.deduplicateKeepingLatest(
            incoming.filter { !$0.isDeleted && !$0.isLocalScope }
        ).map { doc in
            if let existing = existingByID[doc.id] {
                return doc.preservingDetails(from: existing)
            }
            return doc
        }
    }

    internal func mergeRemoteTodos(_ incoming: [TodoItem]) {
        let pendingTodoIDs = Set(state.outbox.filter { $0.kind != .noteSave }.map(\.entityID))
        let pendingDeleteIDs = Set(state.outbox.filter { $0.kind == .todoDelete }.map(\.entityID))
        let activeOrPending = state.todos.filter {
            !$0.isLocalScope && (!$0.isDeleted || pendingTodoIDs.contains($0.id))
        }
        if incoming.isEmpty {
            if activeOrPending.count != state.todos.count {
                state.todos = SyncMerge.assignMissingSortKeys(activeOrPending)
            }
            return
        }
        var byID = Dictionary(activeOrPending.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        for remote in incoming {
            let hasPending = pendingTodoIDs.contains(remote.id)
            if remote.isLocalScope || (remote.isDeleted && !hasPending) {
                byID.removeValue(forKey: remote.id)
                scrubRejectedTodoOps(id: remote.id)
                continue
            }
            if let local = byID[remote.id] {
                let merged = SyncMerge.mergeTodo(
                    local: local,
                    remote: remote,
                    hasPendingLocal: hasPending
                )
                if merged.isDeleted && !hasPending {
                    byID.removeValue(forKey: remote.id)
                    scrubRejectedTodoOps(id: remote.id)
                } else {
                    byID[remote.id] = merged
                }
            } else if !remote.isDeleted && !pendingDeleteIDs.contains(remote.id) {
                byID[remote.id] = remote
            }
        }
        state.todos = SyncMerge.assignMissingSortKeys(Array(byID.values))
    }

    public func noteNeedsRemoteFetch(path: String) -> Bool {
        ensureLoaded()
        let cleanPath = NotePage.stripLineFragment(path)
        if pendingNotePaths().contains(cleanPath) {
            return false
        }
        guard let note = state.notes[cleanPath], note.deletedAt == nil, !note.isLocalScope else {
            return true
        }
        return !note.bodyLoaded
    }

    internal func mergeRemoteNotes(_ incoming: [CachedNote]) {
        let pendingNotePaths = Set(state.outbox.filter { $0.kind == .noteSave }.map(\.entityID))
        for remote in incoming {
            if remote.isLocalScope {
                evictNoteArtifacts(path: remote.path)
                continue
            }
            let hasPending = pendingNotePaths.contains(remote.path)
            if remote.isDeleted {
                if !hasPending {
                    evictNoteArtifacts(path: remote.path)
                }
                continue
            }
            if let existing = state.notes[remote.path], remote.text.isEmpty && !remote.bodyLoaded {
                var merged = existing
                if !existing.bodyLoaded && !hasPending {
                    if remote.syncRev > 0 {
                        merged.syncRev = max(existing.syncRev, remote.syncRev)
                    }
                    if !remote.contentRev.isEmpty {
                        merged.contentRev = remote.contentRev
                    }
                } else if !hasPending && remote.syncRev > existing.syncRev {
                    // Server advanced past cached body (or cached body has unknown syncRev 0);
                    // clear cached text so stale content cannot overwrite newer server edits.
                    merged.text = ""
                    merged.syncRev = remote.syncRev
                    merged.contentRev = remote.contentRev
                    merged.bodyLoaded = false
                }
                if !remote.name.isEmpty {
                    merged.name = remote.name
                }
                merged.updatedAt = remote.updatedAt
                merged.updatedLabel = remote.updatedLabel ?? existing.updatedLabel
                merged.snippet = remote.snippet ?? existing.snippet
                state.notes[remote.path] = merged
            } else if let existing = state.notes[remote.path], hasPending {
                var merged = existing
                if !remote.name.isEmpty {
                    merged.name = remote.name
                }
                merged.updatedLabel = remote.updatedLabel ?? existing.updatedLabel
                merged.snippet = remote.snippet ?? existing.snippet
                state.notes[remote.path] = merged
            } else {
                var next = remote
                if next.syncRev == 0, let existingSync = state.notes[remote.path]?.syncRev, existingSync > 0 {
                    next.syncRev = existingSync
                }
                state.notes[remote.path] = next
            }
        }
    }
}
