// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

extension OfflineWorkspaceStore {
    private static let maxQuarantinedOps = 50

    public func setInFlightOutboxOpIDs(_ opIDs: Set<String>) {
        inFlightOpIDs = opIDs
    }

    /// Persists that these ops were handed to the transport before the request is sent. A lost
    /// response leaves them possibly applied, so later edits must not replace them under a new `op_id`.
    public func markPushAttempted(_ opIDs: Set<String>) throws {
        ensureLoaded()
        let fresh = opIDs.subtracting(state.attemptedOpIDs)
        guard !fresh.isEmpty else { return }
        state.attemptedOpIDs.append(contentsOf: fresh.sorted())
        try persist()
    }

    public func attemptedOpIDs() -> Set<String> {
        ensureLoaded()
        return Set(state.attemptedOpIDs)
    }

    internal func pruneAttemptedOpIDs() {
        let live = Set(state.outbox.map(\.opID))
        state.attemptedOpIDs.removeAll { !live.contains($0) }
    }

    public func beginPushBatch(
        maxCount: Int = SyncEngine.maxPushBatchSize,
        maxBytes: Int = SyncEngine.maxPushBatchBytes
    ) -> (clientID: String, batch: [SyncOperation]) {
        ensureLoaded()
        let batch = SyncEngine.nextPushBatch(
            from: state.outbox,
            clientID: state.clientID,
            maxCount: maxCount,
            maxBytes: maxBytes
        )
        inFlightOpIDs = Set(batch.map(\.opID))
        return (state.clientID, batch)
    }

    internal static func deduplicateKeepingLatest<T: Identifiable>(_ items: [T]) -> [T] where T.ID: Hashable {
        var indexByID: [T.ID: Int] = [:]
        var result: [T] = []
        result.reserveCapacity(items.count)
        for item in items {
            if let idx = indexByID[item.id] {
                result[idx] = item
            } else {
                indexByID[item.id] = result.count
                result.append(item)
            }
        }
        return result
    }

    public func recordPushResults(
        _ response: SyncPushResponse,
        expectedStoreGeneration: UInt64? = nil
    ) throws -> [NoteConflictNotice] {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return [] }
        let byOpID = Dictionary(response.results.map { ($0.opID, $0) }, uniquingKeysWith: { _, latest in latest })
        var newConflicts: [NoteConflictNotice] = []
        var completedOps: [(SyncOperation, SyncPushResultItem)] = []
        var rejectedOps: [(SyncOperation, SyncPushResultItem)] = []
        var evictedLocalNotePaths: Set<String> = []
        var remaining: [SyncOperation] = []

        for op in state.outbox {
            guard let res = byOpID[op.opID] else {
                remaining.append(op)
                continue
            }
            if res.isCompleted {
                completedOps.append((op, res))
            } else if res.isRejected {
                if op.kind == .noteSave && Self.isLocalScopeRejection(res.message) {
                    evictedLocalNotePaths.insert(NotePage.stripLineFragment(op.entityID))
                } else {
                    quarantineRejectedOp(op: op, result: res)
                    rejectedOps.append((op, res))
                }
            } else {
                remaining.append(op)
            }
        }
        if !evictedLocalNotePaths.isEmpty {
            remaining.removeAll { op in
                op.kind == .noteSave && evictedLocalNotePaths.contains(NotePage.stripLineFragment(op.entityID))
            }
        }
        var acceptedNoteRevs: [String: (syncRev: Int64?, contentRev: String?)] = [:]
        let pendingNotePaths = Set(remaining.filter { $0.kind == .noteSave }.map(\.entityID))
        for (op, res) in completedOps {
            if op.kind == .noteSave && !res.isConflictCopy && res.isAppliedOrDuplicate {
                let newSyncRev = res.resolvedNoteSyncRev
                let explicitContentRev: String?
                if let rev = res.rev, !rev.isEmpty, newSyncRev.map(String.init) != rev {
                    explicitContentRev = rev
                } else {
                    explicitContentRev = nil
                }
                if newSyncRev != nil || explicitContentRev != nil {
                    acceptedNoteRevs[op.entityID] = (newSyncRev, explicitContentRev)
                }
            }
            applyCompletedOpResult(
                op: op,
                result: res,
                hasPendingNoteSave: pendingNotePaths.contains(op.entityID),
                newConflicts: &newConflicts
            )
        }
        for (op, _) in rejectedOps {
            reconcileRejectedOp(op, pendingNotePaths: pendingNotePaths)
        }
        for path in evictedLocalNotePaths {
            evictNoteArtifacts(path: path)
            acceptedNoteRevs.removeValue(forKey: path)
            newConflicts.removeAll {
                NotePage.stripLineFragment($0.originalPath) == path
                    || NotePage.stripLineFragment($0.conflictCopyPath) == path
            }
        }
        state.outbox = rebasePendingNoteSaves(remaining, acceptedNoteRevs: acceptedNoteRevs)
        pruneAttemptedOpIDs()
        if !evictedLocalNotePaths.isEmpty || !completedOps.isEmpty || !rejectedOps.isEmpty {
            syncMutationGeneration &+= 1
        }
        // Do not advance state.syncCursor from POST /api/sync/push: cursor advances exclusively
        // from GET /api/sync (applyPullDelta) so concurrent desktop changes are never skipped.
        try persist()
        return newConflicts
    }

    private func rebasePendingNoteSaves(
        _ ops: [SyncOperation],
        acceptedNoteRevs: [String: (syncRev: Int64?, contentRev: String?)]
    ) -> [SyncOperation] {
        guard !acceptedNoteRevs.isEmpty else { return ops }
        return ops.map { op in
            guard op.kind == .noteSave, let accepted = acceptedNoteRevs[op.entityID] else {
                return op
            }
            var payload = op.payload
            payload.contentRev = accepted.contentRev
            payload.rev = accepted.contentRev
            return SyncOperation(
                opID: op.opID,
                kind: op.kind,
                entityID: op.entityID,
                clientTS: op.clientTS,
                baseRev: accepted.syncRev ?? op.baseRev,
                payload: payload
            )
        }
    }

    public func quarantineOutboxOp(
        opID: String,
        reason: String,
        expectedStoreGeneration: UInt64? = nil
    ) throws {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return }
        guard let idx = state.outbox.firstIndex(where: { $0.opID == opID }) else { return }
        let op = state.outbox.remove(at: idx)
        pruneAttemptedOpIDs()
        if op.kind == .noteSave && Self.isLocalScopeRejection(reason) {
            let cleanPath = NotePage.stripLineFragment(op.entityID)
            state.outbox.removeAll { $0.kind == .noteSave && NotePage.stripLineFragment($0.entityID) == cleanPath }
            evictNoteArtifacts(path: cleanPath)
            syncMutationGeneration &+= 1
            try persist()
            return
        }
        let pendingNotePaths = Set(state.outbox.filter { $0.kind == .noteSave }.map(\.entityID))
        reconcileRejectedOp(op, pendingNotePaths: pendingNotePaths)
        syncMutationGeneration &+= 1
        let record = RejectedSyncOp(
            opID: op.opID,
            kind: op.kind,
            entityID: op.entityID,
            reason: reason.isEmpty ? "rejected" : reason,
            draftText: Self.recoverableDraft(of: op)
        )
        state.rejectedOps.insert(record, at: 0)
        if state.rejectedOps.count > Self.maxQuarantinedOps {
            state.rejectedOps = Array(state.rejectedOps.prefix(Self.maxQuarantinedOps))
        }
        try persist()
    }

    public func uploadDisposition(id: String) -> QueuedUploadDisposition {
        ensureLoaded()
        if state.pendingUploads.contains(where: { $0.id == id }) {
            return .pending
        }
        let reason = state.rejectedUploads.first(where: { $0.id == id })?.reason
        return .rejected(reason)
    }

    public func quarantineUpload(
        id: String,
        reason: String,
        expectedStoreGeneration: UInt64? = nil
    ) throws {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return }
        guard let idx = state.pendingUploads.firstIndex(where: { $0.id == id }) else { return }
        let upload = state.pendingUploads.remove(at: idx)
        let fileURL = uploadsDirectoryURL.appendingPathComponent(upload.localFileName)
        try? FileManager.default.removeItem(at: fileURL)
        let record = RejectedUpload(
            id: upload.id,
            filename: upload.filename,
            reason: reason.isEmpty ? "rejected" : reason
        )
        state.rejectedUploads.insert(record, at: 0)
        if state.rejectedUploads.count > Self.maxQuarantinedOps {
            state.rejectedUploads = Array(state.rejectedUploads.prefix(Self.maxQuarantinedOps))
        }
        try persist()
    }

    public func markDemoSynced(now: Date = Date()) throws {
        ensureLoaded()
        state.outbox = []
        state.attemptedOpIDs = []
        state.pendingUploads = []
        state.lastSyncDate = now
        try persist()
    }

    public func applyPullDelta(
        _ delta: SyncPullResponse,
        now: Date = Date(),
        expectedStoreGeneration: UInt64? = nil
    ) throws {
        ensureLoaded()
        guard matchesStoreGeneration(expectedStoreGeneration) else { return }
        if shouldResetForPull(delta) {
            applyResetSnapshot(delta)
        } else {
            applyIncrementalDelta(delta)
        }
        syncMutationGeneration &+= 1
        state.lastSyncDate = now
        try persist()
    }

    private func applyCompletedOpResult(
        op: SyncOperation,
        result: SyncPushResultItem,
        hasPendingNoteSave: Bool,
        newConflicts: inout [NoteConflictNotice]
    ) {
        if op.kind == .noteSave, var note = state.notes[op.entityID] {
            if result.isConflictCopy {
                if !hasPendingNoteSave {
                    // Rejected client draft was preserved as a conflict copy; invalidate local text and
                    // rev so opening the note refetches the server's current page and sync_rev.
                    note.text = ""
                    note.syncRev = 0
                    note.contentRev = ""
                    note.bodyLoaded = false
                    state.notes[op.entityID] = note
                }
            } else if result.isAppliedOrDuplicate {
                if let newSyncRev = result.resolvedNoteSyncRev, newSyncRev > 0 {
                    note.syncRev = newSyncRev
                }
                if let rev = result.rev, !rev.isEmpty {
                    note.contentRev = rev
                }
                state.notes[op.entityID] = note
            }
        }
        if let conflictPath = result.conflictCopy, !conflictPath.isEmpty {
            let notice = NoteConflictNotice(originalPath: op.entityID, conflictCopyPath: conflictPath)
            state.conflictNotices.insert(notice, at: 0)
            newConflicts.append(notice)
        }
    }

    private func reconcileRejectedOp(_ op: SyncOperation, pendingNotePaths: Set<String>) {
        if op.kind == .noteSave {
            if !pendingNotePaths.contains(op.entityID), var note = state.notes[op.entityID] {
                note.text = ""
                note.syncRev = 0
                note.contentRev = ""
                note.bodyLoaded = false
                state.notes[op.entityID] = note
            }
        } else {
            // Rejected or quarantined todo mutations leave optimistic local state without a
            // matching server delta; force a reset pull to restore authoritative server todos.
            state.needsResetPull = true
        }
    }

    /// The text of a rejected note save is the only copy of the user's offline edit once the cached body
    /// is invalidated, so it is kept on the rejection record until the user copies or discards it.
    private static func recoverableDraft(of op: SyncOperation) -> String? {
        guard op.kind == .noteSave, let text = op.payload.text, !text.isEmpty else { return nil }
        return text
    }

    public func removeRejectedOp(opID: String) throws {
        ensureLoaded()
        state.rejectedOps.removeAll { $0.opID == opID }
        try persist()
    }

    private static func isLocalScopeRejection(_ reason: String?) -> Bool {
        reason?.lowercased().contains("local") == true
    }

    private func quarantineRejectedOp(op: SyncOperation, result: SyncPushResultItem) {
        let reason = (result.message?.isEmpty == false) ? result.message! : "rejected"
        let record = RejectedSyncOp(
            opID: op.opID,
            kind: op.kind,
            entityID: op.entityID,
            reason: reason,
            draftText: Self.recoverableDraft(of: op)
        )
        state.rejectedOps.insert(record, at: 0)
        if state.rejectedOps.count > Self.maxQuarantinedOps {
            state.rejectedOps = Array(state.rejectedOps.prefix(Self.maxQuarantinedOps))
        }
    }

    private func shouldResetForPull(_ delta: SyncPullResponse) -> Bool {
        if delta.reset {
            return true
        }
        if let incomingEpoch = delta.epoch, !incomingEpoch.isEmpty,
           let localEpoch = state.syncEpoch, !localEpoch.isEmpty,
           incomingEpoch != localEpoch {
            return true
        }
        return false
    }

    private func applyResetSnapshot(_ delta: SyncPullResponse) {
        // Replace cached entities on backup restore while preserving pending outbox and uploads.
        let pendingTodoIDs = Set(state.outbox.filter { $0.kind != .noteSave }.map(\.entityID))
        let pendingNotePaths = Set(state.outbox.filter { $0.kind == .noteSave }.map(\.entityID))
        let epochChanged = hasEpochChanged(incomingEpoch: delta.epoch)
        let keepPendingTodoUpsert = state.needsResetPull && !epochChanged
        let evictedTodoIDs = Set(delta.todos.filter { $0.isDeleted || $0.isLocalScope }.map(\.id))

        let pendingTodos = state.todos.filter { pendingTodoIDs.contains($0.id) && !$0.isLocalScope }
        state.todos = SyncMerge.assignMissingSortKeys(Self.deduplicateKeepingLatest(pendingTodos))
        mergeRemoteTodos(delta.todos)

        let previousNotePaths = Set(state.notes.keys)
        var pendingNotes: [String: CachedNote] = [:]
        for path in pendingNotePaths {
            if let note = state.notes[path] {
                pendingNotes[path] = note
            }
        }
        state.notes = pendingNotes
        mergeRemoteNotes(delta.notes)
        state.notes = state.notes.filter { path, note in
            (!note.isLocalScope && !note.isDeleted) || pendingNotePaths.contains(path)
        }
        for droppedPath in previousNotePaths.subtracting(state.notes.keys) {
            evictNoteArtifacts(path: droppedPath)
        }
        pruneResetOrphanedDiagnostics(
            pendingTodoIDs: pendingTodoIDs,
            evictedTodoIDs: evictedTodoIDs,
            keepPendingTodoUpsert: keepPendingTodoUpsert
        )

        state.documents = Self.deduplicateKeepingLatest(
            delta.documents.filter { !$0.isDeleted && !$0.isLocalScope }
        ).sorted { $0.docDate > $1.docDate }
        state.chats = Self.deduplicateKeepingLatest(
            delta.chats.filter { !$0.isDeleted && !$0.isLocalScope }
        ).sorted { $0.updated > $1.updated }
        state.chatDetails = [:]
        state.canvasWidgets = [:]
        state.syncCursor = delta.cursor
        state.syncEpoch = delta.epoch
        state.needsResetPull = false
    }

    private func hasEpochChanged(incomingEpoch: String?) -> Bool {
        guard let incoming = incomingEpoch, !incoming.isEmpty,
              let local = state.syncEpoch, !local.isEmpty else {
            return false
        }
        return incoming != local
    }

    private func pruneResetOrphanedDiagnostics(
        pendingTodoIDs: Set<String>,
        evictedTodoIDs: Set<String>,
        keepPendingTodoUpsert: Bool
    ) {
        let survivingTodoIDs = Set(
            state.todos.filter { !$0.isDeleted && !$0.isLocalScope }.map(\.id)
        ).union(pendingTodoIDs)
        let survivingNotePaths = Set(state.notes.keys.map { NotePage.stripLineFragment($0) })

        state.rejectedOps.removeAll { op in
            if op.kind == .noteSave {
                return !survivingNotePaths.contains(NotePage.stripLineFragment(op.entityID))
            }
            if evictedTodoIDs.contains(op.entityID) {
                return true
            }
            if survivingTodoIDs.contains(op.entityID) {
                return false
            }
            return !(op.kind == .todoUpsert && keepPendingTodoUpsert)
        }
        state.conflictNotices.removeAll { notice in
            !survivingNotePaths.contains(NotePage.stripLineFragment(notice.originalPath))
        }
    }

    private func applyIncrementalDelta(_ delta: SyncPullResponse) {
        mergeRemoteTodos(delta.todos)
        mergeRemoteNotes(delta.notes)
        if !delta.documents.isEmpty {
            var docsByID = Dictionary(state.documents.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
            for doc in delta.documents {
                if doc.isDeleted || doc.isLocalScope {
                    docsByID.removeValue(forKey: doc.id)
                } else if let existing = docsByID[doc.id] {
                    docsByID[doc.id] = existing.mergingSyncDelta(doc)
                } else {
                    docsByID[doc.id] = doc
                }
            }
            state.documents = Array(docsByID.values).sorted { $0.docDate > $1.docDate }
        }
        if !delta.chats.isEmpty {
            let isIncremental = state.syncCursor > 0
            var chatsByID = Dictionary(state.chats.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
            for chat in delta.chats {
                if chat.isDeleted || chat.isLocalScope {
                    chatsByID.removeValue(forKey: chat.id)
                    state.chatDetails.removeValue(forKey: chat.id)
                    state.canvasWidgets.removeValue(forKey: chat.id)
                } else {
                    let existingMeta = chatsByID[chat.id]
                    let existingDetail = state.chatDetails[chat.id]
                    let metaChanged = existingMeta.map { $0.updated != chat.updated || $0.title != chat.title } ?? false
                    let detailChanged = existingDetail.map { $0.updated != chat.updated || $0.title != chat.title } ?? false
                    if isIncremental || metaChanged || detailChanged {
                        state.chatDetails.removeValue(forKey: chat.id)
                        state.canvasWidgets.removeValue(forKey: chat.id)
                    }
                    chatsByID[chat.id] = chat
                }
            }
            state.chats = Array(chatsByID.values).sorted { $0.updated > $1.updated }
        }
        if delta.cursor > state.syncCursor {
            state.syncCursor = delta.cursor
        }
        if let epoch = delta.epoch, !epoch.isEmpty {
            state.syncEpoch = epoch
        }
    }
}
