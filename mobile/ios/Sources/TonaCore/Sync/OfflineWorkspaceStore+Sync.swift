// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

extension OfflineWorkspaceStore {
    private static let maxQuarantinedOps = 50

    public func recordPushResults(_ response: SyncPushResponse) throws -> [NoteConflictNotice] {
        ensureLoaded()
        let byOpID = Dictionary(uniqueKeysWithValues: response.results.map { ($0.opID, $0) })
        var newConflicts: [NoteConflictNotice] = []
        var remaining: [SyncOperation] = []

        for op in state.outbox {
            guard let res = byOpID[op.opID] else {
                remaining.append(op)
                continue
            }
            if res.isCompleted {
                applyCompletedOpResult(op: op, result: res, newConflicts: &newConflicts)
            } else if res.isRejected {
                quarantineRejectedOp(op: op, result: res)
            } else {
                remaining.append(op)
            }
        }
        state.outbox = remaining
        if let cursor = response.cursor, cursor > state.syncCursor {
            state.syncCursor = cursor
        }
        try persist()
        return newConflicts
    }

    public func markDemoSynced(now: Date = Date()) throws {
        ensureLoaded()
        state.outbox = []
        state.pendingUploads = []
        state.lastSyncDate = now
        try persist()
    }

    public func applyPullDelta(_ delta: SyncPullResponse, now: Date = Date()) throws {
        ensureLoaded()
        if shouldResetForPull(delta) {
            applyResetSnapshot(delta)
        } else {
            applyIncrementalDelta(delta)
        }
        state.lastSyncDate = now
        try persist()
    }

    private func applyCompletedOpResult(
        op: SyncOperation,
        result: SyncPushResultItem,
        newConflicts: inout [NoteConflictNotice]
    ) {
        if op.kind == .noteSave, var note = state.notes[op.entityID] {
            if let newSyncRev = result.resolvedNoteSyncRev, newSyncRev > 0 {
                note.syncRev = newSyncRev
            }
            if let rev = result.rev, !rev.isEmpty {
                note.contentRev = rev
            }
            state.notes[op.entityID] = note
        }
        if let conflictPath = result.conflictCopy, !conflictPath.isEmpty {
            let notice = NoteConflictNotice(originalPath: op.entityID, conflictCopyPath: conflictPath)
            state.conflictNotices.insert(notice, at: 0)
            newConflicts.append(notice)
        }
    }

    private func quarantineRejectedOp(op: SyncOperation, result: SyncPushResultItem) {
        let reason = (result.message?.isEmpty == false) ? result.message! : "rejected"
        let record = RejectedSyncOp(
            opID: op.opID,
            kind: op.kind,
            entityID: op.entityID,
            reason: reason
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
        state.todos = SyncMerge.assignMissingSortKeys(delta.todos)
        var nextNotes: [String: CachedNote] = [:]
        for note in delta.notes where note.deletedAt == nil {
            nextNotes[note.path] = note
        }
        state.notes = nextNotes
        state.documents = delta.documents
            .filter { !$0.isDeleted }
            .sorted { $0.docDate > $1.docDate }
        state.chats = delta.chats
            .filter { !$0.isDeleted }
            .sorted { $0.updated > $1.updated }
        state.chatDetails = [:]
        state.canvasWidgets = [:]
        state.syncCursor = delta.cursor
        state.syncEpoch = delta.epoch
    }

    private func applyIncrementalDelta(_ delta: SyncPullResponse) {
        mergeRemoteTodos(delta.todos)
        mergeRemoteNotes(delta.notes)
        if !delta.documents.isEmpty {
            var docsByID = Dictionary(uniqueKeysWithValues: state.documents.map { ($0.id, $0) })
            for doc in delta.documents {
                if doc.isDeleted {
                    docsByID.removeValue(forKey: doc.id)
                } else {
                    docsByID[doc.id] = doc
                }
            }
            state.documents = Array(docsByID.values).sorted { $0.docDate > $1.docDate }
        }
        if !delta.chats.isEmpty {
            var chatsByID = Dictionary(uniqueKeysWithValues: state.chats.map { ($0.id, $0) })
            for chat in delta.chats {
                if chat.isDeleted {
                    chatsByID.removeValue(forKey: chat.id)
                    state.chatDetails.removeValue(forKey: chat.id)
                    state.canvasWidgets.removeValue(forKey: chat.id)
                } else {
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

    internal func mergeRemoteTodos(_ incoming: [TodoItem]) {
        guard !incoming.isEmpty else { return }
        var byID = Dictionary(uniqueKeysWithValues: state.todos.map { ($0.id, $0) })
        for remote in incoming {
            if let local = byID[remote.id] {
                byID[remote.id] = SyncMerge.mergeTodo(local: local, remote: remote)
            } else {
                byID[remote.id] = remote
            }
        }
        state.todos = SyncMerge.assignMissingSortKeys(Array(byID.values))
    }

    internal func mergeRemoteNotes(_ incoming: [CachedNote]) {
        for remote in incoming {
            if let existing = state.notes[remote.path], remote.text.isEmpty {
                var merged = existing
                // Preserve cached rev for tree-only stubs while still adopting numeric syncRev when absent.
                if remote.syncRev > 0 && (existing.text.isEmpty || existing.syncRev == 0) {
                    merged.syncRev = max(existing.syncRev, remote.syncRev)
                }
                if existing.text.isEmpty && !remote.contentRev.isEmpty {
                    merged.contentRev = remote.contentRev
                }
                merged.name = remote.name
                merged.updatedAt = remote.updatedAt
                merged.updatedLabel = remote.updatedLabel ?? existing.updatedLabel
                merged.snippet = remote.snippet ?? existing.snippet
                merged.deletedAt = remote.deletedAt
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
