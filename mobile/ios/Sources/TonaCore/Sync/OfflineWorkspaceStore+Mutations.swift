// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum OfflineWorkspaceError: Error, Equatable, LocalizedError, Sendable {
    case noteBodyNotLoaded(path: String)
    case noteTooLarge(limitKiB: Int)
    case todoTitleTooLong(limit: Int)
    case todoListNameTooLong(limit: Int)
    case todoTooManySubtasks(limit: Int)

    public var errorDescription: String? {
        switch self {
        case .noteBodyNotLoaded(let path):
            return L10n.t(
                "error.offline.noteBodyNotLoaded",
                language: L10n.systemDefault(),
                args: ["path": path]
            )
        case .noteTooLarge(let limitKiB):
            return L10n.t(
                "error.offline.noteTooLarge",
                language: L10n.systemDefault(),
                args: ["limit": String(limitKiB)]
            )
        case .todoTitleTooLong(let limit):
            return L10n.t("error.offline.todoTitleTooLong", language: L10n.systemDefault(), args: ["limit": String(limit)])
        case .todoListNameTooLong(let limit):
            return L10n.t("error.offline.todoListNameTooLong", language: L10n.systemDefault(), args: ["limit": String(limit)])
        case .todoTooManySubtasks(let limit):
            return L10n.t("error.offline.todoTooManySubtasks", language: L10n.systemDefault(), args: ["limit": String(limit)])
        }
    }
}

extension OfflineWorkspaceStore {
    public func createTodoOffline(
        title: String,
        dueBucket: String = "today",
        listName: String? = nil,
        timestamp: String = SyncClock.nowTimestamp()
    ) throws -> (TodoItem, SyncOperation) {
        ensureLoaded()
        try TodoLimits.validate(title: title, listName: listName, subtasks: nil)
        let active = activeTodos()
        let firstKey = active.first?.sortKey
        let sortKey = FractionalIndex.between(nil, firstKey)
        let id = UUIDv7.generate()
        let clocks: [String: String] = [
            "title": timestamp,
            "due_date": timestamp,
            "list_name": timestamp,
            "done": timestamp,
            "sort_key": timestamp,
        ]
        let item = TodoItem(
            id: id,
            title: title.trimmingCharacters(in: .whitespacesAndNewlines),
            dueBucket: dueBucket,
            dueLabel: dueBucket == "today" ? "Today" : nil,
            listName: listName,
            sortKey: sortKey,
            fieldClocks: clocks
        )
        state.todos.insert(item, at: 0)
        state.todos = SyncMerge.sortTodos(state.todos)
        let op = SyncOperation(
            kind: .todoUpsert,
            entityID: item.id,
            clientTS: timestamp,
            baseRev: 0,
            payload: SyncOpPayload(
                title: item.title,
                dueBucket: item.dueBucket,
                dueLabel: item.dueLabel,
                listName: item.listName,
                done: item.done,
                subtasks: item.subtasks,
                sortKey: item.sortKey,
                fieldClocks: clocks
            )
        )
        appendOutbox(op)
        try persist()
        return (item, op)
    }

    public func toggleTodoOffline(
        id: String,
        timestamp: String = SyncClock.nowTimestamp()
    ) throws -> (TodoItem, SyncOperation)? {
        ensureLoaded()
        guard let idx = state.todos.firstIndex(where: { $0.id == id && !$0.isDeleted }) else {
            return nil
        }
        state.todos[idx].done.toggle()
        var clocks = state.todos[idx].fieldClocks ?? [:]
        clocks["done"] = timestamp
        state.todos[idx].fieldClocks = clocks
        let updated = state.todos[idx]
        let op = SyncOperation(
            kind: .todoPatch,
            entityID: id,
            clientTS: timestamp,
            baseRev: updated.syncRev ?? 0,
            payload: SyncOpPayload(done: updated.done, fieldClocks: ["done": timestamp])
        )
        appendOutbox(op)
        try persist()
        return (updated, op)
    }

    public func updateTodoOffline(
        id: String,
        request: TodoUpdateRequest,
        timestamp: String = SyncClock.nowTimestamp()
    ) throws -> (TodoItem, SyncOperation)? {
        ensureLoaded()
        try TodoLimits.validate(title: request.title, listName: request.listName, subtasks: request.subtasks)
        guard let idx = state.todos.firstIndex(where: { $0.id == id && !$0.isDeleted }) else {
            return nil
        }
        var clocks = state.todos[idx].fieldClocks ?? [:]
        var changedClocks: [String: String] = [:]
        if let title = request.title {
            state.todos[idx].title = title
            clocks["title"] = timestamp
            changedClocks["title"] = timestamp
        }
        if let due = request.dueDate {
            state.todos[idx].dueDate = due
            state.todos[idx].dueLabel = request.dueBucket == "today" ? "Today" : due
            clocks["due_date"] = timestamp
            changedClocks["due_date"] = timestamp
        }
        if let bucket = request.dueBucket {
            state.todos[idx].dueBucket = bucket
            if bucket == "none" && request.dueDate == nil {
                state.todos[idx].dueDate = ""
                state.todos[idx].dueLabel = ""
            }
            clocks["due_date"] = timestamp
            changedClocks["due_date"] = timestamp
        }
        if let list = request.listName {
            state.todos[idx].listName = list
            clocks["list_name"] = timestamp
            changedClocks["list_name"] = timestamp
        }
        if let done = request.done {
            state.todos[idx].done = done
            clocks["done"] = timestamp
            changedClocks["done"] = timestamp
        }
        if let subtasks = request.subtasks {
            state.todos[idx].subtasks = subtasks
            clocks["subtasks"] = timestamp
            changedClocks["subtasks"] = timestamp
        }
        if let sortKey = request.sortKey {
            state.todos[idx].sortKey = sortKey
            clocks["sort_key"] = timestamp
            changedClocks["sort_key"] = timestamp
        }
        state.todos[idx].fieldClocks = clocks
        let updated = state.todos[idx]
        let op = SyncOperation(
            kind: .todoPatch,
            entityID: id,
            clientTS: timestamp,
            baseRev: updated.syncRev ?? 0,
            payload: SyncOpPayload(
                title: request.title,
                dueDate: request.dueDate,
                dueBucket: request.dueBucket,
                dueLabel: request.dueBucket == "today" ? "Today" : request.dueDate,
                listName: request.listName,
                done: request.done,
                subtasks: request.subtasks,
                sortKey: request.sortKey,
                fieldClocks: changedClocks
            )
        )
        appendOutbox(op)
        try persist()
        return (updated, op)
    }

    public func deleteTodoOffline(
        id: String,
        timestamp: String = SyncClock.nowTimestamp()
    ) throws -> SyncOperation? {
        ensureLoaded()
        guard let idx = state.todos.firstIndex(where: { $0.id == id && !$0.isDeleted }) else {
            return nil
        }
        let now = Date()
        state.todos[idx].deletedAt = now
        var clocks = state.todos[idx].fieldClocks ?? [:]
        clocks["deleted_at"] = timestamp
        state.todos[idx].fieldClocks = clocks
        let op = SyncOperation(
            kind: .todoDelete,
            entityID: id,
            clientTS: timestamp,
            baseRev: state.todos[idx].syncRev ?? 0,
            payload: SyncOpPayload(fieldClocks: ["deleted_at": timestamp], deletedAt: now)
        )
        appendOutbox(op)
        try persist()
        return op
    }

    public func reorderTodoOffline(
        id: String,
        beforeID: String?,
        afterID: String?,
        timestamp: String = SyncClock.nowTimestamp()
    ) throws -> (TodoItem, SyncOperation)? {
        ensureLoaded()
        state.todos = SyncMerge.assignMissingSortKeys(state.todos)
        guard let idx = state.todos.firstIndex(where: { $0.id == id && !$0.isDeleted }) else {
            return nil
        }
        let leftKey = beforeID.flatMap { bid in state.todos.first(where: { $0.id == bid })?.sortKey }
        let rightKey = afterID.flatMap { aid in state.todos.first(where: { $0.id == aid })?.sortKey }
        let newKey = FractionalIndex.between(leftKey, rightKey)
        state.todos[idx].sortKey = newKey
        var clocks = state.todos[idx].fieldClocks ?? [:]
        clocks["sort_key"] = timestamp
        state.todos[idx].fieldClocks = clocks
        let updated = state.todos[idx]
        state.todos = SyncMerge.sortTodos(state.todos)

        let op = SyncOperation(
            kind: .todoReorder,
            entityID: id,
            clientTS: timestamp,
            baseRev: updated.syncRev ?? 0,
            payload: SyncOpPayload(sortKey: newKey, fieldClocks: ["sort_key": timestamp])
        )
        appendOutbox(op)
        try persist()
        return (updated, op)
    }

    public func saveNoteOffline(
        path: String,
        name: String,
        text: String,
        baseRev: String,
        syncRev: Int64? = nil,
        timestamp: String = SyncClock.nowTimestamp()
    ) throws -> (NotePage, SyncOperation) {
        ensureLoaded()
        guard !NoteLimits.exceedsMaxBytes(text) else {
            throw OfflineWorkspaceError.noteTooLarge(limitKiB: NoteLimits.maxNoteBytes / 1024)
        }
        let cleanPath = NotePage.stripLineFragment(path)
        let now = Date()
        let existing = state.notes[cleanPath]
        let queuedPendingOp = state.outbox.first {
            $0.kind == .noteSave && $0.entityID == cleanPath && !isOpLockedForPush($0.opID)
        }
        let pendingOp = queuedPendingOp ?? state.outbox.first { $0.kind == .noteSave && $0.entityID == cleanPath }
        // An editor that loaded a body at another syncRev than the cache now holds (a pull or a rejected op
        // invalidated it) keeps its text: the op keeps the editor's base_rev so the server answers
        // conflict_copy instead of the edit being dropped.
        let editedFromOlderBase = syncRev.map { $0 > 0 && $0 != (existing?.syncRev ?? 0) } ?? false
        if let existing, existing.deletedAt == nil, !existing.bodyLoaded, pendingOp == nil, !editedFromOlderBase {
            throw OfflineWorkspaceError.noteBodyNotLoaded(path: cleanPath)
        }
        let resolvedSyncRev = pendingOp?.baseRev ?? resolveNoteSyncRev(
            syncRev: syncRev,
            existing: existing,
            baseRev: baseRev
        )
        let resolvedContentRev: String
        if let pendingOp {
            resolvedContentRev = pendingOp.payload.contentRev ?? pendingOp.payload.rev ?? ""
        } else {
            resolvedContentRev = !baseRev.isEmpty ? baseRev : (existing?.contentRev ?? "")
        }
        let cached = CachedNote(
            path: cleanPath,
            name: name,
            text: text,
            rev: resolvedContentRev,
            syncRev: resolvedSyncRev,
            contentRev: resolvedContentRev,
            updatedAt: now,
            updatedLabel: existing?.updatedLabel,
            snippet: existing?.snippet,
            bodyLoaded: true
        )
        state.notes[cleanPath] = cached
        let contentRevPayload = resolvedContentRev.isEmpty ? nil : resolvedContentRev
        let op = SyncOperation(
            kind: .noteSave,
            entityID: cleanPath,
            clientTS: timestamp,
            baseRev: resolvedSyncRev,
            payload: SyncOpPayload(
                path: cleanPath,
                name: name,
                text: text,
                rev: contentRevPayload,
                contentRev: contentRevPayload
            )
        )
        coalesceNoteSaveOutbox(op)
        try persist()
        return (cached.asNotePage, op)
    }

    public func saveNoteOfflineIfCurrent(
        path: String,
        name: String,
        text: String,
        baseRev: String,
        syncRev: Int64? = nil,
        expectedStoreGeneration: UInt64
    ) throws -> (NotePage, SyncOperation)? {
        ensureLoaded()
        guard storeGeneration == expectedStoreGeneration else {
            return nil
        }
        return try saveNoteOffline(
            path: path,
            name: name,
            text: text,
            baseRev: baseRev,
            syncRev: syncRev
        )
    }

    private func resolveNoteSyncRev(syncRev: Int64?, existing: CachedNote?, baseRev: String) -> Int64 {
        if let syncRev, syncRev > 0 { return syncRev }
        if let existingSync = existing?.syncRev, existingSync > 0 { return existingSync }
        if let parsed = Int64(baseRev), parsed > 0 { return parsed }
        return 0
    }

    /// An op that is in flight or was ever handed to the transport may already be applied on the server
    /// (the response can be lost), so it keeps its `op_id` and later edits append after it.
    internal func isOpLockedForPush(_ opID: String) -> Bool {
        inFlightOpIDs.contains(opID) || state.attemptedOpIDs.contains(opID)
    }

    /// Coalesces repeated offline edits to the same note into one queued op while leaving any
    /// in-flight or previously attempted op untouched so edits append after it and rebase on server rev.
    private func coalesceNoteSaveOutbox(_ op: SyncOperation) {
        var replaced = false
        var coalesced: [SyncOperation] = []
        coalesced.reserveCapacity(state.outbox.count + 1)
        for existing in state.outbox {
            let canCoalesce = existing.kind == .noteSave
                && existing.entityID == op.entityID
                && !isOpLockedForPush(existing.opID)
            if canCoalesce {
                if !replaced {
                    coalesced.append(op)
                    replaced = true
                }
            } else {
                coalesced.append(existing)
            }
        }
        if !replaced {
            coalesced.append(op)
        }
        state.outbox = coalesced
    }
}
