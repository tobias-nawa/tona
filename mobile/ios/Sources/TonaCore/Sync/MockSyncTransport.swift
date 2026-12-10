// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Deterministic in-memory sync server simulation for unit tests and `--ui-testing` simulator runs.
public actor MockSyncTransport: SyncTransportProtocol {
    public private(set) var cursor: Int64 = 0
    public private(set) var appliedOpIDs: Set<String> = []
    public private(set) var pushCallCount: Int = 0
    public private(set) var pullCallCount: Int = 0
    public private(set) var uploadedFilenames: [String] = []

    private var todos: [String: TodoItem] = [:]
    private var notes: [String: CachedNote] = [:]
    private var documents: [TonaDocument] = []
    private var chats: [ChatMeta] = []
    private var nextFailError: Error?

    public init(
        todos: [TodoItem] = [],
        notes: [CachedNote] = [],
        documents: [TonaDocument] = [],
        chats: [ChatMeta] = []
    ) {
        let sorted = SyncMerge.assignMissingSortKeys(todos)
        for todo in sorted {
            self.todos[todo.id] = todo
        }
        for note in notes {
            self.notes[note.path] = note
        }
        self.documents = documents
        self.chats = chats
    }

    public static func seededForTesting() -> MockSyncTransport {
        let noteEntries = OfflineDemoSeed.makeNotes().map { page, _ in
            CachedNote(path: page.path, name: page.name, text: page.text, rev: page.rev)
        }
        let chatMetas = OfflineDemoSeed.makeChats().map(\.meta)
        return MockSyncTransport(
            todos: OfflineDemoSeed.makeTodos(),
            notes: noteEntries,
            documents: OfflineDemoSeed.makeDocuments(),
            chats: chatMetas
        )
    }

    public func setNextError(_ error: Error?) {
        nextFailError = error
    }

    public func injectRemoteTodo(_ item: TodoItem) {
        cursor += 1
        var updated = item
        updated.syncRev = cursor
        todos[item.id] = updated
    }

    public func injectRemoteNote(_ note: CachedNote) {
        cursor += 1
        notes[note.path] = note
    }

    public func currentServerTodos() -> [TodoItem] {
        SyncMerge.sortTodos(Array(todos.values))
    }

    public func currentServerNotes() -> [String: CachedNote] {
        notes
    }

    public func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        pushCallCount += 1
        if let err = nextFailError {
            nextFailError = nil
            throw err
        }

        var results: [SyncPushResultItem] = []
        for op in request.ops {
            if appliedOpIDs.contains(op.opID) {
                results.append(SyncPushResultItem(opID: op.opID, status: "duplicate", entityID: op.entityID))
                continue
            }
            appliedOpIDs.insert(op.opID)
            cursor += 1

            switch op.kind {
            case .todoUpsert:
                var item = TodoItem(
                    id: op.entityID,
                    title: op.payload.title ?? "",
                    dueBucket: op.payload.dueBucket ?? "today",
                    dueLabel: op.payload.dueLabel,
                    listName: op.payload.listName,
                    subtasks: op.payload.subtasks ?? [],
                    sortKey: op.payload.sortKey,
                    fieldClocks: op.payload.fieldClocks,
                    syncRev: cursor
                )
                item.done = op.payload.done ?? false
                item.dueDate = op.payload.dueDate
                todos[item.id] = item
                results.append(SyncPushResultItem(opID: op.opID, status: "applied", entityID: item.id, syncRev: cursor))

            case .todoPatch, .todoReorder:
                var existing = todos[op.entityID] ?? TodoItem(id: op.entityID, title: op.payload.title ?? "")
                var incoming = existing
                if let title = op.payload.title { incoming.title = title }
                if let dueDate = op.payload.dueDate { incoming.dueDate = dueDate }
                if let dueBucket = op.payload.dueBucket { incoming.dueBucket = dueBucket }
                if let dueLabel = op.payload.dueLabel { incoming.dueLabel = dueLabel }
                if let listName = op.payload.listName { incoming.listName = listName }
                if let done = op.payload.done { incoming.done = done }
                if let subtasks = op.payload.subtasks { incoming.subtasks = subtasks }
                if let sortKey = op.payload.sortKey { incoming.sortKey = sortKey }
                incoming.fieldClocks = op.payload.fieldClocks
                incoming.syncRev = cursor
                existing = SyncMerge.mergeTodo(local: existing, remote: incoming)
                existing.syncRev = cursor
                todos[op.entityID] = existing
                results.append(SyncPushResultItem(opID: op.opID, status: "applied", entityID: op.entityID, syncRev: cursor))

            case .todoDelete:
                if var existing = todos[op.entityID] {
                    existing.deletedAt = op.payload.deletedAt ?? Date()
                    var clocks = existing.fieldClocks ?? [:]
                    clocks["deleted_at"] = op.clientTS
                    existing.fieldClocks = clocks
                    existing.syncRev = cursor
                    todos[op.entityID] = existing
                }
                results.append(SyncPushResultItem(opID: op.opID, status: "applied", entityID: op.entityID, syncRev: cursor))

            case .noteSave:
                let path = op.payload.path ?? op.entityID
                let text = op.payload.text ?? ""
                let name = op.payload.name ?? path
                let serverNote = notes[path]
                let serverSyncRev = serverNote?.syncRev ?? 0
                let contentMatchesFallback = op.baseRev == 0
                    && serverNote != nil
                    && !(op.payload.contentRev ?? "").isEmpty
                    && op.payload.contentRev == serverNote?.contentRev
                if let serverNote,
                   !contentMatchesFallback,
                   op.baseRev > 0,
                   serverSyncRev != op.baseRev {
                    let conflictPath = "\(path) (Offline conflict)"
                    let conflictNote = CachedNote(
                        path: conflictPath,
                        name: conflictPath,
                        text: text,
                        rev: "1",
                        syncRev: 1,
                        updatedAt: Date()
                    )
                    notes[conflictPath] = conflictNote
                    results.append(
                        SyncPushResultItem(
                            opID: op.opID,
                            status: "conflict_copy",
                            entityID: path,
                            rev: serverNote.rev,
                            noteRev: serverSyncRev,
                            syncRev: cursor,
                            conflictCopy: conflictPath
                        )
                    )
                } else {
                    let nextSyncRev = serverSyncRev + 1
                    let nextRev = String(nextSyncRev)
                    notes[path] = CachedNote(
                        path: path,
                        name: name,
                        text: text,
                        rev: nextRev,
                        syncRev: nextSyncRev,
                        updatedAt: Date()
                    )
                    results.append(
                        SyncPushResultItem(
                            opID: op.opID,
                            status: "applied",
                            entityID: path,
                            rev: nextRev,
                            noteRev: nextSyncRev,
                            syncRev: cursor
                        )
                    )
                }
            }
        }
        return SyncPushResponse(cursor: cursor, results: results)
    }

    public func pullSyncDelta(since clientCursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        pullCallCount += 1
        if let err = nextFailError {
            nextFailError = nil
            throw err
        }
        let deltaTodos = clientCursor == 0
            ? Array(todos.values)
            : todos.values.filter { ($0.syncRev ?? 0) > clientCursor }
        return SyncPullResponse(
            cursor: cursor,
            epoch: epoch,
            reset: false,
            todos: SyncMerge.sortTodos(deltaTodos),
            notes: Array(notes.values),
            documents: documents,
            chats: chats
        )
    }

    public func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        if let err = nextFailError {
            nextFailError = nil
            throw err
        }
        uploadedFilenames.append(filename)
        cursor += 1
        let doc = TonaDocument(
            id: "doc-sync-\(UUIDv7.generate().prefix(8))",
            origName: filename,
            title: filename,
            folder: "Inbox",
            docDate: "Today",
            amount: "-"
        ).withDetails(
            summary: "Uploaded queued offline scan (\(data.count) bytes).",
            pageCount: 1
        )
        documents.insert(doc, at: 0)
        return doc
    }
}
