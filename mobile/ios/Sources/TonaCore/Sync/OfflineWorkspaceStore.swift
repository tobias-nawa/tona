// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public struct OfflineWorkspaceState: Codable, Equatable, Sendable {
    public var clientID: String
    public var syncCursor: Int64
    public var lastSyncDate: Date?
    public var todos: [TodoItem]
    public var notes: [String: CachedNote]
    public var documents: [TonaDocument]
    public var chats: [ChatMeta]
    public var chatDetails: [String: ChatDetail]
    public var canvasWidgets: [String: [CanvasWidget]]
    public var outbox: [SyncOperation]
    public var pendingUploads: [PendingUpload]
    public var conflictNotices: [NoteConflictNotice]

    public init(
        clientID: String = UUIDv7.generate(),
        syncCursor: Int64 = 0,
        lastSyncDate: Date? = nil,
        todos: [TodoItem] = [],
        notes: [String: CachedNote] = [:],
        documents: [TonaDocument] = [],
        chats: [ChatMeta] = [],
        chatDetails: [String: ChatDetail] = [:],
        canvasWidgets: [String: [CanvasWidget]] = [:],
        outbox: [SyncOperation] = [],
        pendingUploads: [PendingUpload] = [],
        conflictNotices: [NoteConflictNotice] = []
    ) {
        self.clientID = clientID
        self.syncCursor = syncCursor
        self.lastSyncDate = lastSyncDate
        self.todos = todos
        self.notes = notes
        self.documents = documents
        self.chats = chats
        self.chatDetails = chatDetails
        self.canvasWidgets = canvasWidgets
        self.outbox = outbox
        self.pendingUploads = pendingUploads
        self.conflictNotices = conflictNotices
    }
}

/// Persistent, atomic on-device store for offline-first workspace caching, outbox ops, and pending uploads.
public actor OfflineWorkspaceStore {
    public let directoryURL: URL
    private let stateFileURL: URL
    internal let uploadsDirectoryURL: URL
    internal var state: OfflineWorkspaceState
    private var isLoaded: Bool = false
    private let encoder: JSONEncoder
    internal let decoder: JSONDecoder

    public init(directoryURL: URL? = nil) {
        let baseDir = directoryURL ?? Self.defaultDirectoryURL()
        self.directoryURL = baseDir
        self.stateFileURL = baseDir.appendingPathComponent("workspace-state.json")
        self.uploadsDirectoryURL = baseDir.appendingPathComponent("uploads", isDirectory: true)
        self.encoder = TonaJSONCoding.makeEncoder()
        self.decoder = TonaJSONCoding.makeDecoder()
        self.state = OfflineWorkspaceState()
    }

    /// Loads cached workspace state from disk on the actor executor without blocking `@MainActor` init.
    public func preload() {
        ensureLoaded()
    }

    internal func ensureLoaded() {
        guard !isLoaded else { return }
        isLoaded = true
        Self.ensureDirectories(base: directoryURL, uploads: uploadsDirectoryURL)
        if let data = try? Data(contentsOf: stateFileURL),
           let loaded = try? decoder.decode(OfflineWorkspaceState.self, from: data) {
            state = loaded
        }
    }

    public static let appGroupIdentifier = "group.com.tobiasnawa.tona.mobile"

    public static func defaultDirectoryURL() -> URL {
        let fm = FileManager.default
        #if os(iOS)
        if let groupContainer = fm.containerURL(forSecurityApplicationGroupIdentifier: appGroupIdentifier) {
            return groupContainer.appendingPathComponent("TonaOffline", isDirectory: true)
        }
        #endif
        if let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            return appSupport.appendingPathComponent("TonaOffline", isDirectory: true)
        }
        return fm.temporaryDirectory.appendingPathComponent("TonaOffline", isDirectory: true)
    }

    public func currentState() -> OfflineWorkspaceState { ensureLoaded(); return state }
    public func clientID() -> String { ensureLoaded(); return state.clientID }
    public func syncCursor() -> Int64 { ensureLoaded(); return state.syncCursor }
    public func lastSyncDate() -> Date? { ensureLoaded(); return state.lastSyncDate }
    public func outbox() -> [SyncOperation] { ensureLoaded(); return state.outbox }
    public func pendingUploads() -> [PendingUpload] { ensureLoaded(); return state.pendingUploads }
    public func conflictNotices() -> [NoteConflictNotice] { ensureLoaded(); return state.conflictNotices }
    public func pendingCount() -> Int { ensureLoaded(); return state.outbox.count + state.pendingUploads.count }
    public func pendingNotePaths() -> Set<String> { ensureLoaded(); return Set(state.outbox.filter { $0.kind == .noteSave }.map(\.entityID)) }
    public func activeTodos() -> [TodoItem] { ensureLoaded(); return SyncMerge.sortTodos(state.todos.filter { !$0.isDeleted }) }

    public func todoListResponse(view: String, listName: String?) -> TodoListResponse {
        let active = activeTodos()
        let filtered: [TodoItem]
        switch view {
        case "today":
            filtered = active.filter { $0.dueBucket == "today" }
        case "upcoming":
            filtered = active.filter { !$0.done }
        default:
            if let listName, !listName.isEmpty {
                filtered = active.filter { $0.listName == listName }
            } else {
                filtered = active
            }
        }
        let openToday = active.filter { !$0.done && $0.dueBucket == "today" }.count
        let openUpcoming = active.filter { !$0.done }.count
        let completed = active.filter(\.done).count
        var listCounts: [String: Int] = [:]
        for todo in active {
            let name = todo.listName ?? "General"
            listCounts[name, default: 0] += todo.done ? 0 : 1
        }
        let entries = listCounts.keys.sorted().map { TodoListEntry(name: $0, count: listCounts[$0] ?? 0) }
        return TodoListResponse(
            todos: filtered,
            counts: TodoCounts(today: openToday, upcoming: openUpcoming, all: active.count, completed: completed),
            lists: entries
        )
    }

    public func cachedDocuments(folder: String? = nil) -> DocumentListResponse {
        ensureLoaded()
        let allFolders = Array(Set(state.documents.map(\.folder))).sorted()
        let filtered: [TonaDocument]
        if let folder, !folder.isEmpty, folder != "all" {
            filtered = state.documents.filter { $0.folder == folder }
        } else {
            filtered = state.documents
        }
        return DocumentListResponse(documents: filtered, folders: allFolders)
    }

    public func cachedNoteNodes() -> [NoteNode] {
        ensureLoaded()
        return state.notes.values
            .filter { $0.deletedAt == nil }
            .sorted { $0.updatedAt > $1.updatedAt }
            .map(\.asNoteNode)
    }

    public func cachedNotePage(path: String) -> NotePage? {
        ensureLoaded()
        guard let note = state.notes[path], note.deletedAt == nil else { return nil }
        return note.asNotePage
    }

    public func cachedChats() -> [ChatMeta] {
        ensureLoaded()
        return state.chats.sorted { $0.updated > $1.updated }
    }

    public func cachedChatDetail(id: String) -> ChatDetail? {
        ensureLoaded()
        return state.chatDetails[id]
    }

    public func cachedCanvasWidgets(chatID: String) -> [CanvasWidget] {
        ensureLoaded()
        return state.canvasWidgets[chatID] ?? []
    }

    public func searchOffline(query: String, limit: Int = 6) -> [SearchHit] {
        ensureLoaded()
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !needle.isEmpty else { return [] }
        var hits: [SearchHit] = []
        for note in state.notes.values where note.deletedAt == nil {
            if note.name.lowercased().contains(needle) || note.text.lowercased().contains(needle) {
                hits.append(SearchHit(kind: "note", src: note.path, title: note.name, snippet: String(note.text.prefix(120))))
            }
        }
        for doc in state.documents {
            let haystack = "\(doc.title) \(doc.folder) \(doc.summary ?? "")".lowercased()
            if haystack.contains(needle) {
                hits.append(SearchHit(kind: "document", src: doc.id, title: doc.displayTitle, snippet: "\(doc.folder) \u{00B7} \(doc.displayAmount)"))
            }
        }
        for chat in state.chats {
            let detail = state.chatDetails[chat.id]
            let matchesTitle = chat.title.lowercased().contains(needle)
            let matchesBody = detail?.messages.contains { $0.content.lowercased().contains(needle) } ?? false
            if matchesTitle || matchesBody {
                let count = detail?.messages.count ?? 0
                hits.append(SearchHit(kind: "chat", src: chat.id, title: chat.title, snippet: "\(count)"))
            }
        }
        return Array(hits.prefix(max(1, limit * 3)))
    }

    public func seedIfEmpty(
        todos: [TodoItem],
        notes: [CachedNote],
        documents: [TonaDocument],
        chats: [ChatMeta],
        chatDetails: [ChatDetail] = [],
        widgets: [String: [CanvasWidget]] = [:]
    ) throws {
        ensureLoaded()
        guard state.todos.isEmpty && state.notes.isEmpty && state.documents.isEmpty && state.chats.isEmpty else {
            return
        }
        state.todos = SyncMerge.assignMissingSortKeys(todos)
        for note in notes {
            state.notes[note.path] = note
        }
        state.documents = documents
        state.chats = chats
        for detail in chatDetails {
            state.chatDetails[detail.id] = detail
        }
        state.canvasWidgets = widgets
        try persist()
    }

    public func cacheRemoteSnapshot(
        todos: [TodoItem]? = nil,
        notes: [CachedNote]? = nil,
        documents: [TonaDocument]? = nil,
        chats: [ChatMeta]? = nil
    ) throws {
        ensureLoaded()
        if let todos { mergeRemoteTodos(todos) }
        if let notes { mergeRemoteNotes(notes) }
        if let documents { state.documents = documents }
        if let chats { state.chats = chats }
        try persist()
    }

    public func cacheChatDetail(_ detail: ChatDetail, widgets: [CanvasWidget]? = nil) throws {
        ensureLoaded()
        state.chatDetails[detail.id] = detail
        if let idx = state.chats.firstIndex(where: { $0.id == detail.id }) {
            state.chats[idx] = detail.meta
        } else {
            state.chats.insert(detail.meta, at: 0)
        }
        if let widgets {
            state.canvasWidgets[detail.id] = widgets
        }
        try persist()
    }

    public func cacheNotePage(_ page: NotePage) throws {
        ensureLoaded()
        let existing = state.notes[page.path]
        state.notes[page.path] = CachedNote(
            path: page.path,
            name: page.name,
            text: page.text,
            rev: page.rev,
            updatedAt: existing?.updatedAt ?? Date(),
            updatedLabel: existing?.updatedLabel
        )
        try persist()
    }

    public func queueUpload(filename: String, mimeType: String = "application/pdf", data: Data) throws -> PendingUpload {
        ensureLoaded()
        let id = UUIDv7.generate()
        let safeExt = URL(fileURLWithPath: filename).pathExtension
        let localName = safeExt.isEmpty ? "\(id).bin" : "\(id).\(safeExt)"
        let fileURL = uploadsDirectoryURL.appendingPathComponent(localName)
        try Self.writeProtected(data: data, to: fileURL)
        let upload = PendingUpload(
            id: id,
            filename: filename.isEmpty ? "scan.pdf" : filename,
            mimeType: mimeType,
            localFileName: localName,
            byteCount: data.count
        )
        state.pendingUploads.append(upload)
        try persist()
        return upload
    }

    public func readUploadData(id: String) -> Data? {
        ensureLoaded()
        guard let item = state.pendingUploads.first(where: { $0.id == id }) else { return nil }
        let fileURL = uploadsDirectoryURL.appendingPathComponent(item.localFileName)
        return try? Data(contentsOf: fileURL)
    }

    public func completeUpload(id: String, uploadedDocument: TonaDocument) throws {
        ensureLoaded()
        if let item = state.pendingUploads.first(where: { $0.id == id }) {
            let fileURL = uploadsDirectoryURL.appendingPathComponent(item.localFileName)
            try? FileManager.default.removeItem(at: fileURL)
        }
        state.pendingUploads.removeAll { $0.id == id }
        if let idx = state.documents.firstIndex(where: { $0.id == uploadedDocument.id }) {
            state.documents[idx] = uploadedDocument
        } else {
            state.documents.insert(uploadedDocument, at: 0)
        }
        try persist()
    }

    public func recordUploadFailure(id: String, message: String) throws {
        ensureLoaded()
        if let idx = state.pendingUploads.firstIndex(where: { $0.id == id }) {
            state.pendingUploads[idx].attempts += 1
            state.pendingUploads[idx].lastError = message
            try persist()
        }
    }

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
                if let rev = res.rev, op.kind == .noteSave, var note = state.notes[op.entityID] {
                    note.rev = rev
                    state.notes[op.entityID] = note
                }
                if let conflictPath = res.conflictCopy, !conflictPath.isEmpty {
                    let notice = NoteConflictNotice(originalPath: op.entityID, conflictCopyPath: conflictPath)
                    state.conflictNotices.insert(notice, at: 0)
                    newConflicts.append(notice)
                }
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
        mergeRemoteTodos(delta.todos)
        mergeRemoteNotes(delta.notes)
        if !delta.documents.isEmpty {
            var docsByID = Dictionary(uniqueKeysWithValues: state.documents.map { ($0.id, $0) })
            for doc in delta.documents {
                docsByID[doc.id] = doc
            }
            state.documents = Array(docsByID.values).sorted { $0.docDate > $1.docDate }
        }
        if !delta.chats.isEmpty {
            var chatsByID = Dictionary(uniqueKeysWithValues: state.chats.map { ($0.id, $0) })
            for chat in delta.chats {
                chatsByID[chat.id] = chat
            }
            state.chats = Array(chatsByID.values).sorted { $0.updated > $1.updated }
        }
        if delta.cursor > state.syncCursor {
            state.syncCursor = delta.cursor
        }
        state.lastSyncDate = now
        try persist()
    }

    public func dismissConflictNotice(id: String) throws {
        ensureLoaded()
        state.conflictNotices.removeAll { $0.id == id }
        try persist()
    }

    public func reset() throws {
        isLoaded = true
        state = OfflineWorkspaceState()
        try? FileManager.default.removeItem(at: uploadsDirectoryURL)
        try? FileManager.default.removeItem(at: shareInboxDirectoryURL)
        Self.ensureDirectories(base: directoryURL, uploads: uploadsDirectoryURL)
        try persist()
    }

    internal func appendOutbox(_ op: SyncOperation) {
        if !state.outbox.contains(where: { $0.opID == op.opID }) {
            state.outbox.append(op)
        }
    }

    internal func persist() throws {
        Self.ensureDirectories(base: directoryURL, uploads: uploadsDirectoryURL)
        let data = try encoder.encode(state)
        try Self.writeProtected(data: data, to: stateFileURL)
    }

    private func mergeRemoteTodos(_ incoming: [TodoItem]) {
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

    private func mergeRemoteNotes(_ incoming: [CachedNote]) {
        for remote in incoming {
            if let existing = state.notes[remote.path], remote.text.isEmpty {
                var merged = existing
                // Preserve existing.rev when cached text is present or remote stub omits rev,
                // preventing tree refreshes from downgrading revisions and triggering conflict copies.
                if existing.text.isEmpty && !remote.rev.isEmpty {
                    merged.rev = remote.rev
                }
                merged.name = remote.name
                merged.updatedAt = remote.updatedAt
                merged.updatedLabel = remote.updatedLabel ?? existing.updatedLabel
                merged.snippet = remote.snippet ?? existing.snippet
                merged.deletedAt = remote.deletedAt
                state.notes[remote.path] = merged
            } else {
                state.notes[remote.path] = remote
            }
        }
    }

    private static func ensureDirectories(base: URL, uploads: URL) {
        let fm = FileManager.default
        #if os(iOS)
        let attrs: [FileAttributeKey: Any] = [
            .protectionKey: FileProtectionType.completeUntilFirstUserAuthentication,
        ]
        #else
        let attrs: [FileAttributeKey: Any]? = nil
        #endif
        try? fm.createDirectory(at: base, withIntermediateDirectories: true, attributes: attrs)
        try? fm.createDirectory(at: uploads, withIntermediateDirectories: true, attributes: attrs)
    }

    private static func writeProtected(data: Data, to url: URL) throws {
        #if os(iOS)
        try data.write(to: url, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
        #else
        try data.write(to: url, options: [.atomic])
        #endif
    }
}
