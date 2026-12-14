// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public struct OfflineWorkspaceState: Codable, Equatable, Sendable {
    public var clientID: String
    public var syncCursor: Int64
    public var syncEpoch: String?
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
    public var rejectedOps: [RejectedSyncOp]
    public var rejectedUploads: [RejectedUpload]

    enum CodingKeys: String, CodingKey {
        case clientID, syncCursor, syncEpoch, lastSyncDate, todos, notes
        case documents, chats, chatDetails, canvasWidgets, outbox
        case pendingUploads, conflictNotices, rejectedOps, rejectedUploads
    }

    public init(
        clientID: String = UUIDv7.generate(),
        syncCursor: Int64 = 0,
        syncEpoch: String? = nil,
        lastSyncDate: Date? = nil,
        todos: [TodoItem] = [],
        notes: [String: CachedNote] = [:],
        documents: [TonaDocument] = [],
        chats: [ChatMeta] = [],
        chatDetails: [String: ChatDetail] = [:],
        canvasWidgets: [String: [CanvasWidget]] = [:],
        outbox: [SyncOperation] = [],
        pendingUploads: [PendingUpload] = [],
        conflictNotices: [NoteConflictNotice] = [],
        rejectedOps: [RejectedSyncOp] = [],
        rejectedUploads: [RejectedUpload] = []
    ) {
        self.clientID = clientID
        self.syncCursor = syncCursor
        self.syncEpoch = syncEpoch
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
        self.rejectedOps = rejectedOps
        self.rejectedUploads = rejectedUploads
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.clientID = try container.decodeIfPresent(String.self, forKey: .clientID) ?? UUIDv7.generate()
        self.syncCursor = try container.decodeIfPresent(Int64.self, forKey: .syncCursor) ?? 0
        self.syncEpoch = try container.decodeIfPresent(String.self, forKey: .syncEpoch)
        self.lastSyncDate = try container.decodeIfPresent(Date.self, forKey: .lastSyncDate)
        self.todos = try container.decodeIfPresent([TodoItem].self, forKey: .todos) ?? []
        self.notes = try container.decodeIfPresent([String: CachedNote].self, forKey: .notes) ?? [:]
        self.documents = try container.decodeIfPresent([TonaDocument].self, forKey: .documents) ?? []
        self.chats = try container.decodeIfPresent([ChatMeta].self, forKey: .chats) ?? []
        self.chatDetails = try container.decodeIfPresent([String: ChatDetail].self, forKey: .chatDetails) ?? [:]
        self.canvasWidgets = try container.decodeIfPresent([String: [CanvasWidget]].self, forKey: .canvasWidgets) ?? [:]
        self.outbox = try container.decodeIfPresent([SyncOperation].self, forKey: .outbox) ?? []
        self.pendingUploads = try container.decodeIfPresent([PendingUpload].self, forKey: .pendingUploads) ?? []
        self.conflictNotices = try container.decodeIfPresent([NoteConflictNotice].self, forKey: .conflictNotices) ?? []
        self.rejectedOps = try container.decodeIfPresent([RejectedSyncOp].self, forKey: .rejectedOps) ?? []
        self.rejectedUploads = try container.decodeIfPresent([RejectedUpload].self, forKey: .rejectedUploads) ?? []
    }
}

/// Persistent, atomic on-device store for offline-first workspace caching, outbox ops, and pending uploads.
public actor OfflineWorkspaceStore {
    public let directoryURL: URL
    private let stateFileURL: URL
    internal let uploadsDirectoryURL: URL
    internal var state: OfflineWorkspaceState
    internal var inFlightOpIDs: Set<String> = []
    private var isLoaded: Bool = false
    private let encoder: JSONEncoder
    internal let decoder: JSONDecoder
    private let cachePersistDebounceNanoseconds: UInt64
    private var pendingCachePersistTask: Task<Void, Never>?
    private var hasDirtyCacheWrite: Bool = false
    public private(set) var diskWriteCount: Int = 0
    public private(set) var storeGeneration: UInt64 = 0

    public init(
        directoryURL: URL? = nil,
        cachePersistDebounceNanoseconds: UInt64 = 150_000_000
    ) {
        let baseDir = directoryURL ?? Self.defaultDirectoryURL()
        self.directoryURL = baseDir
        self.stateFileURL = baseDir.appendingPathComponent("workspace-state.json")
        self.uploadsDirectoryURL = baseDir.appendingPathComponent("uploads", isDirectory: true)
        self.encoder = TonaJSONCoding.makeEncoder()
        self.decoder = TonaJSONCoding.makeDecoder()
        self.cachePersistDebounceNanoseconds = cachePersistDebounceNanoseconds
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
    public func syncEpoch() -> String? { ensureLoaded(); return state.syncEpoch }
    public func lastSyncDate() -> Date? { ensureLoaded(); return state.lastSyncDate }
    public func outbox() -> [SyncOperation] { ensureLoaded(); return state.outbox }
    public func pendingUploads() -> [PendingUpload] { ensureLoaded(); return state.pendingUploads }
    public func conflictNotices() -> [NoteConflictNotice] { ensureLoaded(); return state.conflictNotices }
    public func rejectedOps() -> [RejectedSyncOp] { ensureLoaded(); return state.rejectedOps }
    public func rejectedUploads() -> [RejectedUpload] { ensureLoaded(); return state.rejectedUploads }
    public func pendingCount() -> Int { ensureLoaded(); return state.outbox.count + state.pendingUploads.count }
    public func pendingNotePaths() -> Set<String> { ensureLoaded(); return Set(state.outbox.filter { $0.kind == .noteSave }.map(\.entityID)) }
    public func activeTodos() -> [TodoItem] { ensureLoaded(); return SyncMerge.sortTodos(state.todos.filter { !$0.isDeleted }) }

    public func todoListResponse(view: String, listName: String?) -> TodoListResponse {
        let active = activeTodos()
        let filtered: [TodoItem]
        switch view {
        case "today":
            filtered = active.filter(\.isDueTodayOrOverdue)
        case "upcoming":
            filtered = active.filter { !$0.done }
        default:
            if let listName, !listName.isEmpty {
                filtered = active.filter { $0.listName == listName }
            } else {
                filtered = active
            }
        }
        let openToday = active.filter { !$0.done && $0.isDueTodayOrOverdue }.count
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

    public func cachedNote(path: String) -> CachedNote? {
        ensureLoaded()
        guard let note = state.notes[path], note.deletedAt == nil else { return nil }
        return note
    }

    public func cachedNotePage(path: String) -> NotePage? {
        cachedNote(path: path)?.asNotePage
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
        state.todos = SyncMerge.assignMissingSortKeys(Self.deduplicateKeepingLatest(todos))
        for note in notes {
            state.notes[note.path] = note
        }
        state.documents = Self.deduplicateKeepingLatest(documents.filter { !$0.isDeleted && !$0.isLocalScope })
        state.chats = Self.deduplicateKeepingLatest(chats.filter { !$0.isDeleted })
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
        if let documents { mergeRemoteDocuments(documents) }
        if let chats { state.chats = Self.deduplicateKeepingLatest(chats.filter { !$0.isDeleted }) }
        scheduleCoalescedPersist()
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
        scheduleCoalescedPersist()
    }

    public func cacheNotePage(_ page: NotePage) throws {
        ensureLoaded()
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

    public func dismissConflictNotice(id: String) throws {
        ensureLoaded()
        state.conflictNotices.removeAll { $0.id == id }
        try persist()
    }

    public func clearRejectedOps() throws {
        ensureLoaded()
        state.rejectedOps.removeAll()
        try persist()
    }

    public func clearRejectedUploads() throws {
        ensureLoaded()
        state.rejectedUploads.removeAll()
        try persist()
    }

    public func reset() throws {
        pendingCachePersistTask?.cancel()
        pendingCachePersistTask = nil
        hasDirtyCacheWrite = false
        isLoaded = true
        storeGeneration &+= 1
        inFlightOpIDs.removeAll()
        state = OfflineWorkspaceState()
        try? FileManager.default.removeItem(at: uploadsDirectoryURL)
        try? FileManager.default.removeItem(at: shareInboxDirectoryURL)
        try? FileManager.default.removeItem(at: shareStagingDirectoryURL)
        Self.ensureDirectories(base: directoryURL, uploads: uploadsDirectoryURL)
        try persist()
    }

    public func flushPendingPersist() throws {
        pendingCachePersistTask?.cancel()
        pendingCachePersistTask = nil
        guard hasDirtyCacheWrite else { return }
        try persist()
    }

    internal func appendOutbox(_ op: SyncOperation) {
        if !state.outbox.contains(where: { $0.opID == op.opID }) {
            state.outbox.append(op)
        }
    }

    internal func persist() throws {
        pendingCachePersistTask?.cancel()
        pendingCachePersistTask = nil
        hasDirtyCacheWrite = false
        Self.ensureDirectories(base: directoryURL, uploads: uploadsDirectoryURL)
        let data = try encoder.encode(state)
        try Self.writeProtected(data: data, to: stateFileURL)
        diskWriteCount += 1
    }

    internal func scheduleCoalescedPersist() {
        if cachePersistDebounceNanoseconds == 0 {
            try? persist()
            return
        }
        hasDirtyCacheWrite = true
        pendingCachePersistTask?.cancel()
        let delay = cachePersistDebounceNanoseconds
        pendingCachePersistTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: delay)
            guard !Task.isCancelled else { return }
            await self?.flushCoalescedPersistIfNeeded()
        }
    }

    private func flushCoalescedPersistIfNeeded() {
        guard hasDirtyCacheWrite else { return }
        try? persist()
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
