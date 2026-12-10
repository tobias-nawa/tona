// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum SyncOpKind: String, Codable, Equatable, Sendable {
    case todoUpsert = "todo.upsert"
    case todoPatch = "todo.patch"
    case todoDelete = "todo.delete"
    case todoReorder = "todo.reorder"
    case noteSave = "note.save"
}

public struct SyncOpPayload: Codable, Equatable, Sendable {
    public var title: String?
    public var dueDate: String?
    public var dueBucket: String?
    public var dueLabel: String?
    public var listName: String?
    public var done: Bool?
    public var subtasks: [TodoSubtask]?
    public var sortKey: String?
    public var fieldClocks: [String: String]?
    public var deletedAt: Date?
    public var path: String?
    public var name: String?
    public var text: String?
    public var rev: String?

    enum CodingKeys: String, CodingKey {
        case title, done, subtasks, path, name, text, rev
        case dueDate = "due_date"
        case dueBucket = "due_bucket"
        case dueLabel = "due_label"
        case listName = "list_name"
        case sortKey = "sort_key"
        case fieldClocks = "field_clocks"
        case deletedAt = "deleted_at"
    }

    public init(
        title: String? = nil,
        dueDate: String? = nil,
        dueBucket: String? = nil,
        dueLabel: String? = nil,
        listName: String? = nil,
        done: Bool? = nil,
        subtasks: [TodoSubtask]? = nil,
        sortKey: String? = nil,
        fieldClocks: [String: String]? = nil,
        deletedAt: Date? = nil,
        path: String? = nil,
        name: String? = nil,
        text: String? = nil,
        rev: String? = nil
    ) {
        self.title = title
        self.dueDate = dueDate
        self.dueBucket = dueBucket
        self.dueLabel = dueLabel
        self.listName = listName
        self.done = done
        self.subtasks = subtasks
        self.sortKey = sortKey
        self.fieldClocks = fieldClocks
        self.deletedAt = deletedAt
        self.path = path
        self.name = name
        self.text = text
        self.rev = rev
    }
}

public struct SyncOperation: Codable, Equatable, Identifiable, Sendable {
    public let opID: String
    public let kind: SyncOpKind
    public let entityID: String
    public let clientTS: String
    public let baseRev: Int64
    public let payload: SyncOpPayload

    public var id: String { opID }

    enum CodingKeys: String, CodingKey {
        case kind, payload
        case opID = "op_id"
        case entityID = "entity_id"
        case clientTS = "client_ts"
        case baseRev = "base_rev"
    }

    public init(
        opID: String = UUIDv7.generate(),
        kind: SyncOpKind,
        entityID: String,
        clientTS: String = SyncClock.nowTimestamp(),
        baseRev: Int64 = 0,
        payload: SyncOpPayload
    ) {
        self.opID = opID
        self.kind = kind
        self.entityID = entityID
        self.clientTS = clientTS
        self.baseRev = baseRev
        self.payload = payload
    }
}

public struct SyncPushRequest: Codable, Equatable, Sendable {
    public let clientID: String
    public let ops: [SyncOperation]

    enum CodingKeys: String, CodingKey {
        case ops
        case clientID = "client_id"
    }

    public init(clientID: String, ops: [SyncOperation]) {
        self.clientID = clientID
        self.ops = ops
    }
}

public struct SyncPushResultItem: Codable, Equatable, Sendable {
    public let opID: String
    public let status: String
    public let entityID: String?
    public let rev: String?
    public let syncRev: Int64?
    public let conflictCopy: String?
    public let message: String?

    enum CodingKeys: String, CodingKey {
        case status, rev, message, error
        case opID = "op_id"
        case entityID = "entity_id"
        case syncRev = "sync_rev"
        case noteRev = "note_rev"
        case conflictPath = "conflict_path"
        case conflictCopy = "conflict_copy"
    }

    public init(
        opID: String,
        status: String,
        entityID: String? = nil,
        rev: String? = nil,
        syncRev: Int64? = nil,
        conflictCopy: String? = nil,
        message: String? = nil
    ) {
        self.opID = opID
        self.status = status
        self.entityID = entityID
        self.rev = rev
        self.syncRev = syncRev
        self.conflictCopy = conflictCopy
        self.message = message
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.opID = try container.decode(String.self, forKey: .opID)
        self.status = try container.decode(String.self, forKey: .status)
        self.entityID = try container.decodeIfPresent(String.self, forKey: .entityID)
        if let strRev = try? container.decodeIfPresent(String.self, forKey: .rev), !strRev.isEmpty {
            self.rev = strRev
        } else if let noteRev = try? container.decodeIfPresent(Int64.self, forKey: .noteRev), noteRev > 0 {
            self.rev = String(noteRev)
        } else {
            self.rev = nil
        }
        self.syncRev = try container.decodeIfPresent(Int64.self, forKey: .syncRev)
        let cp1 = try container.decodeIfPresent(String.self, forKey: .conflictPath)
        let cp2 = try container.decodeIfPresent(String.self, forKey: .conflictCopy)
        let resolvedConflict = (cp1?.isEmpty == false) ? cp1 : ((cp2?.isEmpty == false) ? cp2 : nil)
        self.conflictCopy = resolvedConflict
        let err1 = try container.decodeIfPresent(String.self, forKey: .error)
        let err2 = try container.decodeIfPresent(String.self, forKey: .message)
        self.message = (err1?.isEmpty == false) ? err1 : err2
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(opID, forKey: .opID)
        try container.encode(status, forKey: .status)
        try container.encodeIfPresent(entityID, forKey: .entityID)
        try container.encodeIfPresent(rev, forKey: .rev)
        try container.encodeIfPresent(syncRev, forKey: .syncRev)
        try container.encodeIfPresent(conflictCopy, forKey: .conflictPath)
        try container.encodeIfPresent(message, forKey: .error)
    }

    public var isCompleted: Bool {
        status == "applied" || status == "duplicate" || status == "conflict_copy" || status == "conflict"
    }
}

public struct SyncPushResponse: Codable, Equatable, Sendable {
    public let cursor: Int64?
    public let results: [SyncPushResultItem]

    public init(cursor: Int64? = nil, results: [SyncPushResultItem]) {
        self.cursor = cursor
        self.results = results
    }
}

public struct CachedNote: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { path }
    public let path: String
    public var name: String
    public var text: String
    public var rev: String
    public var updatedAt: Date
    public var updatedLabel: String?
    public var snippet: String?
    public var deletedAt: Date?

    enum CodingKeys: String, CodingKey {
        case path, name, text, rev, snippet, deleted
        case updatedAt = "updated_at"
        case updatedLabel = "updated_label"
        case deletedAt = "deleted_at"
    }

    public init(
        path: String,
        name: String,
        text: String,
        rev: String = "1",
        updatedAt: Date = Date(),
        updatedLabel: String? = nil,
        snippet: String? = nil,
        deletedAt: Date? = nil
    ) {
        self.path = path
        self.name = name
        self.text = text
        self.rev = rev
        self.updatedAt = updatedAt
        self.updatedLabel = updatedLabel
        self.snippet = snippet
        self.deletedAt = deletedAt
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.path = try container.decode(String.self, forKey: .path)
        self.name = try container.decodeIfPresent(String.self, forKey: .name)
            ?? (self.path.split(separator: "/").last.map(String.init) ?? self.path)
        self.text = try container.decodeIfPresent(String.self, forKey: .text) ?? ""
        if let strRev = try? container.decodeIfPresent(String.self, forKey: .rev), !strRev.isEmpty {
            self.rev = strRev
        } else if let intRev = try? container.decodeIfPresent(Int64.self, forKey: .rev) {
            self.rev = String(intRev)
        } else {
            self.rev = "0"
        }
        self.updatedAt = (try? container.decodeIfPresent(Date.self, forKey: .updatedAt)) ?? Date()
        self.updatedLabel = try container.decodeIfPresent(String.self, forKey: .updatedLabel)
        self.snippet = try container.decodeIfPresent(String.self, forKey: .snippet)
        let deletedFlag = try container.decodeIfPresent(Bool.self, forKey: .deleted) ?? false
        if let explicitDeleted = try? container.decodeIfPresent(Date.self, forKey: .deletedAt) {
            self.deletedAt = explicitDeleted
        } else if deletedFlag {
            self.deletedAt = self.updatedAt
        } else {
            self.deletedAt = nil
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(path, forKey: .path)
        try container.encode(name, forKey: .name)
        try container.encode(text, forKey: .text)
        try container.encode(rev, forKey: .rev)
        try container.encode(updatedAt, forKey: .updatedAt)
        try container.encodeIfPresent(updatedLabel, forKey: .updatedLabel)
        try container.encodeIfPresent(snippet, forKey: .snippet)
        try container.encodeIfPresent(deletedAt, forKey: .deletedAt)
    }

    public var asNotePage: NotePage {
        NotePage(path: path, name: name, text: text, rev: rev)
    }

    public var asNoteNode: NoteNode {
        let fallbackSnippet = text
            .components(separatedBy: .newlines)
            .dropFirst()
            .joined(separator: " ")
            .trimmingCharacters(in: .whitespaces)
        return NoteNode(
            path: path,
            name: name,
            snippet: snippet ?? fallbackSnippet,
            updatedLabel: updatedLabel
        )
    }
}

public struct SyncPullResponse: Codable, Equatable, Sendable {
    public let cursor: Int64
    public let todos: [TodoItem]
    public let notes: [CachedNote]
    public let documents: [TonaDocument]
    public let chats: [ChatMeta]

    enum CodingKeys: String, CodingKey {
        case cursor, todos, notes, documents, chats
    }

    public init(
        cursor: Int64,
        todos: [TodoItem] = [],
        notes: [CachedNote] = [],
        documents: [TonaDocument] = [],
        chats: [ChatMeta] = []
    ) {
        self.cursor = cursor
        self.todos = todos
        self.notes = notes
        self.documents = documents
        self.chats = chats
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.cursor = try container.decodeIfPresent(Int64.self, forKey: .cursor) ?? 0
        self.todos = try container.decodeIfPresent([TodoItem].self, forKey: .todos) ?? []
        self.notes = try container.decodeIfPresent([CachedNote].self, forKey: .notes) ?? []
        self.documents = try container.decodeIfPresent([TonaDocument].self, forKey: .documents) ?? []
        self.chats = try container.decodeIfPresent([ChatMeta].self, forKey: .chats) ?? []
    }
}

public struct PendingUpload: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let filename: String
    public let mimeType: String
    public let localFileName: String
    public let byteCount: Int
    public let createdAt: Date
    public var attempts: Int
    public var lastError: String?

    public init(
        id: String = UUIDv7.generate(),
        filename: String,
        mimeType: String = "application/pdf",
        localFileName: String,
        byteCount: Int,
        createdAt: Date = Date(),
        attempts: Int = 0,
        lastError: String? = nil
    ) {
        self.id = id
        self.filename = filename
        self.mimeType = mimeType
        self.localFileName = localFileName
        self.byteCount = byteCount
        self.createdAt = createdAt
        self.attempts = attempts
        self.lastError = lastError
    }
}

public struct NoteConflictNotice: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let originalPath: String
    public let conflictCopyPath: String
    public let createdAt: Date

    public init(
        id: String = UUIDv7.generate(),
        originalPath: String,
        conflictCopyPath: String,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.originalPath = originalPath
        self.conflictCopyPath = conflictCopyPath
        self.createdAt = createdAt
    }
}

public enum SyncStatusState: Equatable, Sendable {
    case synced
    case syncing
    case offline(pending: Int)
    case error(String)
}

public struct SyncSnapshot: Equatable, Sendable {
    public let isOnline: Bool
    public let pendingCount: Int
    public let pendingOpsCount: Int
    public let pendingUploadsCount: Int
    public let lastSyncDate: Date?
    public let syncState: SyncStatusState
    public let conflictNotices: [NoteConflictNotice]
    public let pendingNotePaths: Set<String>

    public init(
        isOnline: Bool = true,
        pendingCount: Int = 0,
        pendingOpsCount: Int = 0,
        pendingUploadsCount: Int = 0,
        lastSyncDate: Date? = nil,
        syncState: SyncStatusState = .synced,
        conflictNotices: [NoteConflictNotice] = [],
        pendingNotePaths: Set<String> = []
    ) {
        self.isOnline = isOnline
        self.pendingCount = pendingCount
        self.pendingOpsCount = pendingOpsCount
        self.pendingUploadsCount = pendingUploadsCount
        self.lastSyncDate = lastSyncDate
        self.syncState = syncState
        self.conflictNotices = conflictNotices
        self.pendingNotePaths = pendingNotePaths
    }
}

public protocol SyncTransportProtocol: Sendable {
    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse
    func pullSyncDelta(since cursor: Int64) async throws -> SyncPullResponse
    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument
}

public enum SyncClock: Sendable {
    /// Fixed-width UTC RFC3339Nano timestamp whose lexicographical order matches chronological order
    /// (matching Go `sync.FixedNanoLayout`).
    public static func nowTimestamp(date: Date = Date()) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        let iso = formatter.string(from: date)
        if let dot = iso.firstIndex(of: "."), let z = iso.lastIndex(of: "Z") {
            let frac = iso[iso.index(after: dot)..<z]
            let padded = frac.count < 9 ? frac + String(repeating: "0", count: 9 - frac.count) : String(frac.prefix(9))
            return "\(iso[..<dot]).\(padded)Z"
        }
        return iso
    }
}
