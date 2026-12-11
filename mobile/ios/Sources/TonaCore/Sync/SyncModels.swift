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
    public var contentRev: String?

    enum CodingKeys: String, CodingKey {
        case title, done, subtasks, path, name, text, rev
        case dueDate = "due_date"
        case dueBucket = "due_bucket"
        case dueLabel = "due_label"
        case listName = "list_name"
        case sortKey = "sort_key"
        case fieldClocks = "field_clocks"
        case deletedAt = "deleted_at"
        case contentRev = "content_rev"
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
        rev: String? = nil,
        contentRev: String? = nil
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
        self.contentRev = contentRev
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
    public let noteRev: Int64?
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
        noteRev: Int64? = nil,
        syncRev: Int64? = nil,
        conflictCopy: String? = nil,
        message: String? = nil
    ) {
        self.opID = opID
        self.status = status
        self.entityID = entityID
        self.rev = rev
        self.noteRev = noteRev
        self.syncRev = syncRev
        self.conflictCopy = conflictCopy
        self.message = message
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.opID = try container.decode(String.self, forKey: .opID)
        self.status = try container.decode(String.self, forKey: .status)
        self.entityID = try container.decodeIfPresent(String.self, forKey: .entityID)

        let decodedNoteRev = try? container.decodeIfPresent(Int64.self, forKey: .noteRev)
        let decodedRevInt = try? container.decodeIfPresent(Int64.self, forKey: .rev)
        let decodedRevStr = try? container.decodeIfPresent(String.self, forKey: .rev)

        if let nRev = decodedNoteRev, nRev > 0 {
            self.noteRev = nRev
        } else if let rInt = decodedRevInt, rInt > 0 {
            self.noteRev = rInt
        } else {
            self.noteRev = nil
        }

        if let strRev = decodedRevStr, !strRev.isEmpty {
            self.rev = strRev
        } else if let rInt = decodedRevInt, rInt > 0 {
            self.rev = String(rInt)
        } else if let nRev = decodedNoteRev, nRev > 0 {
            self.rev = String(nRev)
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
        try container.encodeIfPresent(noteRev, forKey: .noteRev)
        try container.encodeIfPresent(syncRev, forKey: .syncRev)
        try container.encodeIfPresent(conflictCopy, forKey: .conflictPath)
        try container.encodeIfPresent(message, forKey: .error)
    }

    public var isAppliedOrDuplicate: Bool {
        status == "applied" || status == "duplicate"
    }

    public var isConflictCopy: Bool {
        status == "conflict_copy" || status == "conflict"
    }

    public var isCompleted: Bool {
        isAppliedOrDuplicate || isConflictCopy
    }

    public var isRejected: Bool {
        status == "rejected"
    }

    public var resolvedNoteSyncRev: Int64? {
        if let noteRev, noteRev > 0 { return noteRev }
        if let rev, let parsed = Int64(rev), parsed > 0 { return parsed }
        if let syncRev, syncRev > 0 { return syncRev }
        return nil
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

public struct SyncPullResponse: Codable, Equatable, Sendable {
    public let cursor: Int64
    public let epoch: String?
    public let reset: Bool
    public let todos: [TodoItem]
    public let notes: [CachedNote]
    public let documents: [TonaDocument]
    public let chats: [ChatMeta]

    enum CodingKeys: String, CodingKey {
        case cursor, epoch, reset, todos, notes, documents, chats
        case workspaceEpoch = "workspace_epoch"
    }

    public init(
        cursor: Int64,
        epoch: String? = nil,
        reset: Bool = false,
        todos: [TodoItem] = [],
        notes: [CachedNote] = [],
        documents: [TonaDocument] = [],
        chats: [ChatMeta] = []
    ) {
        self.cursor = cursor
        self.epoch = epoch
        self.reset = reset
        self.todos = todos
        self.notes = notes
        self.documents = documents
        self.chats = chats
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.cursor = try container.decodeIfPresent(Int64.self, forKey: .cursor) ?? 0
        let directEpoch = try container.decodeIfPresent(String.self, forKey: .epoch)
        let fallbackEpoch = try container.decodeIfPresent(String.self, forKey: .workspaceEpoch)
        self.epoch = (directEpoch?.isEmpty == false) ? directEpoch : ((fallbackEpoch?.isEmpty == false) ? fallbackEpoch : nil)
        self.reset = try container.decodeIfPresent(Bool.self, forKey: .reset) ?? false
        self.todos = try container.decodeIfPresent([TodoItem].self, forKey: .todos) ?? []
        self.notes = try container.decodeIfPresent([CachedNote].self, forKey: .notes) ?? []
        self.documents = try container.decodeIfPresent([TonaDocument].self, forKey: .documents) ?? []
        self.chats = try container.decodeIfPresent([ChatMeta].self, forKey: .chats) ?? []
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(cursor, forKey: .cursor)
        try container.encodeIfPresent(epoch, forKey: .epoch)
        if reset {
            try container.encode(reset, forKey: .reset)
        }
        try container.encode(todos, forKey: .todos)
        try container.encode(notes, forKey: .notes)
        try container.encode(documents, forKey: .documents)
        try container.encode(chats, forKey: .chats)
    }
}
