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
    public var needsResetPull: Bool
    /// Outbox op IDs already handed to the transport. The response may have been lost after the server
    /// applied them, so these keep their `op_id` and are never coalesced into a newer edit.
    public var attemptedOpIDs: [String]

    enum CodingKeys: String, CodingKey {
        case clientID, syncCursor, syncEpoch, lastSyncDate, todos, notes
        case documents, chats, chatDetails, canvasWidgets, outbox
        case pendingUploads, conflictNotices, rejectedOps, rejectedUploads, needsResetPull
        case attemptedOpIDs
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
        rejectedUploads: [RejectedUpload] = [],
        needsResetPull: Bool = false,
        attemptedOpIDs: [String] = []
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
        self.needsResetPull = needsResetPull
        self.attemptedOpIDs = attemptedOpIDs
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
        self.needsResetPull = try container.decodeIfPresent(Bool.self, forKey: .needsResetPull) ?? false
        self.attemptedOpIDs = try container.decodeIfPresent([String].self, forKey: .attemptedOpIDs) ?? []
    }
}
