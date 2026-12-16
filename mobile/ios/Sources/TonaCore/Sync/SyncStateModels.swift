// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public struct CachedNote: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { path }
    public let path: String
    public var name: String
    public var text: String
    public var syncRev: Int64
    public var contentRev: String
    public var updatedAt: Date
    public var updatedLabel: String?
    public var snippet: String?
    public var deletedAt: Date?
    public var bodyLoaded: Bool
    public var scope: String?

    public var isDeleted: Bool {
        deletedAt != nil
    }

    public var isLocalScope: Bool {
        scope?.lowercased() == "local" || NotePage.hasLocalFrontmatter(text)
    }

    public var rev: String {
        get {
            if !contentRev.isEmpty { return contentRev }
            return String(syncRev)
        }
        set {
            contentRev = newValue
            if let parsed = Int64(newValue), parsed > 0 {
                syncRev = parsed
            }
        }
    }

    enum CodingKeys: String, CodingKey {
        case path, name, text, rev, snippet, deleted, scope
        case syncRev = "sync_rev"
        case contentRev = "content_rev"
        case updatedAt = "updated_at"
        case updatedLabel = "updated_label"
        case deletedAt = "deleted_at"
        case bodyLoaded = "body_loaded"
    }

    public init(
        path: String,
        name: String,
        text: String,
        rev: String = "1",
        syncRev: Int64? = nil,
        contentRev: String? = nil,
        updatedAt: Date = Date(),
        updatedLabel: String? = nil,
        snippet: String? = nil,
        deletedAt: Date? = nil,
        bodyLoaded: Bool? = nil,
        scope: String? = nil
    ) {
        self.path = path
        self.name = name
        self.text = text
        self.contentRev = contentRev ?? rev
        if let syncRev {
            self.syncRev = syncRev
        } else if let parsed = Int64(rev), parsed > 0 {
            self.syncRev = parsed
        } else {
            self.syncRev = 0
        }
        self.updatedAt = updatedAt
        self.updatedLabel = updatedLabel
        self.snippet = snippet
        self.deletedAt = deletedAt
        self.bodyLoaded = bodyLoaded ?? !text.isEmpty
        self.scope = scope
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.path = try container.decode(String.self, forKey: .path)
        self.name = try container.decodeIfPresent(String.self, forKey: .name)
            ?? (self.path.split(separator: "/").last.map(String.init) ?? self.path)
        let decodedScope = try container.decodeIfPresent(String.self, forKey: .scope)
        let decodedText = try container.decodeIfPresent(String.self, forKey: .text) ?? ""
        let isLocal = decodedScope?.lowercased() == "local" || NotePage.hasLocalFrontmatter(decodedText)
        self.scope = isLocal ? "local" : decodedScope
        self.text = isLocal ? "" : decodedText

        let explicitSyncRev = try? container.decodeIfPresent(Int64.self, forKey: .syncRev)
        let explicitContentRev = try? container.decodeIfPresent(String.self, forKey: .contentRev)
        let intRev = try? container.decodeIfPresent(Int64.self, forKey: .rev)
        let strRev = try? container.decodeIfPresent(String.self, forKey: .rev)

        self.syncRev = explicitSyncRev ?? intRev ?? strRev.flatMap(Int64.init) ?? 0
        if let explicitContentRev, !explicitContentRev.isEmpty {
            self.contentRev = explicitContentRev
        } else if let strRev, !strRev.isEmpty {
            self.contentRev = strRev
        } else {
            self.contentRev = ""
        }

        self.updatedAt = (try? container.decodeIfPresent(Date.self, forKey: .updatedAt)) ?? Date()
        self.updatedLabel = try container.decodeIfPresent(String.self, forKey: .updatedLabel)
        self.snippet = isLocal ? nil : (try container.decodeIfPresent(String.self, forKey: .snippet))
        let deletedFlag = (try container.decodeIfPresent(Bool.self, forKey: .deleted) ?? false) || isLocal
        if let explicitDeleted = TonaJSONCoding.decodeTombstoneDate(from: container, forKey: .deletedAt) {
            self.deletedAt = explicitDeleted
        } else if deletedFlag {
            self.deletedAt = self.updatedAt
        } else {
            self.deletedAt = nil
        }
        self.bodyLoaded = isLocal ? false : (try container.decodeIfPresent(Bool.self, forKey: .bodyLoaded) ?? !self.text.isEmpty)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(path, forKey: .path)
        try container.encode(name, forKey: .name)
        try container.encode(text, forKey: .text)
        try container.encode(rev, forKey: .rev)
        try container.encode(syncRev, forKey: .syncRev)
        try container.encode(contentRev, forKey: .contentRev)
        try container.encode(updatedAt, forKey: .updatedAt)
        try container.encodeIfPresent(updatedLabel, forKey: .updatedLabel)
        try container.encodeIfPresent(snippet, forKey: .snippet)
        try container.encodeIfPresent(deletedAt, forKey: .deletedAt)
        try container.encode(bodyLoaded, forKey: .bodyLoaded)
        try container.encodeIfPresent(scope, forKey: .scope)
    }

    public var asNotePage: NotePage {
        NotePage(
            path: path,
            name: name,
            text: text,
            rev: rev,
            syncRev: syncRev > 0 ? syncRev : nil
        )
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

public struct RejectedSyncOp: Codable, Equatable, Identifiable, Sendable {
    public var id: String { opID }
    public let opID: String
    public let kind: SyncOpKind
    public let entityID: String
    public let reason: String
    public let rejectedAt: Date
    /// Text of a rejected `note.save`, kept so the user's edit is never lost with the rejection.
    public let draftText: String?

    public init(
        opID: String,
        kind: SyncOpKind,
        entityID: String,
        reason: String,
        rejectedAt: Date = Date(),
        draftText: String? = nil
    ) {
        self.opID = opID
        self.kind = kind
        self.entityID = entityID
        self.reason = reason
        self.rejectedAt = rejectedAt
        self.draftText = draftText
    }
}

public struct RejectedUpload: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let filename: String
    public let reason: String
    public let rejectedAt: Date

    public init(
        id: String,
        filename: String,
        reason: String,
        rejectedAt: Date = Date()
    ) {
        self.id = id
        self.filename = filename
        self.reason = reason
        self.rejectedAt = rejectedAt
    }
}

public enum QueuedUploadDisposition: Equatable, Sendable {
    case pending
    case rejected(String?)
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
    public let rejectedOpsCount: Int
    public let lastRejectedMessage: String?
    public let rejectedUploadsCount: Int
    public let lastRejectedUploadMessage: String?
    public let lastSyncDate: Date?
    public let syncState: SyncStatusState
    public let conflictNotices: [NoteConflictNotice]
    public let pendingNotePaths: Set<String>
    public let pullGeneration: UInt64

    public init(
        isOnline: Bool = true,
        pendingCount: Int = 0,
        pendingOpsCount: Int = 0,
        pendingUploadsCount: Int = 0,
        rejectedOpsCount: Int = 0,
        lastRejectedMessage: String? = nil,
        rejectedUploadsCount: Int = 0,
        lastRejectedUploadMessage: String? = nil,
        lastSyncDate: Date? = nil,
        syncState: SyncStatusState = .synced,
        conflictNotices: [NoteConflictNotice] = [],
        pendingNotePaths: Set<String> = [],
        pullGeneration: UInt64 = 0
    ) {
        self.isOnline = isOnline
        self.pendingCount = pendingCount
        self.pendingOpsCount = pendingOpsCount
        self.pendingUploadsCount = pendingUploadsCount
        self.rejectedOpsCount = rejectedOpsCount
        self.lastRejectedMessage = lastRejectedMessage
        self.rejectedUploadsCount = rejectedUploadsCount
        self.lastRejectedUploadMessage = lastRejectedUploadMessage
        self.lastSyncDate = lastSyncDate
        self.syncState = syncState
        self.conflictNotices = conflictNotices
        self.pendingNotePaths = pendingNotePaths
        self.pullGeneration = pullGeneration
    }

    public static func shouldReloadWorkspace(from previous: SyncSnapshot, to current: SyncSnapshot) -> Bool {
        let pullChanged = current.pullGeneration != previous.pullGeneration
        let syncDateChanged = current.lastSyncDate != nil && current.lastSyncDate != previous.lastSyncDate
        let uploadsDrained = current.pendingUploadsCount < previous.pendingUploadsCount
        return pullChanged || syncDateChanged || uploadsDrained
    }
}

public protocol SyncTransportProtocol: Sendable {
    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse
    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse
    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument
    /// The queued upload's id is the key: it is created with the item and persisted with it, so every retry repeats it.
    func uploadPendingDocument(filename: String, data: Data, idempotencyKey: String) async throws -> TonaDocument
}

public extension SyncTransportProtocol {
    func uploadPendingDocument(filename: String, data: Data, idempotencyKey _: String) async throws -> TonaDocument {
        try await uploadPendingDocument(filename: filename, data: data)
    }

    func pullSyncDelta(since cursor: Int64) async throws -> SyncPullResponse {
        try await pullSyncDelta(since: cursor, epoch: nil)
    }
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
