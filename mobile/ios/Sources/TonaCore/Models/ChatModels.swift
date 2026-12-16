// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public struct ChatMeta: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public var title: String
    public let created: Date
    public var updated: Date
    public var deleted: Bool?
    public var scope: String?

    enum CodingKeys: String, CodingKey {
        case id, title, created, updated, deleted, scope
        case updatedAt = "updated_at"
    }

    public init(
        id: String,
        title: String,
        created: Date = Date(),
        updated: Date = Date(),
        deleted: Bool? = nil,
        scope: String? = nil
    ) {
        self.id = id
        self.title = title
        self.created = created
        self.updated = updated
        self.deleted = deleted
        self.scope = scope
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decode(String.self, forKey: .id)
        self.title = try container.decodeIfPresent(String.self, forKey: .title) ?? ""
        let decodedUpdated = (try? container.decodeIfPresent(Date.self, forKey: .updated))
            ?? (try? container.decodeIfPresent(Date.self, forKey: .updatedAt))
            ?? Date()
        self.updated = decodedUpdated
        self.created = (try? container.decodeIfPresent(Date.self, forKey: .created)) ?? decodedUpdated
        self.deleted = try container.decodeIfPresent(Bool.self, forKey: .deleted)
        self.scope = try container.decodeIfPresent(String.self, forKey: .scope)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(title, forKey: .title)
        try container.encode(created, forKey: .created)
        try container.encode(updated, forKey: .updated)
        try container.encodeIfPresent(deleted, forKey: .deleted)
        try container.encodeIfPresent(scope, forKey: .scope)
    }

    public var isDeleted: Bool {
        deleted == true
    }

    public var isLocalScope: Bool {
        scope?.lowercased() == "local"
    }
}

public struct ChatAttachment: Codable, Equatable, Hashable, Sendable {
    public let name: String
    public let kind: String
    public let mime: String
    public let size: Int?
    public let sourceID: String?
    public let scope: String?

    enum CodingKeys: String, CodingKey {
        case name, kind, mime, size, scope
        case sourceID = "source_id"
    }

    public init(
        name: String,
        kind: String,
        mime: String,
        size: Int? = nil,
        sourceID: String? = nil,
        scope: String? = nil
    ) {
        self.name = name
        self.kind = kind
        self.mime = mime
        self.size = size
        self.sourceID = sourceID
        self.scope = scope
    }

    public var isLocalScope: Bool {
        scope?.lowercased() == "local"
    }
}

public struct Citation: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let kind: String
    public let id: String
    public let title: String
    public let page: Int?
    public let scope: String?

    public init(kind: String, id: String, title: String, page: Int? = nil, scope: String? = nil) {
        self.kind = kind
        self.id = id
        self.title = title
        self.page = page
        self.scope = scope
    }

    public var isLocalScope: Bool {
        scope?.lowercased() == "local"
    }

    public var displayLabel: String {
        localizedDisplayLabel(language: L10n.systemDefault())
    }

    public func localizedDisplayLabel(language: AppLanguage) -> String {
        if let page, page > 0 {
            return L10n.t("chat.citationPage", language: language, args: [
                "title": title,
                "page": String(page),
            ])
        }
        return title
    }
}

public struct WebSource: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { sourceID ?? url }
    public let sourceID: String?
    public let title: String
    public let url: String
    public let host: String
    public let kind: String

    enum CodingKeys: String, CodingKey {
        case title, url, host, kind
        case sourceID = "id"
    }

    public init(sourceID: String? = nil, title: String, url: String, host: String, kind: String) {
        self.sourceID = sourceID
        self.title = title
        self.url = url
        self.host = host
        self.kind = kind
    }
}

public struct RanAction: Codable, Equatable, Hashable, Sendable {
    public let text: String
    public let failed: Bool?
    public let autoApproved: Bool?

    enum CodingKeys: String, CodingKey {
        case text, failed
        case autoApproved = "auto_approved"
    }

    public init(text: String, failed: Bool? = nil, autoApproved: Bool? = nil) {
        self.text = text
        self.failed = failed
        self.autoApproved = autoApproved
    }
}

public struct ChatMessage: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String
    public let role: String
    public var content: String
    public var reasoning: String?
    public var attachments: [ChatAttachment]?
    public var ran: [RanAction]?
    public var sources: [WebSource]?
    public var citations: [Citation]?
    public var time: Date
    public var stopped: Bool?
    public var scope: String?

    enum CodingKeys: String, CodingKey {
        case id, role, content, reasoning, attachments, ran, sources, citations, time, stopped, scope
    }

    public init(
        id: String = UUID().uuidString,
        role: String,
        content: String,
        attachments: [ChatAttachment]? = nil,
        citations: [Citation]? = nil,
        time: Date = Date(),
        scope: String? = nil
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.reasoning = nil
        self.attachments = attachments
        self.ran = nil
        self.sources = nil
        self.citations = citations
        self.time = time
        self.stopped = nil
        self.scope = scope
    }

    public var isLocalScope: Bool {
        scope?.lowercased() == "local"
    }

    public func filteringLocalScope() -> ChatMessage {
        var copy = self
        if let attachments = copy.attachments {
            let shared = attachments.filter { !$0.isLocalScope }
            copy.attachments = shared.isEmpty ? nil : shared
        }
        if let citations = copy.citations {
            let shared = citations.filter { !$0.isLocalScope }
            copy.citations = shared.isEmpty ? nil : shared
        }
        return copy
    }

    /// Deterministic FNV-1a 64-bit fallback ID stable across process launches when server JSON omits `id`.
    public static func stableFallbackID(role: String, time: Date, content: String) -> String {
        let millis = Int64((time.timeIntervalSince1970 * 1000.0).rounded())
        var hash: UInt64 = 14_695_981_039_346_656_037
        let prime: UInt64 = 1_099_511_628_211
        for byte in role.utf8 {
            hash ^= UInt64(byte)
            hash &*= prime
        }
        hash ^= 0x1F
        hash &*= prime
        for byte in content.utf8 {
            hash ^= UInt64(byte)
            hash &*= prime
        }
        return "\(role)-\(millis)-\(String(hash, radix: 16))"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let decodedRole = try container.decode(String.self, forKey: .role)
        let decodedContent = try container.decodeIfPresent(String.self, forKey: .content) ?? ""
        let decodedTime = try container.decodeIfPresent(Date.self, forKey: .time) ?? Date()
        if let decodedID = try container.decodeIfPresent(String.self, forKey: .id), !decodedID.isEmpty {
            self.id = decodedID
        } else {
            self.id = Self.stableFallbackID(role: decodedRole, time: decodedTime, content: decodedContent)
        }
        self.role = decodedRole
        self.content = decodedContent
        self.reasoning = try container.decodeIfPresent(String.self, forKey: .reasoning)
        self.attachments = try container.decodeIfPresent([ChatAttachment].self, forKey: .attachments)
        self.ran = try container.decodeIfPresent([RanAction].self, forKey: .ran)
        self.sources = try container.decodeIfPresent([WebSource].self, forKey: .sources)
        self.citations = try container.decodeIfPresent([Citation].self, forKey: .citations)
        self.time = decodedTime
        self.stopped = try container.decodeIfPresent(Bool.self, forKey: .stopped)
        self.scope = try container.decodeIfPresent(String.self, forKey: .scope)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(role, forKey: .role)
        try container.encode(content, forKey: .content)
        try container.encodeIfPresent(reasoning, forKey: .reasoning)
        try container.encodeIfPresent(attachments, forKey: .attachments)
        try container.encodeIfPresent(ran, forKey: .ran)
        try container.encodeIfPresent(sources, forKey: .sources)
        try container.encodeIfPresent(citations, forKey: .citations)
        try container.encode(time, forKey: .time)
        try container.encodeIfPresent(stopped, forKey: .stopped)
        try container.encodeIfPresent(scope, forKey: .scope)
    }
}

public struct ChatDetail: Codable, Equatable, Sendable {
    public let id: String
    public var title: String
    public let created: Date
    public var updated: Date
    public var messages: [ChatMessage]
    public var scope: String?

    public init(
        id: String,
        title: String,
        created: Date = Date(),
        updated: Date = Date(),
        messages: [ChatMessage] = [],
        scope: String? = nil
    ) {
        self.id = id
        self.title = title
        self.created = created
        self.updated = updated
        self.messages = messages
        self.scope = scope
    }

    public var isAllLocalMessages: Bool {
        !messages.isEmpty && !messages.contains(where: { !$0.isLocalScope && $0.role != "compact" })
    }

    public var isLocalScope: Bool {
        scope?.lowercased() == "local" || isAllLocalMessages
    }

    private static let maxDerivedTitleScalars = 60
    private static let maxCleanTitleScalars = 120

    private static func isTitleSplitScalar(_ scalar: Unicode.Scalar) -> Bool {
        if scalar.properties.isWhitespace { return true }
        let category = scalar.properties.generalCategory
        return category == .control || category == .format
    }

    /// Mirrors Go `chats.TitleFrom`: collapses whitespace/control/format scalars and cuts at a word before 60 scalars.
    public static func derivedTitle(from text: String) -> String {
        var words: [[Unicode.Scalar]] = []
        var current: [Unicode.Scalar] = []
        for scalar in text.unicodeScalars {
            if isTitleSplitScalar(scalar) {
                if !current.isEmpty {
                    words.append(current)
                    current.removeAll(keepingCapacity: true)
                }
            } else {
                current.append(scalar)
            }
        }
        if !current.isEmpty {
            words.append(current)
        }
        var out: [Unicode.Scalar] = []
        for word in words {
            if !out.isEmpty && out.count + 1 + word.count > maxDerivedTitleScalars {
                break
            }
            if !out.isEmpty {
                out.append(" ")
            }
            out.append(contentsOf: word)
        }
        if out.count > maxDerivedTitleScalars {
            out = Array(out.prefix(maxDerivedTitleScalars))
        }
        return String(String.UnicodeScalarView(out))
    }

    /// Mirrors Go `chats.CleanTitle`: trims whitespace and rejects empty, overlong, or control/format titles.
    public static func cleanTitle(_ raw: String) -> String? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.unicodeScalars.count <= maxCleanTitleScalars else {
            return nil
        }
        for scalar in trimmed.unicodeScalars {
            let category = scalar.properties.generalCategory
            if category == .control || category == .format {
                return nil
            }
        }
        return trimmed
    }

    /// Returns a title accepted by Go `chats.Create` (`CleanTitle` or `""` for server default).
    public static func sanitizedCreateTitle(_ raw: String) -> String {
        cleanTitle(raw) ?? derivedTitle(from: raw)
    }

    /// Mirrors Go `chats.Chat.SafeTitle`: redacts the title when it was auto-derived from a local-only first message.
    public var safeTitle: String {
        guard let first = messages.first, first.isLocalScope else {
            return title
        }
        let auto = Self.derivedTitle(from: first.content)
        if title == auto {
            return ""
        }
        if let cleaned = Self.cleanTitle(auto), title == cleaned {
            return ""
        }
        return title
    }

    public func filteringLocalScope() -> ChatDetail {
        var copy = self
        if isLocalScope {
            copy.scope = "local"
            copy.title = ""
            copy.messages = []
            return copy
        }
        copy.title = safeTitle
        // Mirrors Go filterChatForPairedDevice: a compact summary written after local
        // content may paraphrase it, so it is dropped once any local message or
        // attachment was seen.
        var seenLocal = false
        var visible: [ChatMessage] = []
        for message in messages {
            if message.isLocalScope {
                seenLocal = true
                continue
            }
            if message.role == "compact" && seenLocal {
                continue
            }
            if message.attachments?.contains(where: { $0.isLocalScope }) == true {
                seenLocal = true
            }
            visible.append(message.filteringLocalScope())
        }
        copy.messages = visible
        return copy
    }

    public var meta: ChatMeta {
        ChatMeta(id: id, title: title, created: created, updated: updated, scope: scope)
    }
}

public enum ChatStreamEvent: Equatable, Sendable {
    case start(ChatMeta)
    case delta(text: String, reasoning: String)
    case done(ChatMessage)
    case contextTooLong(message: String, lookbackEnabled: Bool)
    /// The server marked the message being streamed as local scope; the client discards it.
    case droppedLocalScope
    case error(code: String, message: String)
}

public enum ChatSelectionPolicy: Sendable {
    /// Preserves the active chat across reconnects/refreshes when it is still present or actively
    /// streaming; falls back to the first chat only when unselected or deleted.
    public static func resolveActiveChatID(
        currentActiveID: String?,
        refreshedChats: [ChatMeta],
        isStreaming: Bool
    ) -> String? {
        if let currentActiveID {
            if isStreaming || refreshedChats.contains(where: { $0.id == currentActiveID }) {
                return currentActiveID
            }
        }
        return refreshedChats.first?.id
    }

    public static func sanitizedStreamMessage(_ message: ChatMessage) -> ChatMessage? {
        guard !message.isLocalScope else { return nil }
        return message.filteringLocalScope()
    }

    /// Returns true when a non-streaming active chat should be evicted after a background sync
    /// because it is absent from both the synced chat list and cached detail store.
    public static func shouldEvictActiveChatAfterSync(
        activeChatID: String?,
        cachedChats: [ChatMeta],
        hasCachedDetail: Bool,
        isStreaming: Bool
    ) -> Bool {
        guard let activeChatID, !isStreaming else { return false }
        if cachedChats.contains(where: { $0.id == activeChatID }) {
            return false
        }
        return !hasCachedDetail
    }

    /// Returns true when a non-streaming active chat still appears in the synced list
    /// but its cached detail/widgets were invalidated by a sync delta and must be refreshed.
    public static func shouldRefreshInvalidatedActiveChatAfterSync(
        activeChatID: String?,
        cachedChats: [ChatMeta],
        hasCachedDetail: Bool,
        isStreaming: Bool
    ) -> Bool {
        guard let activeChatID, !isStreaming else { return false }
        return cachedChats.contains(where: { $0.id == activeChatID }) && !hasCachedDetail
    }

    /// Upserts a hydrated chat's metadata into the chat list, preserving recency order when inserting.
    public static func upsertChatMeta(_ meta: ChatMeta, into chats: [ChatMeta]) -> [ChatMeta] {
        guard !meta.isDeleted, !meta.isLocalScope else {
            return chats.filter { $0.id != meta.id }
        }
        var updated = chats
        if let idx = updated.firstIndex(where: { $0.id == meta.id }) {
            updated[idx] = meta
        } else {
            let insertIdx = updated.firstIndex(where: { meta.updated > $0.updated }) ?? updated.endIndex
            updated.insert(meta, at: insertIdx)
        }
        return updated
    }
}
