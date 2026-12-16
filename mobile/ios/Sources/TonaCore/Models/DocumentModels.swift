// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public struct DocumentLineItem: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { "\(lineNo)-\(service)-\(amount)" }
    public let lineNo: Int
    public let service: String
    public let region: String?
    public let amount: Double
    public let currency: String
    public let page: Int?
    public let displayAmount: String?

    enum CodingKeys: String, CodingKey {
        case service, region, amount, currency, page
        case lineNo = "line_no"
        case displayAmount = "display_amount"
    }

    public init(
        lineNo: Int,
        service: String,
        amount: Double,
        currency: String = "EUR",
        displayAmount: String? = nil
    ) {
        self.lineNo = lineNo
        self.service = service
        self.region = nil
        self.amount = amount
        self.currency = currency
        self.page = 1
        self.displayAmount = displayAmount
    }

    public var formattedAmount: String {
        if let displayAmount, !displayAmount.isEmpty {
            return displayAmount
        }
        let symbol = currency.uppercased() == "EUR" ? "\u{20AC}" : (currency.uppercased() == "USD" ? "$" : "\(currency) ")
        return String(format: "%@%.2f", symbol, amount)
    }
}

public struct DocumentFieldValue: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { "\(key)-\(value)" }
    public let key: String
    public let kind: String?
    public let value: String
    public let rawValue: String?
    public let currency: String?

    enum CodingKeys: String, CodingKey {
        case key, kind, value, currency
        case rawValue = "raw_value"
    }

    public init(key: String, value: String, kind: String? = nil, rawValue: String? = nil, currency: String? = nil) {
        self.key = key
        self.kind = kind
        self.value = value
        self.rawValue = rawValue
        self.currency = currency
    }
}

public struct TonaDocument: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public var state: String
    public let origName: String
    public var title: String
    public let sender: String
    public var docType: String
    public var folder: String
    public var summary: String?
    public var docDate: String
    public var updatedAt: String?
    public let amount: String
    public let currency: String
    public var deadline: String?
    public var pageCount: Int?
    public var hasPreview: Bool?
    public var fileExt: String?
    public var lineItems: [DocumentLineItem]?
    public var fields: [DocumentFieldValue]?
    public var tags: [String]?
    public var deleted: Bool?
    public var scope: String?

    enum CodingKeys: String, CodingKey {
        case id, state, title, sender, folder, summary, amount, currency, deadline, fields, tags, deleted, scope
        case origName = "orig_name"
        case docType = "doc_type"
        case docDate = "doc_date"
        case updatedAt = "updated_at"
        case pageCount = "page_count"
        case hasPreview = "has_preview"
        case fileExt = "file_ext"
        case lineItems = "line_items"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decode(String.self, forKey: .id)
        self.state = try container.decodeIfPresent(String.self, forKey: .state) ?? ""
        let decodedTitle = try container.decodeIfPresent(String.self, forKey: .title) ?? ""
        self.title = decodedTitle
        self.origName = try container.decodeIfPresent(String.self, forKey: .origName) ?? decodedTitle
        self.sender = try container.decodeIfPresent(String.self, forKey: .sender) ?? ""
        self.docType = try container.decodeIfPresent(String.self, forKey: .docType) ?? ""
        self.folder = try container.decodeIfPresent(String.self, forKey: .folder) ?? ""
        self.summary = try container.decodeIfPresent(String.self, forKey: .summary)
        let rawDocDate = try container.decodeIfPresent(String.self, forKey: .docDate)
        let rawUpdated = try container.decodeIfPresent(String.self, forKey: .updatedAt)
        self.updatedAt = rawUpdated
        self.docDate = rawDocDate ?? rawUpdated ?? ""
        self.amount = try container.decodeIfPresent(String.self, forKey: .amount) ?? ""
        self.currency = try container.decodeIfPresent(String.self, forKey: .currency) ?? "EUR"
        self.deadline = try container.decodeIfPresent(String.self, forKey: .deadline)
        self.pageCount = try container.decodeIfPresent(Int.self, forKey: .pageCount)
        self.hasPreview = try container.decodeIfPresent(Bool.self, forKey: .hasPreview)
        self.fileExt = try container.decodeIfPresent(String.self, forKey: .fileExt)
        self.lineItems = try container.decodeIfPresent([DocumentLineItem].self, forKey: .lineItems)
        self.fields = try container.decodeIfPresent([DocumentFieldValue].self, forKey: .fields)
        self.tags = try container.decodeIfPresent([String].self, forKey: .tags)
        self.deleted = try container.decodeIfPresent(Bool.self, forKey: .deleted)
        self.scope = try container.decodeIfPresent(String.self, forKey: .scope)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(state, forKey: .state)
        try container.encode(origName, forKey: .origName)
        try container.encode(title, forKey: .title)
        try container.encode(sender, forKey: .sender)
        try container.encode(docType, forKey: .docType)
        try container.encode(folder, forKey: .folder)
        try container.encodeIfPresent(summary, forKey: .summary)
        try container.encode(docDate, forKey: .docDate)
        try container.encodeIfPresent(updatedAt, forKey: .updatedAt)
        try container.encode(amount, forKey: .amount)
        try container.encode(currency, forKey: .currency)
        try container.encodeIfPresent(deadline, forKey: .deadline)
        try container.encodeIfPresent(pageCount, forKey: .pageCount)
        try container.encodeIfPresent(hasPreview, forKey: .hasPreview)
        try container.encodeIfPresent(fileExt, forKey: .fileExt)
        try container.encodeIfPresent(lineItems, forKey: .lineItems)
        try container.encodeIfPresent(fields, forKey: .fields)
        try container.encodeIfPresent(tags, forKey: .tags)
        try container.encodeIfPresent(deleted, forKey: .deleted)
        try container.encodeIfPresent(scope, forKey: .scope)
    }

    public init(
        id: String,
        origName: String,
        title: String,
        folder: String,
        docDate: String,
        amount: String,
        deleted: Bool? = nil,
        scope: String? = nil
    ) {
        self.id = id
        self.state = "filed"
        self.origName = origName
        self.title = title
        self.sender = ""
        self.docType = "invoice"
        self.folder = folder
        self.summary = nil
        self.docDate = docDate
        self.updatedAt = nil
        self.amount = amount
        self.currency = "EUR"
        self.deadline = nil
        self.pageCount = 1
        self.hasPreview = true
        self.fileExt = "pdf"
        self.lineItems = nil
        self.fields = nil
        self.tags = nil
        self.deleted = deleted
        self.scope = scope
    }

    public var isDeleted: Bool {
        deleted == true
    }

    public var isLocalScope: Bool {
        scope?.lowercased() == "local"
    }

    public func mergingSyncDelta(_ incoming: TonaDocument) -> TonaDocument {
        var copy = self
        if !incoming.title.isEmpty { copy.title = incoming.title }
        if !incoming.docType.isEmpty { copy.docType = incoming.docType }
        if !incoming.folder.isEmpty { copy.folder = incoming.folder }
        if !incoming.state.isEmpty { copy.state = incoming.state }
        if let incomingUpdated = incoming.updatedAt, !incomingUpdated.isEmpty {
            copy.updatedAt = incomingUpdated
        }
        if copy.docDate.isEmpty && !incoming.docDate.isEmpty {
            copy.docDate = incoming.docDate
        }
        if let summary = incoming.summary, !summary.isEmpty {
            copy.summary = summary
        }
        if let lineItems = incoming.lineItems {
            copy.lineItems = lineItems
        }
        if let fields = incoming.fields {
            copy.fields = fields
        }
        if let tags = incoming.tags {
            copy.tags = tags
        }
        if let scope = incoming.scope {
            copy.scope = scope
        }
        copy.deleted = incoming.deleted
        return copy
    }

    public func preservingDetails(from existing: TonaDocument) -> TonaDocument {
        var copy = self
        if copy.lineItems == nil { copy.lineItems = existing.lineItems }
        if copy.fields == nil { copy.fields = existing.fields }
        if copy.tags == nil { copy.tags = existing.tags }
        if copy.summary == nil || copy.summary?.isEmpty == true { copy.summary = existing.summary }
        if copy.updatedAt == nil { copy.updatedAt = existing.updatedAt }
        if copy.scope == nil { copy.scope = existing.scope }
        return copy
    }

    public func withDetails(
        summary: String?,
        pageCount: Int = 1,
        lineItems: [DocumentLineItem] = []
    ) -> TonaDocument {
        var copy = self
        copy.summary = summary
        copy.pageCount = pageCount
        copy.lineItems = lineItems
        return copy
    }

    public var displayTitle: String {
        title.isEmpty ? origName : title
    }

    public var displayAmount: String {
        let trimmed = amount.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return "-" }
        if trimmed.contains("\u{20AC}") || trimmed.contains("$") {
            return trimmed
        }
        // Only prepend currency symbol for numeric amounts, not page counts like "12 pp".
        let isMonetary = trimmed.allSatisfy { $0.isNumber || $0 == "." || $0 == "," || $0 == "-" || $0 == "+" || $0 == " " }
        if !isMonetary { return trimmed }
        if currency.uppercased() == "EUR" { return "\u{20AC}\(trimmed)" }
        if currency.uppercased() == "USD" { return "$\(trimmed)" }
        return currency.isEmpty ? trimmed : "\(trimmed) \(currency)"
    }
}

public struct DocumentListResponse: Codable, Equatable, Sendable {
    public let documents: [TonaDocument]
    public let folders: [String]

    public var sharedDocuments: [TonaDocument] {
        documents.filter { !$0.isLocalScope }
    }

    public init(documents: [TonaDocument], folders: [String]) {
        self.documents = documents
        self.folders = folders
    }
}

public struct DocumentDetailResponse: Codable, Equatable, Sendable {
    public let document: TonaDocument

    public init(document: TonaDocument) {
        self.document = document
    }
}

public enum DocumentDetailHydrator: Sendable {
    public static func fetchDocument(
        id: String,
        isOnline: Bool,
        store: OfflineWorkspaceStore,
        client: TonaClientProtocol,
        expectedStoreGeneration: UInt64? = nil,
        shouldCommit: @Sendable () async -> Bool = { true }
    ) async -> TonaDocument? {
        let cached = await store.cachedDocument(id: id)
        if let cached, !isOnline || cached.lineItems != nil {
            return cached
        }
        guard isOnline else { return cached }
        return await refreshDocument(
            id: id,
            store: store,
            client: client,
            expectedStoreGeneration: expectedStoreGeneration,
            shouldCommit: shouldCommit
        )
    }

    public static func refreshDocument(
        id: String,
        store: OfflineWorkspaceStore,
        client: TonaClientProtocol,
        expectedStoreGeneration: UInt64? = nil,
        shouldCommit: @Sendable () async -> Bool = { true }
    ) async -> TonaDocument? {
        let syncGen = await store.syncMutationGeneration
        do {
            let remote = try await client.getDocument(id: id)
            guard await shouldCommit() else { return nil }
            let committed = (try? await store.cacheDocument(
                remote,
                expectedStoreGeneration: expectedStoreGeneration,
                expectedSyncMutationGeneration: syncGen
            )) ?? false
            if remote.isLocalScope {
                return nil
            }
            if committed {
                return await store.cachedDocument(id: id) ?? remote
            }
            return await store.cachedDocument(id: id)
        } catch let apiError as TonaAPIError where apiError.statusCode == 403 || apiError.statusCode == 404 {
            guard await shouldCommit() else { return nil }
            try? await store.evictDocument(id: id, expectedStoreGeneration: expectedStoreGeneration)
            return nil
        } catch {
            guard await shouldCommit() else { return nil }
            return await store.cachedDocument(id: id)
        }
    }
}
