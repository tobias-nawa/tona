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

public struct TonaDocument: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let state: String
    public let origName: String
    public let title: String
    public let sender: String
    public let docType: String
    public let folder: String
    public var summary: String?
    public let docDate: String
    public let amount: String
    public let currency: String
    public var deadline: String?
    public var pageCount: Int?
    public var hasPreview: Bool?
    public var fileExt: String?
    public var lineItems: [DocumentLineItem]?
    public var deleted: Bool?

    enum CodingKeys: String, CodingKey {
        case id, state, title, sender, folder, summary, amount, currency, deadline, deleted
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
        self.state = try container.decodeIfPresent(String.self, forKey: .state) ?? "filed"
        let decodedTitle = try container.decodeIfPresent(String.self, forKey: .title) ?? ""
        self.title = decodedTitle
        self.origName = try container.decodeIfPresent(String.self, forKey: .origName) ?? decodedTitle
        self.sender = try container.decodeIfPresent(String.self, forKey: .sender) ?? ""
        self.docType = try container.decodeIfPresent(String.self, forKey: .docType) ?? "document"
        self.folder = try container.decodeIfPresent(String.self, forKey: .folder) ?? ""
        self.summary = try container.decodeIfPresent(String.self, forKey: .summary)
        let rawDocDate = try container.decodeIfPresent(String.self, forKey: .docDate)
        let rawUpdated = try container.decodeIfPresent(String.self, forKey: .updatedAt)
        self.docDate = rawDocDate ?? rawUpdated ?? ""
        self.amount = try container.decodeIfPresent(String.self, forKey: .amount) ?? ""
        self.currency = try container.decodeIfPresent(String.self, forKey: .currency) ?? "EUR"
        self.deadline = try container.decodeIfPresent(String.self, forKey: .deadline)
        self.pageCount = try container.decodeIfPresent(Int.self, forKey: .pageCount)
        self.hasPreview = try container.decodeIfPresent(Bool.self, forKey: .hasPreview)
        self.fileExt = try container.decodeIfPresent(String.self, forKey: .fileExt)
        self.lineItems = try container.decodeIfPresent([DocumentLineItem].self, forKey: .lineItems)
        self.deleted = try container.decodeIfPresent(Bool.self, forKey: .deleted)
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
        try container.encode(amount, forKey: .amount)
        try container.encode(currency, forKey: .currency)
        try container.encodeIfPresent(deadline, forKey: .deadline)
        try container.encodeIfPresent(pageCount, forKey: .pageCount)
        try container.encodeIfPresent(hasPreview, forKey: .hasPreview)
        try container.encodeIfPresent(fileExt, forKey: .fileExt)
        try container.encodeIfPresent(lineItems, forKey: .lineItems)
        try container.encodeIfPresent(deleted, forKey: .deleted)
    }

    public init(
        id: String,
        origName: String,
        title: String,
        folder: String,
        docDate: String,
        amount: String,
        deleted: Bool? = nil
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
        self.amount = amount
        self.currency = "EUR"
        self.deadline = nil
        self.pageCount = 1
        self.hasPreview = true
        self.fileExt = "pdf"
        self.lineItems = nil
        self.deleted = deleted
    }

    public var isDeleted: Bool {
        deleted == true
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
