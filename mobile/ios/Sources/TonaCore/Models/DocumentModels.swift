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

    enum CodingKeys: String, CodingKey {
        case id, state, title, sender, folder, summary, amount, currency, deadline
        case origName = "orig_name"
        case docType = "doc_type"
        case docDate = "doc_date"
        case pageCount = "page_count"
        case hasPreview = "has_preview"
        case fileExt = "file_ext"
        case lineItems = "line_items"
    }

    public init(
        id: String,
        origName: String,
        title: String,
        folder: String,
        docDate: String,
        amount: String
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
        if amount.isEmpty { return "-" }
        if amount.contains("\u{20AC}") || amount.contains("$") {
            return amount
        }
        if currency.uppercased() == "EUR" { return "\u{20AC}\(amount)" }
        if currency.uppercased() == "USD" { return "$\(amount)" }
        return currency.isEmpty ? amount : "\(amount) \(currency)"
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
