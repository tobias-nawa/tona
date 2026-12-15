// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public struct KeyPointItem: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { "\(text)-\(timeSeconds ?? -1)" }
    public let text: String
    public let timeSeconds: Int?
    public let label: String?
    public let value: String?

    enum CodingKeys: String, CodingKey {
        case text, label, value
        case timeSeconds = "t"
    }

    public init(text: String, timeSeconds: Int? = nil, label: String? = nil, value: String? = nil) {
        self.text = text
        self.timeSeconds = timeSeconds
        self.label = label
        self.value = value
    }
}

public struct CalcEntry: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { "\(expression)=\(result)" }
    public let expression: String
    public let result: String
    public let note: String?

    public init(expression: String, result: String, note: String? = nil) {
        self.expression = expression
        self.result = result
        self.note = note
    }
}

public struct ChartSpec: Codable, Equatable, Hashable, Sendable {
    public let kind: String
    public let title: String?
    public let unit: String?
    public let file: String?

    public init(kind: String, title: String? = nil, unit: String? = nil, file: String? = nil) {
        self.kind = kind
        self.title = title
        self.unit = unit
        self.file = file
    }

    public var isBar: Bool {
        kind.lowercased() != "line"
    }
}

public struct ChartSeries: Codable, Equatable, Hashable, Sendable {
    public let name: String
    public let color: String?
    public let values: [Double]

    public init(name: String, color: String? = nil, values: [Double]) {
        self.name = name
        self.color = color
        self.values = values
    }
}

public struct ComputedChart: Codable, Equatable, Hashable, Sendable {
    public let spec: ChartSpec
    public let categories: [String]
    public let series: [ChartSeries]
    public let rowCount: Int?
    public let totalRows: Int?

    enum CodingKeys: String, CodingKey {
        case spec, categories, series
        case rowCount = "row_count"
        case totalRows = "total_rows"
    }

    public init(
        spec: ChartSpec,
        categories: [String],
        series: [ChartSeries],
        rowCount: Int? = nil,
        totalRows: Int? = nil
    ) {
        self.spec = spec
        self.categories = categories
        self.series = series
        self.rowCount = rowCount
        self.totalRows = totalRows
    }
}

public struct CanvasContent: Codable, Equatable, Hashable, Sendable {
    public var text: String?
    public var columns: [String]?
    public var rows: [[String]]?
    public var chart: ComputedChart?
    public var points: [KeyPointItem]?
    public var expression: String?
    public var result: String?
    public var history: [CalcEntry]?
    public var caption: String?
    public var local: Bool?

    enum CodingKeys: String, CodingKey {
        case text, columns, rows, chart, points, expression, result, history, caption, local
    }

    public init(text: String? = nil, caption: String? = nil, local: Bool? = nil) {
        self.text = text
        self.caption = caption
        self.local = local
    }

    public static func chart(_ chart: ComputedChart) -> CanvasContent {
        var content = CanvasContent()
        content.chart = chart
        return content
    }

    public static func keyPoints(_ points: [KeyPointItem], caption: String? = nil) -> CanvasContent {
        var content = CanvasContent(caption: caption)
        content.points = points
        return content
    }

    public static func calculator(expression: String, result: String, history: [CalcEntry]) -> CanvasContent {
        var content = CanvasContent()
        content.expression = expression
        content.result = result
        content.history = history
        return content
    }
}

public struct CanvasWidget: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let type: String
    public var title: String
    public let by: String?
    public var content: CanvasContent
    public var rev: Int
    public let created: Date?
    public var updated: Date?
    public var scope: String?

    public init(
        id: String,
        type: String,
        title: String,
        content: CanvasContent,
        rev: Int = 1,
        by: String? = nil,
        scope: String? = nil
    ) {
        self.id = id
        self.type = type
        self.title = title
        self.by = by
        self.content = content
        self.rev = rev
        self.created = nil
        self.updated = nil
        self.scope = scope
    }

    public var isLocalScope: Bool {
        content.local == true || scope?.lowercased() == "local"
    }
}

public struct CalculatorUpdateRequest: Equatable, Sendable {
    public let chatID: String
    public let widgetID: String
    public let title: String
    public let expression: String
    public let result: String
    public let history: [CalcEntry]
    public var rev: Int

    public init(
        chatID: String,
        widgetID: String,
        title: String,
        expression: String,
        result: String,
        history: [CalcEntry]
    ) {
        self.chatID = chatID
        self.widgetID = widgetID
        self.title = title
        self.expression = expression
        self.result = result
        self.history = history
        self.rev = 1
    }

    public func withRevision(_ rev: Int) -> CalculatorUpdateRequest {
        var copy = self
        copy.rev = rev
        return copy
    }
}
