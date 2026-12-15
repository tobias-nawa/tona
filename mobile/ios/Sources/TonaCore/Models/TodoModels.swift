// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum TodoFilterView: String, CaseIterable, Identifiable, Sendable {
    case today
    case upcoming
    case lists

    public var id: String { rawValue }
}

public struct TodoSubtask: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { "\(text)-\(done)" }
    public var text: String
    public var done: Bool

    public init(text: String, done: Bool = false) {
        self.text = text
        self.done = done
    }
}

public struct TodoSource: Equatable, Hashable, Sendable {
    public let kind: String
    public let ref: String?
    public let label: String?

    public init(kind: String = "manual", ref: String? = nil, label: String? = nil) {
        self.kind = kind
        self.ref = ref
        self.label = label
    }
}

public struct TodoItem: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public var title: String
    public var dueDate: String?
    public var dueBucket: String
    public var dueLabel: String?
    public var listName: String?
    public var done: Bool
    public var subtasks: [TodoSubtask]
    public var sourceKind: String
    public var sourceRef: String?
    public var sourceLabel: String?
    public var excerpt: String?
    public var sortKey: String?
    public var fieldClocks: [String: String]?
    public var deletedAt: Date?
    public var syncRev: Int64?
    public var scope: String?

    enum CodingKeys: String, CodingKey {
        case id, title, done, subtasks, excerpt, scope
        case dueDate = "due_date"
        case dueBucket = "due_bucket"
        case dueLabel = "due_label"
        case listName = "list_name"
        case sourceKind = "source_kind"
        case sourceRef = "source_ref"
        case sourceLabel = "source_label"
        case sortKey = "sort_key"
        case fieldClocks = "field_clocks"
        case deletedAt = "deleted_at"
        case syncRev = "sync_rev"
    }

    public init(
        id: String,
        title: String,
        dueBucket: String = "today",
        dueLabel: String? = nil,
        listName: String? = nil,
        subtasks: [TodoSubtask] = [],
        sortKey: String? = nil,
        fieldClocks: [String: String]? = nil,
        deletedAt: Date? = nil,
        syncRev: Int64? = nil,
        scope: String? = nil
    ) {
        self.id = id
        self.title = title
        self.dueDate = nil
        self.dueBucket = dueBucket
        self.dueLabel = dueLabel
        self.listName = listName
        self.done = false
        self.subtasks = subtasks
        self.sourceKind = "manual"
        self.sourceRef = nil
        self.sourceLabel = nil
        self.excerpt = nil
        self.sortKey = sortKey
        self.fieldClocks = fieldClocks
        self.deletedAt = deletedAt
        self.syncRev = syncRev
        self.scope = scope
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decode(String.self, forKey: .id)
        self.title = try container.decodeIfPresent(String.self, forKey: .title) ?? ""
        self.dueDate = try container.decodeIfPresent(String.self, forKey: .dueDate)
        self.dueBucket = try container.decodeIfPresent(String.self, forKey: .dueBucket) ?? "today"
        self.dueLabel = try container.decodeIfPresent(String.self, forKey: .dueLabel)
        self.listName = try container.decodeIfPresent(String.self, forKey: .listName)
        self.done = try container.decodeIfPresent(Bool.self, forKey: .done) ?? false
        self.subtasks = try container.decodeIfPresent([TodoSubtask].self, forKey: .subtasks) ?? []
        self.sourceKind = try container.decodeIfPresent(String.self, forKey: .sourceKind) ?? "manual"
        self.sourceRef = try container.decodeIfPresent(String.self, forKey: .sourceRef)
        self.sourceLabel = try container.decodeIfPresent(String.self, forKey: .sourceLabel)
        self.excerpt = try container.decodeIfPresent(String.self, forKey: .excerpt)
        self.sortKey = try container.decodeIfPresent(String.self, forKey: .sortKey)
        if let stringClocks = try? container.decodeIfPresent([String: String].self, forKey: .fieldClocks) {
            self.fieldClocks = stringClocks
        } else if let intClocks = try? container.decodeIfPresent([String: Int64].self, forKey: .fieldClocks) {
            self.fieldClocks = intClocks.mapValues { String($0) }
        } else {
            self.fieldClocks = nil
        }
        if let rawDeleted = try? container.decodeIfPresent(String.self, forKey: .deletedAt),
           rawDeleted.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            self.deletedAt = nil
        } else {
            self.deletedAt = try? container.decodeIfPresent(Date.self, forKey: .deletedAt)
        }
        self.syncRev = try container.decodeIfPresent(Int64.self, forKey: .syncRev)
        self.scope = try container.decodeIfPresent(String.self, forKey: .scope)
    }

    public var isDeleted: Bool {
        deletedAt != nil
    }

    public var isLocalScope: Bool {
        scope?.lowercased() == "local"
    }

    public func withSource(_ source: TodoSource, dueDate: String? = nil) -> TodoItem {
        var copy = self
        copy.dueDate = dueDate
        copy.sourceKind = source.kind
        copy.sourceRef = source.ref
        copy.sourceLabel = source.label
        return copy
    }

    public var isDueTodayOrOverdue: Bool {
        dueBucket == "today" || dueBucket == "overdue"
    }

    public var effectiveDueText: String {
        if let label = dueLabel, !label.isEmpty { return label }
        if let date = dueDate, !date.isEmpty { return date }
        return dueBucket == "today" ? "Today" : ""
    }

    /// Reconciles an open todo editor state against an updated cached item after sync,
    /// preserving an unsaved in-progress title edit while adopting updated remote fields.
    public static func reconcileAfterSync(
        current: TodoItem,
        lastSavedTitle: String,
        cached: TodoItem?
    ) -> TodoSyncReconciliation? {
        guard let cached, !cached.isDeleted, !cached.isLocalScope else {
            return nil
        }
        var merged = cached
        let hasDirtyTitle = current.title != lastSavedTitle
        if hasDirtyTitle {
            merged.title = current.title
        }
        return TodoSyncReconciliation(
            item: merged,
            lastSavedTitle: hasDirtyTitle ? lastSavedTitle : cached.title
        )
    }
}

public struct TodoSyncReconciliation: Equatable, Sendable {
    public let item: TodoItem
    public let lastSavedTitle: String

    public init(item: TodoItem, lastSavedTitle: String) {
        self.item = item
        self.lastSavedTitle = lastSavedTitle
    }
}

public struct TodoDueOption: Identifiable, Equatable, Sendable {
    public let id: String
    public let isoDate: String
    public let displayLabel: String
    public let bucket: String

    public init(id: String, isoDate: String, displayLabel: String, bucket: String) {
        self.id = id
        self.isoDate = isoDate
        self.displayLabel = displayLabel
        self.bucket = bucket
    }

    public static func standardOptions(
        referenceDate: Date = Date(),
        language: AppLanguage,
        calendar: Calendar = .current
    ) -> [TodoDueOption] {
        var isoCalendar = Calendar(identifier: .gregorian)
        isoCalendar.timeZone = calendar.timeZone

        let isoFormatter = DateFormatter()
        isoFormatter.calendar = isoCalendar
        isoFormatter.locale = Locale(identifier: "en_US_POSIX")
        isoFormatter.timeZone = calendar.timeZone
        isoFormatter.dateFormat = "yyyy-MM-dd"

        let displayFormatter = DateFormatter()
        displayFormatter.calendar = calendar
        displayFormatter.locale = Locale(identifier: language == .de ? "de_DE" : "en_US")
        displayFormatter.timeZone = calendar.timeZone
        displayFormatter.setLocalizedDateFormatFromTemplate("MMMd")

        var options = [
            TodoDueOption(
                id: "today",
                isoDate: isoFormatter.string(from: referenceDate),
                displayLabel: L10n.t("todos.today", language: language),
                bucket: "today"
            ),
        ]
        for offset in [1, 3, 7] {
            if let date = calendar.date(byAdding: .day, value: offset, to: referenceDate) {
                let bucket = offset == 1 ? "tomorrow" : "week"
                options.append(
                    TodoDueOption(
                        id: "day-\(offset)",
                        isoDate: isoFormatter.string(from: date),
                        displayLabel: displayFormatter.string(from: date),
                        bucket: bucket
                    )
                )
            }
        }
        options.append(
            TodoDueOption(
                id: "none",
                isoDate: "",
                displayLabel: L10n.t("todos.noDueDate", language: language),
                bucket: "none"
            )
        )
        return options
    }
}

public struct TodoCounts: Codable, Equatable, Sendable {
    public let today: Int
    public let upcoming: Int
    public let all: Int
    public let completed: Int

    public init(today: Int = 0, upcoming: Int = 0, all: Int = 0, completed: Int = 0) {
        self.today = today
        self.upcoming = upcoming
        self.all = all
        self.completed = completed
    }
}

public struct TodoListEntry: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { name }
    public let name: String
    public let count: Int

    public init(name: String, count: Int) {
        self.name = name
        self.count = count
    }
}

public struct TodoListResponse: Codable, Equatable, Sendable {
    public let todos: [TodoItem]
    public let counts: TodoCounts
    public let lists: [TodoListEntry]

    public var sharedTodos: [TodoItem] {
        todos.filter { !$0.isLocalScope }
    }

    public init(todos: [TodoItem], counts: TodoCounts, lists: [TodoListEntry]) {
        self.todos = todos
        self.counts = counts
        self.lists = lists
    }
}

public struct TodoUpdateRequest: Codable, Equatable, Sendable {
    public var title: String?
    public var dueDate: String?
    public var dueBucket: String?
    public var listName: String?
    public var done: Bool?
    public var subtasks: [TodoSubtask]?
    public var sortKey: String?

    enum CodingKeys: String, CodingKey {
        case title, done, subtasks
        case dueDate = "due_date"
        case dueBucket = "due_bucket"
        case listName = "list_name"
        case sortKey = "sort_key"
    }

    public init(
        title: String? = nil,
        dueDate: String? = nil,
        dueBucket: String? = nil,
        listName: String? = nil,
        done: Bool? = nil,
        subtasks: [TodoSubtask]? = nil,
        sortKey: String? = nil
    ) {
        self.title = title
        self.dueDate = dueDate
        self.dueBucket = dueBucket
        self.listName = listName
        self.done = done
        self.subtasks = subtasks
        self.sortKey = sortKey
    }
}
