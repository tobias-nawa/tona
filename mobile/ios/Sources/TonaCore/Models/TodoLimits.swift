// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Input caps the host enforces on to-dos (`app/internal/todos/schema.go`). Checking them before an op is
/// queued keeps the typed text in the editor instead of turning it into a rejected op later.
public enum TodoLimits {
    public static let maxTitle = 300
    public static let maxListName = 60
    public static let maxSubtasks = 50

    /// Mirrors the host's `cleanSpaces`: collapses whitespace runs, then counts Unicode scalars.
    static func cleanedLength(_ raw: String) -> Int {
        raw.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ").unicodeScalars.count
    }

    static func validate(title: String?, listName: String?, subtasks: [TodoSubtask]?) throws {
        if let title, cleanedLength(title) > maxTitle {
            throw OfflineWorkspaceError.todoTitleTooLong(limit: maxTitle)
        }
        if let listName, cleanedLength(listName) > maxListName {
            throw OfflineWorkspaceError.todoListNameTooLong(limit: maxListName)
        }
        guard let subtasks else { return }
        if subtasks.count > maxSubtasks {
            throw OfflineWorkspaceError.todoTooManySubtasks(limit: maxSubtasks)
        }
        if subtasks.contains(where: { cleanedLength($0.text) > maxTitle }) {
            throw OfflineWorkspaceError.todoTitleTooLong(limit: maxTitle)
        }
    }
}
