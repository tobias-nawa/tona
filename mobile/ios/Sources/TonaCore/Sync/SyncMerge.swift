// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Pure per-field last-writer-wins merge helpers matching the Go backend's RFC3339Nano field clocks.
public enum SyncMerge: Sendable {
    public static func mergeTodo(local: TodoItem, remote: TodoItem) -> TodoItem {
        let localClocks = local.fieldClocks ?? [:]
        let remoteClocks = remote.fieldClocks ?? [:]
        if localClocks.isEmpty && remoteClocks.isEmpty {
            return remote
        }

        var merged = local
        var clocks = localClocks

        func pick<T>(_ field: String, localVal: T, remoteVal: T) -> T {
            let lts = localClocks[field] ?? ""
            let rts = remoteClocks[field] ?? ""
            // Server wins equal timestamps so concurrent writes converge identically.
            if rts >= lts && (!rts.isEmpty || lts.isEmpty) {
                if !rts.isEmpty { clocks[field] = rts }
                return remoteVal
            }
            if !lts.isEmpty { clocks[field] = lts }
            return localVal
        }

        merged.title = pick("title", localVal: local.title, remoteVal: remote.title)
        merged.dueDate = pick("due_date", localVal: local.dueDate, remoteVal: remote.dueDate)
        merged.dueBucket = pick("due_bucket", localVal: local.dueBucket, remoteVal: remote.dueBucket)
        merged.dueLabel = pick("due_label", localVal: local.dueLabel, remoteVal: remote.dueLabel)
        merged.listName = pick("list_name", localVal: local.listName, remoteVal: remote.listName)
        merged.done = pick("done", localVal: local.done, remoteVal: remote.done)
        merged.subtasks = pick("subtasks", localVal: local.subtasks, remoteVal: remote.subtasks)
        merged.sortKey = pick("sort_key", localVal: local.sortKey, remoteVal: remote.sortKey)
        merged.deletedAt = pick("deleted_at", localVal: local.deletedAt, remoteVal: remote.deletedAt)

        if let rRev = remote.syncRev {
            merged.syncRev = max(local.syncRev ?? 0, rRev)
        }
        if merged.sourceRef == nil {
            merged.sourceKind = remote.sourceKind
            merged.sourceRef = remote.sourceRef
            merged.sourceLabel = remote.sourceLabel
        }
        if merged.excerpt == nil {
            merged.excerpt = remote.excerpt
        }
        merged.fieldClocks = clocks.isEmpty ? nil : clocks
        return merged
    }

    public static func sortTodos(_ items: [TodoItem]) -> [TodoItem] {
        items.sorted { lhs, rhs in
            let lk = lhs.sortKey ?? ""
            let rk = rhs.sortKey ?? ""
            if lk != rk {
                if lk.isEmpty { return false }
                if rk.isEmpty { return true }
                return lk < rk
            }
            return lhs.id < rhs.id
        }
    }

    public static func assignMissingSortKeys(_ items: [TodoItem]) -> [TodoItem] {
        guard items.contains(where: { ($0.sortKey ?? "").isEmpty }) else {
            return sortTodos(items)
        }
        let keys = FractionalIndex.initial(count: items.count)
        var out = items
        for idx in out.indices where (out[idx].sortKey ?? "").isEmpty {
            out[idx].sortKey = keys[idx]
        }
        return sortTodos(out)
    }
}
