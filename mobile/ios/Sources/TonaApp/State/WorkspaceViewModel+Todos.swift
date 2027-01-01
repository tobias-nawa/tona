// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore

extension WorkspaceViewModel {
    public func cachedTodo(id: String) async -> TodoItem? {
        let gen = sessionGeneration
        let todo = await offlineStore.cachedTodo(id: id)
        guard sessionGeneration == gen else { return nil }
        return todo
    }

    /// Returns false when nothing was queued so the caller can put the typed text back.
    @discardableResult
    public func addTodo(raw: String, expectedSessionGeneration: UInt64? = nil) async -> Bool {
        guard canMutate(expectedSessionGeneration: expectedSessionGeneration) else { return false }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let gen = currentSessionGeneration
        let bucket = todoFilter == .upcoming ? "week" : "today"
        do {
            _ = try await syncEngine.createTodo(title: trimmed, dueBucket: bucket, listName: nil)
            guard currentSessionGeneration == gen else { return true }
            await loadTodos()
            return true
        } catch {
            guard currentSessionGeneration == gen else { return false }
            errorMessage = error.localizedDescription
            return false
        }
    }

    public func toggleTodo(_ item: TodoItem, expectedSessionGeneration: UInt64? = nil) async {
        guard canMutate(expectedSessionGeneration: expectedSessionGeneration) else { return }
        let gen = currentSessionGeneration
        do {
            _ = try await syncEngine.toggleTodo(id: item.id)
            guard currentSessionGeneration == gen else { return }
            await loadTodos()
        } catch {
            guard currentSessionGeneration == gen else { return }
            errorMessage = error.localizedDescription
        }
    }

    public func updateTodo(
        id: String,
        request: TodoUpdateRequest,
        expectedSessionGeneration: UInt64? = nil
    ) async -> TodoItem? {
        guard canMutate(expectedSessionGeneration: expectedSessionGeneration) else { return nil }
        let gen = currentSessionGeneration
        do {
            let updated = try await syncEngine.updateTodo(id: id, request: request)
            guard currentSessionGeneration == gen else { return nil }
            await loadTodos()
            return updated
        } catch {
            guard currentSessionGeneration == gen else { return nil }
            errorMessage = error.localizedDescription
            return nil
        }
    }

    public func deleteTodo(id: String, expectedSessionGeneration: UInt64? = nil) async {
        guard canMutate(expectedSessionGeneration: expectedSessionGeneration) else { return }
        let gen = currentSessionGeneration
        do {
            try await syncEngine.deleteTodo(id: id)
            guard currentSessionGeneration == gen else { return }
            removeSearchHit(kind: "todo", src: id)
            await loadTodos()
        } catch {
            guard currentSessionGeneration == gen else { return }
            errorMessage = error.localizedDescription
        }
    }

    public func reorderTodo(
        id: String,
        beforeID: String?,
        afterID: String?,
        expectedSessionGeneration: UInt64? = nil
    ) async {
        guard canMutate(expectedSessionGeneration: expectedSessionGeneration) else { return }
        let gen = currentSessionGeneration
        do {
            _ = try await syncEngine.reorderTodo(id: id, beforeID: beforeID, afterID: afterID)
            guard currentSessionGeneration == gen else { return }
            await loadTodos()
        } catch {
            guard currentSessionGeneration == gen else { return }
            errorMessage = error.localizedDescription
        }
    }

    public func moveTodo(in list: [TodoItem], fromIndex: Int, toIndex: Int) async {
        guard fromIndex >= 0, fromIndex < list.count, toIndex >= 0, toIndex < list.count, fromIndex != toIndex else {
            return
        }
        let moving = list[fromIndex]
        var remaining = list
        remaining.remove(at: fromIndex)
        let insertionIndex = min(toIndex, remaining.count)
        let beforeID = insertionIndex > 0 ? remaining[insertionIndex - 1].id : nil
        let afterID = insertionIndex < remaining.count ? remaining[insertionIndex].id : nil
        await reorderTodo(id: moving.id, beforeID: beforeID, afterID: afterID)
    }
}
