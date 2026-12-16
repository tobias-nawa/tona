// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum TodoFallbackHydrator: Sendable {
    /// Fetches both open (`view=all`) and completed (`view=completed`) todos via REST fallback
    /// and caches the deduplicated snapshot only when both requests succeed.
    @discardableResult
    public static func refreshSnapshot(
        client: TonaClientProtocol,
        store: OfflineWorkspaceStore,
        expectedStoreGeneration: UInt64? = nil,
        shouldCommit: @Sendable () async -> Bool = { true }
    ) async -> Bool {
        let syncGen = await store.syncMutationGeneration
        do {
            async let openTask = client.listTodos(view: "all", listName: nil)
            async let completedTask = client.listTodos(view: "completed", listName: nil)
            let (openResp, completedResp) = try await (openTask, completedTask)
            guard await shouldCommit() else { return false }
            let merged = mergeSnapshot(open: openResp.sharedTodos, completed: completedResp.sharedTodos)
            return try await store.cacheRemoteSnapshot(
                todos: merged,
                expectedStoreGeneration: expectedStoreGeneration,
                expectedSyncMutationGeneration: syncGen
            )
        } catch {
            return false
        }
    }

    public static func mergeSnapshot(open: [TodoItem], completed: [TodoItem]) -> [TodoItem] {
        var indexByID: [String: Int] = [:]
        var result: [TodoItem] = []
        result.reserveCapacity(open.count + completed.count)
        for item in open + completed where !item.isLocalScope {
            if let idx = indexByID[item.id] {
                if (item.syncRev ?? 0) >= (result[idx].syncRev ?? 0) {
                    result[idx] = item
                }
            } else {
                indexByID[item.id] = result.count
                result.append(item)
            }
        }
        return result
    }
}
