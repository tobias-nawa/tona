// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

extension SyncEngine {
    /// Saves a note only when the underlying store has not been reset since the edit began.
    /// Prevents stale view teardown tasks from writing edits across server switches or revocation wipes.
    public func saveNoteIfCurrent(
        path: String,
        name: String,
        text: String,
        baseRev: String,
        syncRev: Int64? = nil,
        expectedStoreGeneration: UInt64
    ) async throws -> NotePage? {
        let cleanPath = NotePage.stripLineFragment(path)
        guard let (page, _) = try await store.saveNoteOfflineIfCurrent(
            path: cleanPath,
            name: name,
            text: text,
            baseRev: baseRev,
            syncRev: syncRev,
            expectedStoreGeneration: expectedStoreGeneration
        ) else {
            return nil
        }
        guard await store.storeGeneration == expectedStoreGeneration else {
            return nil
        }
        await finishLocalMutation()
        guard await store.storeGeneration == expectedStoreGeneration else {
            return nil
        }
        let cached = await store.cachedNotePage(path: cleanPath)
        return cached ?? page
    }
}
