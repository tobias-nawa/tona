// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum ChatFallbackHydrator: Sendable {
    /// Confirms scope via `GET /api/chats/{id}` for each chat returned by REST `GET /api/chats`
    /// before persisting or surfacing it. Go's `chats.Meta` omits scope, so unhydrated rows can
    /// represent all-local chats or leak auto-derived local titles.
    public static func loadVerifiedSharedChats(
        from rawChats: [ChatMeta],
        client: TonaClientProtocol,
        store: OfflineWorkspaceStore,
        expectedStoreGeneration: UInt64? = nil,
        shouldCommit: @Sendable () async -> Bool = { true }
    ) async -> [ChatMeta] {
        var verified: [ChatMeta] = []
        var hadTransientFailure = false
        for meta in rawChats {
            guard await shouldCommit() else { return [] }
            if meta.isDeleted || meta.isLocalScope {
                try? await store.evictChat(id: meta.id, expectedStoreGeneration: expectedStoreGeneration)
                continue
            }
            do {
                let rawDetail = try await client.getChat(id: meta.id)
                guard await shouldCommit() else { return [] }
                if rawDetail.isLocalScope {
                    try? await store.evictChat(id: meta.id, expectedStoreGeneration: expectedStoreGeneration)
                    continue
                }
                verified.append(rawDetail.filteringLocalScope().meta)
            } catch let apiError as TonaAPIError where apiError.statusCode == 403 || apiError.statusCode == 404 {
                guard await shouldCommit() else { return [] }
                try? await store.evictChat(id: meta.id, expectedStoreGeneration: expectedStoreGeneration)
            } catch {
                // Fail closed: never persist unhydrated chats whose scope could not be verified.
                hadTransientFailure = true
            }
        }
        guard await shouldCommit() else { return [] }
        if rawChats.isEmpty || !hadTransientFailure || !verified.isEmpty {
            try? await store.cacheRemoteSnapshot(chats: verified, expectedStoreGeneration: expectedStoreGeneration)
        }
        return await store.cachedChats()
    }
}
