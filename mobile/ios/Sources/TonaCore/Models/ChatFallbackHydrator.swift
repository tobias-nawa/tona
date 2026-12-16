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
        expectedSyncMutationGeneration: UInt64? = nil,
        shouldCommit: @Sendable () async -> Bool = { true }
    ) async -> [ChatMeta] {
        var activeSyncGen: UInt64
        if let expectedSyncMutationGeneration {
            activeSyncGen = expectedSyncMutationGeneration
        } else {
            activeSyncGen = await store.syncMutationGeneration
        }
        var syncInvalidated = false
        var verified: [ChatMeta] = []
        var transientFailedIDs = Set<String>()
        for meta in rawChats {
            guard await shouldCommit() else { return [] }
            if meta.isDeleted || meta.isLocalScope {
                (activeSyncGen, syncInvalidated) = await evictAndTrack(
                    id: meta.id, store: store, storeGen: expectedStoreGeneration,
                    activeSyncGen: activeSyncGen, invalidated: syncInvalidated
                )
                continue
            }
            do {
                let rawDetail = try await client.getChat(id: meta.id)
                guard await shouldCommit() else { return [] }
                if rawDetail.isLocalScope {
                    (activeSyncGen, syncInvalidated) = await evictAndTrack(
                        id: meta.id, store: store, storeGen: expectedStoreGeneration,
                        activeSyncGen: activeSyncGen, invalidated: syncInvalidated
                    )
                    continue
                }
                verified.append(rawDetail.filteringLocalScope().meta)
            } catch let apiError as TonaAPIError where apiError.statusCode == 403 || apiError.statusCode == 404 {
                guard await shouldCommit() else { return [] }
                (activeSyncGen, syncInvalidated) = await evictAndTrack(
                    id: meta.id, store: store, storeGen: expectedStoreGeneration,
                    activeSyncGen: activeSyncGen, invalidated: syncInvalidated
                )
            } catch {
                // Fail closed: never persist unhydrated chats whose scope could not be verified,
                // while preserving previously cached chats if per-chat hydration hits a transient error.
                transientFailedIDs.insert(meta.id)
            }
        }
        guard await shouldCommit() else { return [] }
        if !syncInvalidated {
            _ = try? await store.cacheFallbackChats(
                verified: verified,
                preservingChatIDs: transientFailedIDs,
                expectedStoreGeneration: expectedStoreGeneration,
                expectedSyncMutationGeneration: activeSyncGen
            )
        }
        return await store.cachedChats()
    }

    private static func evictAndTrack(
        id: String,
        store: OfflineWorkspaceStore,
        storeGen: UInt64?,
        activeSyncGen: UInt64,
        invalidated: Bool
    ) async -> (UInt64, Bool) {
        let expected: UInt64? = invalidated ? nil : activeSyncGen
        if let nextGen = try? await store.evictChatAdvancingGeneration(
            id: id,
            expectedStoreGeneration: storeGen,
            expectedSyncMutationGeneration: expected
        ), !invalidated {
            return (nextGen, false)
        }
        return (activeSyncGen, true)
    }
}
