// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

extension SyncEngine {
    @discardableResult
    public func drainShareInbox(
        expectedOrigin: String? = nil,
        expectedDeviceID: String? = nil
    ) async -> [PendingUpload] {
        let ingested = await drainShareInboxForActiveTransport(
            expectedOrigin: expectedOrigin,
            expectedDeviceID: expectedDeviceID
        )
        if !ingested.isEmpty {
            await broadcastSnapshot()
        }
        return ingested
    }

    internal func drainShareInboxForActiveTransport(
        expectedOrigin: String? = nil,
        expectedDeviceID: String? = nil
    ) async -> [PendingUpload] {
        guard let activeTransport = transport else {
            return []
        }
        let session = (activeTransport as? TonaHTTPClient)?.currentSession
        let origin = expectedOrigin ?? session.map { PairingURLParser.originString(for: $0.baseURL).lowercased() }
        let deviceID = expectedDeviceID ?? session?.deviceID
        guard let origin, !origin.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return []
        }
        return (try? await store.drainShareInbox(expectedOrigin: origin, expectedDeviceID: deviceID)) ?? []
    }

    /// Returns true only when both the transport generation and underlying store generation still
    /// match the values captured when the sync pass started.
    internal func isCurrentSync(generation: UInt64, storeGeneration: UInt64) async -> Bool {
        guard isCurrentGeneration(generation) else { return false }
        return await store.storeGeneration == storeGeneration
    }

    internal func pullRemoteDelta(
        using activeTransport: SyncTransportProtocol,
        generation: UInt64,
        storeGeneration: UInt64
    ) async throws {
        guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else { return }
        let forceReset = await store.needsResetPull()
        let cursor = forceReset ? 0 : await store.syncCursor()
        let epoch = forceReset ? nil : await store.syncEpoch()
        guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else { return }
        let delta: SyncPullResponse
        do {
            let pulled = try await activeTransport.pullSyncDelta(since: cursor, epoch: epoch)
            if (forceReset || cursor == 0) && !pulled.reset {
                delta = SyncPullResponse(
                    cursor: pulled.cursor,
                    epoch: pulled.epoch,
                    reset: true,
                    todos: pulled.todos,
                    notes: pulled.notes,
                    documents: pulled.documents,
                    chats: pulled.chats
                )
            } else {
                delta = pulled
            }
        } catch let apiError as TonaAPIError where apiError.statusCode == 410 {
            guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else { return }
            let full = try await activeTransport.pullSyncDelta(since: 0, epoch: nil)
            delta = SyncPullResponse(
                cursor: full.cursor,
                epoch: full.epoch,
                reset: true,
                todos: full.todos,
                notes: full.notes,
                documents: full.documents,
                chats: full.chats
            )
        }
        guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else { return }
        try await store.applyPullDelta(delta, expectedStoreGeneration: storeGeneration)
        if await isCurrentSync(generation: generation, storeGeneration: storeGeneration) {
            completedPullGeneration &+= 1
        }
    }

    /// Saves a note only when the underlying store has not been reset since the edit began.
    /// Prevents stale view teardown tasks from writing edits across server switches or revocation wipes.
    /// Returns nil when the store generation changed or the note was evicted during sync.
    public func saveNoteIfCurrent(
        path: String,
        name: String,
        text: String,
        baseRev: String,
        syncRev: Int64? = nil,
        expectedStoreGeneration: UInt64
    ) async throws -> NotePage? {
        let cleanPath = NotePage.stripLineFragment(path)
        guard try await store.saveNoteOfflineIfCurrent(
            path: cleanPath,
            name: name,
            text: text,
            baseRev: baseRev,
            syncRev: syncRev,
            expectedStoreGeneration: expectedStoreGeneration
        ) != nil else {
            return nil
        }
        guard await store.storeGeneration == expectedStoreGeneration else {
            return nil
        }
        await finishLocalMutation()
        guard await store.storeGeneration == expectedStoreGeneration else {
            return nil
        }
        return await store.cachedNotePage(path: cleanPath)
    }

    internal func waitForSyncCompletion() async {
        guard isSyncing else { return }
        await withCheckedContinuation { continuation in
            syncCompletionWaiters.append(continuation)
        }
    }

    internal func resumeSyncCompletionWaiters() {
        guard !syncCompletionWaiters.isEmpty else { return }
        let waiters = syncCompletionWaiters
        syncCompletionWaiters = []
        for waiter in waiters {
            waiter.resume()
        }
    }

    internal static func isCancellationError(_ error: Error) -> Bool {
        if error is CancellationError {
            return true
        }
        if let urlError = error as? URLError, urlError.code == .cancelled {
            return true
        }
        return false
    }

    internal func runSyncLoop() async {
        isSyncing = true
        lastErrorMessage = nil
        defer {
            isSyncing = false
            resumeSyncCompletionWaiters()
        }
        await broadcastSnapshot()

        repeat {
            needsResync = false
            guard isOnline, let activeTransport = transport else {
                break
            }
            let generation = transportGeneration
            do {
                _ = await drainShareInboxForActiveTransport()
                guard isCurrentGeneration(generation) else {
                    if needsResync && transport != nil { continue }
                    break
                }
                let passError = try await performSyncPass(using: activeTransport, generation: generation)
                if isCurrentGeneration(generation) {
                    lastErrorMessage = passError
                }
            } catch {
                if Self.isCancellationError(error) {
                    if isCurrentGeneration(generation) {
                        needsResync = false
                    }
                } else if isCurrentGeneration(generation) {
                    lastErrorMessage = error.localizedDescription
                    needsResync = false
                }
            }
        } while needsResync
    }
}
