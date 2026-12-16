// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(Network)
import Network
#endif

/// Offline-first delta sync actor coordinating `OfflineWorkspaceStore`, reachability, outbox push,
/// pending upload flush, and delta pull against `tona-app`.
public actor SyncEngine {
    public static let maxPushBatchSize = 100
    public static let maxPushBatchBytes = 3 * 1024 * 1024

    public let store: OfflineWorkspaceStore

    internal var transport: SyncTransportProtocol?
    internal var transportGeneration: UInt64 = 0
    internal var completedPullGeneration: UInt64 = 0
    private var networkReachable: Bool = true
    private var manualOffline: Bool = false
    internal var isSyncing: Bool = false
    internal var needsResync: Bool = false
    internal var lastErrorMessage: String?
    internal var syncCompletionWaiters: [CheckedContinuation<Void, Never>] = []
    private var recentUploadedDocuments: [String: TonaDocument] = [:]
    private var subscribers: [UUID: AsyncStream<SyncSnapshot>.Continuation] = [:]
    private var reachabilityMonitoringActive: Bool = false
    internal var pushBackoffUntil: Date?
    internal var pushRetryAttempts: Int = 0
    internal var backoffResyncTask: Task<Void, Never>?

    #if canImport(Network)
    private var pathMonitor: NWPathMonitor?
    private let monitorQueue = DispatchQueue(label: "com.tobiasnawa.tona.mobile.sync.reachability")
    #endif

    public init(
        store: OfflineWorkspaceStore,
        transport: SyncTransportProtocol? = nil,
        initialOffline: Bool = false
    ) {
        self.store = store
        self.transport = transport
        self.manualOffline = initialOffline
    }

    public var isOnline: Bool {
        networkReachable && !manualOffline
    }

    public func isManualOfflineEnabled() -> Bool {
        manualOffline
    }

    public func currentPullGeneration() -> UInt64 {
        completedPullGeneration
    }

    public func setTransport(_ newTransport: SyncTransportProtocol?) async {
        transportGeneration &+= 1
        transport = newTransport
        await broadcastSnapshot()
    }

    internal func isCurrentGeneration(_ generation: UInt64) -> Bool {
        generation == transportGeneration && transport != nil
    }

    public var isReachabilityMonitoringActive: Bool {
        reachabilityMonitoringActive
    }

    public func startReachabilityMonitoring() {
        #if canImport(Network)
        guard pathMonitor == nil else {
            reachabilityMonitoringActive = true
            return
        }
        let monitor = NWPathMonitor()
        monitor.pathUpdateHandler = { [weak self] path in
            let reachable = path.status == .satisfied
            Task { [weak self] in
                await self?.handleReachabilityChange(reachable)
            }
        }
        monitor.start(queue: monitorQueue)
        pathMonitor = monitor
        #endif
        reachabilityMonitoringActive = true
    }

    public func stopReachabilityMonitoring() {
        #if canImport(Network)
        pathMonitor?.cancel()
        pathMonitor = nil
        #endif
        reachabilityMonitoringActive = false
    }

    public func setManualOffline(_ offline: Bool) async {
        let wasOnline = isOnline
        manualOffline = offline
        if offline {
            lastErrorMessage = nil
        }
        await broadcastSnapshot()
        if !wasOnline && isOnline {
            _ = await syncNow()
        }
    }

    public func setNetworkReachable(_ reachable: Bool) async {
        await handleReachabilityChange(reachable)
    }

    public func stateStream() async -> AsyncStream<SyncSnapshot> {
        let initial = await snapshot()
        let id = UUID()
        let (stream, continuation) = AsyncStream.makeStream(of: SyncSnapshot.self)
        continuation.yield(initial)
        subscribers[id] = continuation
        continuation.onTermination = { [weak self] _ in
            Task { [weak self] in
                await self?.removeSubscriber(id)
            }
        }
        return stream
    }

    public func snapshot() async -> SyncSnapshot {
        let outboxCount = await store.outbox().count
        let uploadCount = await store.pendingUploads().count
        let rejected = await store.rejectedOps()
        let rejectedUploads = await store.rejectedUploads()
        let totalPending = outboxCount + uploadCount
        let lastSync = await store.lastSyncDate()
        let conflicts = await store.conflictNotices()
        let pendingNotes = await store.pendingNotePaths()

        let status: SyncStatusState
        if !isOnline {
            status = .offline(pending: totalPending)
        } else if isSyncing {
            status = .syncing
        } else if let err = lastErrorMessage {
            status = .error(err)
        } else {
            status = .synced
        }

        return SyncSnapshot(
            isOnline: isOnline,
            pendingCount: totalPending,
            pendingOpsCount: outboxCount,
            pendingUploadsCount: uploadCount,
            rejectedOpsCount: rejected.count,
            lastRejectedMessage: rejected.first?.reason,
            rejectedUploadsCount: rejectedUploads.count,
            lastRejectedUploadMessage: rejectedUploads.first?.reason,
            lastSyncDate: lastSync,
            syncState: status,
            conflictNotices: conflicts,
            pendingNotePaths: pendingNotes,
            pullGeneration: completedPullGeneration
        )
    }

    @discardableResult
    public func flushDemoOutbox() async -> SyncSnapshot {
        guard isOnline else {
            await broadcastSnapshot()
            return await snapshot()
        }
        lastErrorMessage = nil
        try? await store.markDemoSynced()
        await broadcastSnapshot()
        return await snapshot()
    }

    public func syncNow(waitIfInFlight: Bool = false) async -> SyncSnapshot {
        guard isOnline else {
            _ = await drainShareInboxForActiveTransport()
            await broadcastSnapshot()
            return await snapshot()
        }
        guard transport != nil else {
            await broadcastSnapshot()
            return await snapshot()
        }
        if isSyncing {
            needsResync = true
            if waitIfInFlight {
                await waitForSyncCompletion()
            }
            return await snapshot()
        }

        await runSyncLoop()
        await broadcastSnapshot()
        return await snapshot()
    }

    public static func nextPushBatch(
        from ops: [SyncOperation],
        clientID: String,
        maxCount: Int = maxPushBatchSize,
        maxBytes: Int = maxPushBatchBytes
    ) -> [SyncOperation] {
        let candidates = ops.prefix(max(1, maxCount))
        guard !candidates.isEmpty else { return [] }
        let encoder = TonaJSONCoding.makeEncoder()
        let envelopeBytes = (try? encoder.encode(SyncPushRequest(clientID: clientID, ops: [])).count) ?? 64
        var totalBytes = envelopeBytes
        var batch: [SyncOperation] = []
        var seenNotePaths: Set<String> = []
        batch.reserveCapacity(candidates.count)

        for op in candidates {
            if op.kind == .noteSave && !seenNotePaths.insert(op.entityID).inserted {
                break
            }
            let opBytes = (try? encoder.encode(op).count) ?? 0
            let separatorBytes = batch.isEmpty ? 0 : 1
            if !batch.isEmpty && totalBytes + separatorBytes + opBytes > maxBytes {
                break
            }
            batch.append(op)
            totalBytes += separatorBytes + opBytes
        }
        return batch
    }

    internal func performSyncPass(using activeTransport: SyncTransportProtocol, generation: UInt64) async throws -> String? {
        let storeGen = await store.storeGeneration
        // 1. Push pending outbox operations idempotently within count and byte caps.
        let pushError = try await pushPendingOutbox(using: activeTransport, generation: generation, storeGeneration: storeGen)
        guard await isCurrentSync(generation: generation, storeGeneration: storeGen) else { return nil }
        // 2. Flush queued camera scans and Share Sheet uploads without blocking delta pull.
        let uploadError = await flushPendingUploads(using: activeTransport, generation: generation, storeGeneration: storeGen)
        guard await isCurrentSync(generation: generation, storeGeneration: storeGen) else { return nil }
        // 3. Pull delta changes since last cursor and workspace epoch, handling 410 cursor resets.
        try await pullRemoteDelta(using: activeTransport, generation: generation, storeGeneration: storeGen)
        return pushError ?? uploadError
    }

    private func pushPendingOutbox(
        using activeTransport: SyncTransportProtocol,
        generation: UInt64,
        storeGeneration: UInt64
    ) async throws -> String? {
        var firstError: String?
        while !isPushBackedOff(), await isCurrentSync(generation: generation, storeGeneration: storeGeneration) {
            let (clientID, initialBatch) = await store.beginPushBatch()
            guard !initialBatch.isEmpty,
                  await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else {
                await store.setInFlightOutboxOpIDs([])
                break
            }
            let outcome = try await pushBatchWithSplitting(
                initialBatch,
                clientID: clientID,
                using: activeTransport,
                generation: generation,
                storeGeneration: storeGeneration
            )
            if firstError == nil {
                firstError = outcome.nonFatalError
            }
            if !outcome.madeProgress {
                break
            }
        }
        return firstError
    }

    private func pushBatchWithSplitting(
        _ initialBatch: [SyncOperation],
        clientID: String,
        using activeTransport: SyncTransportProtocol,
        generation: UInt64,
        storeGeneration: UInt64
    ) async throws -> (madeProgress: Bool, nonFatalError: String?) {
        var batch = initialBatch
        while !batch.isEmpty && isCurrentGeneration(generation) {
            guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else {
                await store.setInFlightOutboxOpIDs([])
                return (false, nil)
            }
            await store.setInFlightOutboxOpIDs(Set(batch.map(\.opID)))
            try await store.markPushAttempted(Set(batch.map(\.opID)))
            do {
                let pushResp = try await activeTransport.pushSyncOps(SyncPushRequest(clientID: clientID, ops: batch))
                guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else {
                    await store.setInFlightOutboxOpIDs([])
                    return (false, nil)
                }
                _ = try await store.recordPushResults(pushResp, expectedStoreGeneration: storeGeneration)
                await store.setInFlightOutboxOpIDs([])
                notePushResults(pushResp)
                let remainingIDs = Set(await store.outbox().map(\.opID))
                let removedAny = batch.contains(where: { !remainingIDs.contains($0.opID) })
                let batchByOpID = Dictionary(batch.map { ($0.opID, $0) }, uniquingKeysWith: { _, latest in latest })
                let rejectedError: String? = pushResp.results
                    .first(where: { res in
                        guard res.isRejected else { return false }
                        if batchByOpID[res.opID]?.kind == .noteSave,
                           res.message?.lowercased().contains("local") == true {
                            return false
                        }
                        return true
                    })
                    .map { ($0.message?.isEmpty == false) ? $0.message! : "rejected" }
                return (removedAny, rejectedError)
            } catch let apiError as TonaAPIError where apiError.statusCode == 413 {
                await store.setInFlightOutboxOpIDs([])
                if batch.count > 1 {
                    batch = Array(batch.prefix(max(1, batch.count / 2)))
                    continue
                }
                guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else {
                    return (false, nil)
                }
                if let oversized = batch.first {
                    let reason = apiError.errorDescription ?? L10n.t("error.sync.payloadTooLarge", language: L10n.systemDefault())
                    try await store.quarantineOutboxOp(
                        opID: oversized.opID,
                        reason: reason,
                        expectedStoreGeneration: storeGeneration
                    )
                    return (true, reason)
                }
                return (false, nil)
            } catch {
                await store.setInFlightOutboxOpIDs([])
                throw error
            }
        }
        await store.setInFlightOutboxOpIDs([])
        return (false, nil)
    }

    private func flushPendingUploads(
        using activeTransport: SyncTransportProtocol,
        generation: UInt64,
        storeGeneration: UInt64
    ) async -> String? {
        let uploads = await store.pendingUploads()
        var firstError: String?
        for upload in uploads {
            guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else { return firstError }
            guard let data = await store.readUploadData(id: upload.id) else {
                guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else { return firstError }
                let notice = L10n.t("error.sync.uploadFileMissing", language: L10n.systemDefault(), args: ["filename": upload.filename])
                try? await store.quarantineUpload(id: upload.id, reason: notice, expectedStoreGeneration: storeGeneration)
                firstError = firstError ?? notice
                continue
            }
            do {
                let doc = try await activeTransport.uploadPendingDocument(
                    filename: upload.filename, data: data, idempotencyKey: upload.id
                )
                guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else { return firstError }
                try await store.completeUpload(id: upload.id, uploadedDocument: doc, expectedStoreGeneration: storeGeneration)
                recordRecentUpload(id: upload.id, document: doc)
            } catch let apiError as TonaAPIError where apiError.isPermanentUploadFailure {
                guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else { return firstError }
                let notice = "\(upload.filename): \(apiError.errorDescription ?? "HTTP \(apiError.statusCode)")"
                try? await store.quarantineUpload(id: upload.id, reason: notice, expectedStoreGeneration: storeGeneration)
                firstError = firstError ?? notice
            } catch {
                guard !Self.isCancellationError(error) else { return firstError }
                guard await isCurrentSync(generation: generation, storeGeneration: storeGeneration) else { return firstError }
                let detail = error.localizedDescription
                try? await store.recordUploadFailure(id: upload.id, message: detail, expectedStoreGeneration: storeGeneration)
                firstError = firstError ?? detail
            }
        }
        return firstError
    }

    private func recordRecentUpload(id: String, document: TonaDocument) {
        if recentUploadedDocuments.count >= 64 {
            recentUploadedDocuments.removeAll(keepingCapacity: true)
        }
        recentUploadedDocuments[id] = document
    }

    internal func finishLocalMutation() async {
        await broadcastSnapshot()
        if isOnline {
            _ = await syncNow()
        }
    }

    public func createTodo(title: String, dueBucket: String = "today", listName: String? = nil) async throws -> TodoItem {
        let (item, _) = try await store.createTodoOffline(title: title, dueBucket: dueBucket, listName: listName)
        await finishLocalMutation()
        return item
    }

    public func toggleTodo(id: String) async throws -> TodoItem? {
        guard let (item, _) = try await store.toggleTodoOffline(id: id) else { return nil }
        await finishLocalMutation()
        return item
    }

    public func updateTodo(id: String, request: TodoUpdateRequest) async throws -> TodoItem? {
        guard let (item, _) = try await store.updateTodoOffline(id: id, request: request) else { return nil }
        await finishLocalMutation()
        return item
    }

    public func deleteTodo(id: String) async throws {
        _ = try await store.deleteTodoOffline(id: id)
        await finishLocalMutation()
    }

    public func reorderTodo(id: String, beforeID: String?, afterID: String?) async throws -> TodoItem? {
        guard let (item, _) = try await store.reorderTodoOffline(id: id, beforeID: beforeID, afterID: afterID) else {
            return nil
        }
        await finishLocalMutation()
        return item
    }

    public func saveNote(
        path: String,
        name: String,
        text: String,
        baseRev: String,
        syncRev: Int64? = nil
    ) async throws -> NotePage {
        let cleanPath = NotePage.stripLineFragment(path)
        let (page, _) = try await store.saveNoteOffline(
            path: cleanPath, name: name, text: text, baseRev: baseRev, syncRev: syncRev
        )
        await finishLocalMutation()
        let cached = await store.cachedNotePage(path: cleanPath)
        return cached ?? page
    }

    public func queueDocumentUpload(
        filename: String,
        mimeType: String = "application/pdf",
        data: Data
    ) async throws -> (upload: PendingUpload, uploadedDocument: TonaDocument?) {
        let queued = try await store.queueUpload(filename: filename, mimeType: mimeType, data: data)
        await broadcastSnapshot()
        if isOnline && transport != nil {
            _ = await syncNow(waitIfInFlight: true)
            let uploaded = recentUploadedDocuments.removeValue(forKey: queued.id)
            return (queued, uploaded)
        }
        return (queued, nil)
    }

    public func dismissConflictNotice(id: String) async {
        try? await store.dismissConflictNotice(id: id)
        await broadcastSnapshot()
    }

    public func clearRejectedOps() async {
        try? await store.clearRejectedOps()
        await broadcastSnapshot()
    }

    public func clearRejectedUploads() async {
        try? await store.clearRejectedUploads()
        await broadcastSnapshot()
    }

    private func handleReachabilityChange(_ reachable: Bool) async {
        let wasOnline = isOnline
        networkReachable = reachable
        await broadcastSnapshot()
        if !wasOnline && isOnline {
            _ = await syncNow()
        }
    }

    private func removeSubscriber(_ id: UUID) {
        subscribers.removeValue(forKey: id)
    }

    internal func broadcastSnapshot() async {
        let snap = await snapshot()
        for continuation in subscribers.values {
            continuation.yield(snap)
        }
    }
}
