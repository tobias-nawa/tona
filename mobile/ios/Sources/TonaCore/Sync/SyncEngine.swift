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

    private var transport: SyncTransportProtocol?
    private var networkReachable: Bool = true
    private var manualOffline: Bool = false
    private var isSyncing: Bool = false
    private var needsResync: Bool = false
    private var lastErrorMessage: String?
    private var recentUploadedDocuments: [String: TonaDocument] = [:]
    private var subscribers: [UUID: AsyncStream<SyncSnapshot>.Continuation] = [:]
    private var reachabilityMonitoringActive: Bool = false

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

    public func setTransport(_ newTransport: SyncTransportProtocol?) async {
        transport = newTransport
        await broadcastSnapshot()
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
            pendingNotePaths: pendingNotes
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

    @discardableResult
    public func drainShareInbox() async -> [PendingUpload] {
        let ingested = (try? await store.drainShareInbox()) ?? []
        if !ingested.isEmpty {
            await broadcastSnapshot()
        }
        return ingested
    }

    public func syncNow() async -> SyncSnapshot {
        guard isOnline else {
            _ = try? await store.drainShareInbox()
            await broadcastSnapshot()
            return await snapshot()
        }
        guard transport != nil else {
            _ = try? await store.drainShareInbox()
            await broadcastSnapshot()
            return await snapshot()
        }
        if isSyncing {
            needsResync = true
            return await snapshot()
        }

        isSyncing = true
        lastErrorMessage = nil
        await broadcastSnapshot()

        repeat {
            needsResync = false
            guard isOnline, let activeTransport = transport else {
                break
            }
            do {
                _ = try? await store.drainShareInbox()
                lastErrorMessage = try await performSyncPass(using: activeTransport)
            } catch {
                lastErrorMessage = error.localizedDescription
                needsResync = false
            }
        } while needsResync

        isSyncing = false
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
        batch.reserveCapacity(candidates.count)

        for op in candidates {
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

    private func performSyncPass(using activeTransport: SyncTransportProtocol) async throws -> String? {
        // 1. Push pending outbox operations idempotently within count and byte caps.
        let pushError = try await pushPendingOutbox(using: activeTransport)
        // 2. Flush queued camera scans and Share Sheet uploads without blocking delta pull.
        let uploadError = await flushPendingUploads(using: activeTransport)
        // 3. Pull delta changes since last cursor and workspace epoch, handling 410 cursor resets.
        try await pullRemoteDelta(using: activeTransport)
        return pushError ?? uploadError
    }

    private func pushPendingOutbox(using activeTransport: SyncTransportProtocol) async throws -> String? {
        let clientID = await store.clientID()
        var firstError: String?
        while true {
            let ops = await store.outbox()
            guard !ops.isEmpty else { break }
            let initialBatch = Self.nextPushBatch(from: ops, clientID: clientID)
            let outcome = try await pushBatchWithSplitting(
                initialBatch,
                clientID: clientID,
                using: activeTransport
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
        using activeTransport: SyncTransportProtocol
    ) async throws -> (madeProgress: Bool, nonFatalError: String?) {
        var batch = initialBatch
        while !batch.isEmpty {
            do {
                let pushResp = try await activeTransport.pushSyncOps(
                    SyncPushRequest(clientID: clientID, ops: batch)
                )
                _ = try await store.recordPushResults(pushResp)
                let remainingIDs = Set(await store.outbox().map(\.opID))
                let removedAny = batch.contains(where: { !remainingIDs.contains($0.opID) })
                return (removedAny, nil)
            } catch let apiError as TonaAPIError where apiError.statusCode == 413 {
                if batch.count > 1 {
                    batch = Array(batch.prefix(max(1, batch.count / 2)))
                    continue
                }
                if let oversized = batch.first {
                    let reason = apiError.errorDescription ?? "Payload too large (HTTP 413)."
                    try await store.quarantineOutboxOp(opID: oversized.opID, reason: reason)
                    return (true, reason)
                }
                return (false, nil)
            }
        }
        return (false, nil)
    }

    private func flushPendingUploads(using activeTransport: SyncTransportProtocol) async -> String? {
        let uploads = await store.pendingUploads()
        var firstError: String?
        for upload in uploads {
            guard let data = await store.readUploadData(id: upload.id) else { continue }
            do {
                let doc = try await activeTransport.uploadPendingDocument(
                    filename: upload.filename,
                    data: data
                )
                try await store.completeUpload(id: upload.id, uploadedDocument: doc)
                recordRecentUpload(id: upload.id, document: doc)
            } catch let apiError as TonaAPIError where apiError.isPermanentUploadFailure {
                let detail = apiError.errorDescription ?? "HTTP \(apiError.statusCode)"
                let notice = "\(upload.filename): \(detail)"
                try? await store.quarantineUpload(id: upload.id, reason: notice)
                firstError = firstError ?? notice
            } catch {
                let detail = error.localizedDescription
                try? await store.recordUploadFailure(id: upload.id, message: detail)
                firstError = firstError ?? detail
            }
        }
        return firstError
    }

    private func pullRemoteDelta(using activeTransport: SyncTransportProtocol) async throws {
        let cursor = await store.syncCursor()
        let epoch = await store.syncEpoch()
        let delta: SyncPullResponse
        do {
            delta = try await activeTransport.pullSyncDelta(since: cursor, epoch: epoch)
        } catch let apiError as TonaAPIError where apiError.statusCode == 410 {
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
        try await store.applyPullDelta(delta)
    }

    private func recordRecentUpload(id: String, document: TonaDocument) {
        if recentUploadedDocuments.count >= 64 {
            recentUploadedDocuments.removeAll(keepingCapacity: true)
        }
        recentUploadedDocuments[id] = document
    }

    public func createTodo(
        title: String,
        dueBucket: String = "today",
        listName: String? = nil
    ) async throws -> TodoItem {
        let (item, _) = try await store.createTodoOffline(
            title: title,
            dueBucket: dueBucket,
            listName: listName
        )
        await broadcastSnapshot()
        if isOnline {
            _ = await syncNow()
        }
        return item
    }

    public func toggleTodo(id: String) async throws -> TodoItem? {
        guard let (item, _) = try await store.toggleTodoOffline(id: id) else { return nil }
        await broadcastSnapshot()
        if isOnline {
            _ = await syncNow()
        }
        return item
    }

    public func updateTodo(id: String, request: TodoUpdateRequest) async throws -> TodoItem? {
        guard let (item, _) = try await store.updateTodoOffline(id: id, request: request) else { return nil }
        await broadcastSnapshot()
        if isOnline {
            _ = await syncNow()
        }
        return item
    }

    public func deleteTodo(id: String) async throws {
        _ = try await store.deleteTodoOffline(id: id)
        await broadcastSnapshot()
        if isOnline {
            _ = await syncNow()
        }
    }

    public func reorderTodo(id: String, beforeID: String?, afterID: String?) async throws -> TodoItem? {
        guard let (item, _) = try await store.reorderTodoOffline(
            id: id,
            beforeID: beforeID,
            afterID: afterID
        ) else {
            return nil
        }
        await broadcastSnapshot()
        if isOnline {
            _ = await syncNow()
        }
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
            path: cleanPath,
            name: name,
            text: text,
            baseRev: baseRev,
            syncRev: syncRev
        )
        await broadcastSnapshot()
        if isOnline {
            _ = await syncNow()
        }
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
            _ = await syncNow()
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

    private func broadcastSnapshot() async {
        let snap = await snapshot()
        for continuation in subscribers.values {
            continuation.yield(snap)
        }
    }
}
