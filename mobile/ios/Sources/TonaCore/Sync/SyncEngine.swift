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

    public let store: OfflineWorkspaceStore

    private var transport: SyncTransportProtocol?
    private var networkReachable: Bool = true
    private var manualOffline: Bool = false
    private var isSyncing: Bool = false
    private var needsResync: Bool = false
    private var lastErrorMessage: String?
    private var recentUploadedDocuments: [String: TonaDocument] = [:]
    private var subscribers: [UUID: AsyncStream<SyncSnapshot>.Continuation] = [:]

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

    public func startReachabilityMonitoring() {
        #if canImport(Network)
        guard pathMonitor == nil else { return }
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
    }

    public func stopReachabilityMonitoring() {
        #if canImport(Network)
        pathMonitor?.cancel()
        pathMonitor = nil
        #endif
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
                try await performSyncPass(using: activeTransport)
                lastErrorMessage = nil
            } catch {
                lastErrorMessage = error.localizedDescription
                needsResync = false
            }
        } while needsResync

        isSyncing = false
        await broadcastSnapshot()
        return await snapshot()
    }

    private func performSyncPass(using activeTransport: SyncTransportProtocol) async throws {
        // 1. Push pending outbox operations idempotently in batches of at most 100 ops.
        let clientID = await store.clientID()
        while true {
            let ops = await store.outbox()
            guard !ops.isEmpty else { break }
            let batch = Array(ops.prefix(Self.maxPushBatchSize))
            let pushResp = try await activeTransport.pushSyncOps(
                SyncPushRequest(clientID: clientID, ops: batch)
            )
            _ = try await store.recordPushResults(pushResp)
            let remainingIDs = Set(await store.outbox().map(\.opID))
            if !batch.contains(where: { !remainingIDs.contains($0.opID) }) {
                break
            }
        }

        // 2. Flush queued camera scans and Share Sheet uploads (sole upload flush path).
        let uploads = await store.pendingUploads()
        for upload in uploads {
            guard let data = await store.readUploadData(id: upload.id) else { continue }
            do {
                let doc = try await activeTransport.uploadPendingDocument(
                    filename: upload.filename,
                    data: data
                )
                try await store.completeUpload(id: upload.id, uploadedDocument: doc)
                recordRecentUpload(id: upload.id, document: doc)
            } catch {
                try? await store.recordUploadFailure(id: upload.id, message: error.localizedDescription)
                throw error
            }
        }

        // 3. Pull delta changes since last cursor and workspace epoch, handling 410 cursor resets.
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
        let (page, _) = try await store.saveNoteOffline(
            path: path,
            name: name,
            text: text,
            baseRev: baseRev,
            syncRev: syncRev
        )
        await broadcastSnapshot()
        if isOnline {
            _ = await syncNow()
        }
        return await store.cachedNotePage(path: path) ?? page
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
