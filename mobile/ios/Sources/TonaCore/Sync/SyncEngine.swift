// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(Network)
import Network
#endif

/// Offline-first delta sync actor coordinating `OfflineWorkspaceStore`, reachability, outbox push,
/// pending upload flush, and delta pull against `tona-app`.
public actor SyncEngine {
    public let store: OfflineWorkspaceStore

    private var transport: SyncTransportProtocol?
    private var networkReachable: Bool = true
    private var manualOffline: Bool = false
    private var isSyncing: Bool = false
    private var lastErrorMessage: String?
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

    public func syncNow() async -> SyncSnapshot {
        guard isOnline else {
            await broadcastSnapshot()
            return await snapshot()
        }
        guard let activeTransport = transport else {
            await broadcastSnapshot()
            return await snapshot()
        }
        guard !isSyncing else {
            return await snapshot()
        }

        isSyncing = true
        lastErrorMessage = nil
        await broadcastSnapshot()

        do {
            // 1. Push pending outbox operations idempotently.
            let ops = await store.outbox()
            if !ops.isEmpty {
                let clientID = await store.clientID()
                let pushResp = try await activeTransport.pushSyncOps(
                    SyncPushRequest(clientID: clientID, ops: ops)
                )
                _ = try await store.recordPushResults(pushResp)
            }

            // 2. Flush queued camera scans and Share Sheet uploads.
            let uploads = await store.pendingUploads()
            for upload in uploads {
                guard let data = await store.readUploadData(id: upload.id) else { continue }
                do {
                    let doc = try await activeTransport.uploadPendingDocument(
                        filename: upload.filename,
                        data: data
                    )
                    try await store.completeUpload(id: upload.id, uploadedDocument: doc)
                } catch {
                    try? await store.recordUploadFailure(id: upload.id, message: error.localizedDescription)
                    throw error
                }
            }

            // 3. Pull delta changes since last cursor.
            let cursor = await store.syncCursor()
            let delta = try await activeTransport.pullSyncDelta(since: cursor)
            try await store.applyPullDelta(delta)
            lastErrorMessage = nil
        } catch {
            lastErrorMessage = error.localizedDescription
        }

        isSyncing = false
        await broadcastSnapshot()
        return await snapshot()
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

    public func saveNote(path: String, name: String, text: String, baseRev: String) async throws -> NotePage {
        let (page, _) = try await store.saveNoteOffline(
            path: path,
            name: name,
            text: text,
            baseRev: baseRev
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
        if isOnline, let activeTransport = transport {
            do {
                let doc = try await activeTransport.uploadPendingDocument(filename: queued.filename, data: data)
                try await store.completeUpload(id: queued.id, uploadedDocument: doc)
                await broadcastSnapshot()
                return (queued, doc)
            } catch {
                try? await store.recordUploadFailure(id: queued.id, message: error.localizedDescription)
                await broadcastSnapshot()
                return (queued, nil)
            }
        }
        return (queued, nil)
    }

    public func dismissConflictNotice(id: String) async {
        try? await store.dismissConflictNotice(id: id)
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
