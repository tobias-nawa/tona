// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Combine
import Foundation
import TonaCore

@MainActor
public final class SyncCoordinator: ObservableObject {
    @Published public private(set) var syncSnapshot: SyncSnapshot = SyncSnapshot()
    @Published public var isManualOffline: Bool
    @Published public private(set) var compatibilityStatus: CompatibilityStatus = .compatible
    @Published public private(set) var serverDevicesInfo: DevicesInfo?
    @Published public var compatibilityBannerDismissed: Bool = false

    public let offlineStore: OfflineWorkspaceStore
    public let syncEngine: SyncEngine
    public let isUITesting: Bool

    private var syncObserverTask: Task<Void, Never>?
    private var onSyncCompleted: (@MainActor () async -> Void)?
    private var shouldResetOrphanedStore: Bool

    public init(
        offlineStore: OfflineWorkspaceStore,
        syncEngine: SyncEngine,
        isUITesting: Bool,
        initialManualOffline: Bool,
        shouldResetOrphanedStore: Bool = false
    ) {
        self.offlineStore = offlineStore
        self.syncEngine = syncEngine
        self.isUITesting = isUITesting
        self.isManualOffline = initialManualOffline
        self.shouldResetOrphanedStore = shouldResetOrphanedStore
        if !isUITesting {
            ShareUploadPolicy.saveManualOffline(initialManualOffline)
        }
        startObservingSync()
    }

    public var isHostReachable: Bool { syncSnapshot.isOnline }

    public func setOnSyncCompleted(_ handler: (@MainActor () async -> Void)?) {
        onSyncCompleted = handler
    }

    public func preloadStore(allowOrphanedReset: Bool = false) async {
        if shouldResetOrphanedStore {
            shouldResetOrphanedStore = false
            if allowOrphanedReset {
                try? await offlineStore.reset()
                return
            }
        }
        await offlineStore.preload()
    }

    public func prepareLiveBootstrap(isDemoMode: Bool = false) async {
        if !isDemoMode {
            _ = await syncEngine.drainShareInbox()
        }
        await syncEngine.startReachabilityMonitoring()
    }

    public func bootstrapUITesting(chatVM: ChatViewModel, workspaceVM: WorkspaceViewModel) async {
        await seedStoreFromDemoIfNeeded()
        await syncEngine.setManualOffline(isManualOffline)
        await refreshAll(isDemoMode: false, chatVM: chatVM, workspaceVM: workspaceVM)
    }

    public func handleSceneActive(isDemoMode: Bool, workspaceVM: WorkspaceViewModel) async {
        guard !isDemoMode else { return }
        let ingested = await syncEngine.drainShareInbox()
        if !ingested.isEmpty {
            let online = await syncEngine.isOnline
            let syncedAuthoritative = await runAuthoritativeSyncIfSupported(online: online, isDemoMode: isDemoMode)
            await workspaceVM.loadDocuments(
                isOnline: online && !syncedAuthoritative,
                isDemoMode: isDemoMode
            )
        }
    }

    public func checkServerCompatibility(
        client: TonaClientProtocol,
        isDemoMode: Bool,
        shouldCommit: @MainActor () -> Bool = { true }
    ) async {
        guard !isDemoMode && !isUITesting else {
            guard shouldCommit() else { return }
            compatibilityStatus = .compatible
            return
        }
        guard await syncEngine.isOnline else { return }
        guard shouldCommit() else { return }
        guard let info = try? await client.fetchDevicesInfo() else { return }
        guard shouldCommit() else { return }
        serverDevicesInfo = info
        let evaluated = APICompatibility.evaluateCompatibility(server: info.compatibilityInfo)
        if evaluated != compatibilityStatus {
            compatibilityBannerDismissed = false
        }
        compatibilityStatus = evaluated
    }

    public func dismissCompatibilityBanner() {
        compatibilityBannerDismissed = true
    }

    public func resetCompatibility() {
        compatibilityStatus = .compatible
        serverDevicesInfo = nil
        compatibilityBannerDismissed = false
    }

    public func resetManualOffline() async {
        isManualOffline = false
        if !isUITesting {
            ShareUploadPolicy.saveManualOffline(false)
        }
        await syncEngine.setManualOffline(false)
    }

    public func resetForUnauthenticatedSession() async {
        await resetManualOffline()
        resetCompatibility()
    }

    public func attachTransport(_ transport: SyncTransportProtocol?) async {
        await syncEngine.setTransport(transport)
    }

    public func stopReachabilityMonitoring() async {
        await syncEngine.stopReachabilityMonitoring()
    }

    private var isSyncV1Supported: Bool {
        switch compatibilityStatus {
        case .compatible:
            return true
        case let .degraded(missingCapabilities):
            return !missingCapabilities.contains("sync_v1")
        case .serverUpdateRequired, .appUpdateRequired:
            return false
        }
    }

    private func runAuthoritativeSyncIfSupported(online: Bool, isDemoMode: Bool) async -> Bool {
        guard online && !isDemoMode && !isUITesting && isSyncV1Supported else {
            return false
        }
        let prevSyncDate = await offlineStore.lastSyncDate()
        let prevPullGen = await syncEngine.currentPullGeneration()
        let snap = await syncEngine.syncNow(waitIfInFlight: true)
        if snap.pullGeneration != prevPullGen {
            return true
        }
        guard let lastSync = snap.lastSyncDate else {
            return false
        }
        return snap.syncState == .synced || lastSync != prevSyncDate
    }

    public func refreshAll(isDemoMode: Bool, chatVM: ChatViewModel, workspaceVM: WorkspaceViewModel) async {
        let online = await syncEngine.isOnline
        let syncedAuthoritative = await runAuthoritativeSyncIfSupported(online: online, isDemoMode: isDemoMode)
        await chatVM.loadInitial(isOnline: online || isDemoMode, useSyncedChatList: syncedAuthoritative)
        await workspaceVM.loadAll(
            isOnline: online && !syncedAuthoritative,
            isDemoMode: isDemoMode || isUITesting
        )
    }

    public func setManualOffline(
        _ offline: Bool,
        client: TonaClientProtocol,
        isDemoMode: Bool,
        chatVM: ChatViewModel,
        workspaceVM: WorkspaceViewModel
    ) async {
        isManualOffline = offline
        if !isUITesting {
            ShareUploadPolicy.saveManualOffline(offline)
        }
        let prevSyncDate = await offlineStore.lastSyncDate()
        let prevPullGen = await syncEngine.currentPullGeneration()
        await syncEngine.setManualOffline(offline)
        let online = await syncEngine.isOnline
        var syncedAuthoritative = false
        if online {
            if isDemoMode && !isUITesting {
                _ = await syncEngine.flushDemoOutbox()
            } else {
                await checkServerCompatibility(client: client, isDemoMode: isDemoMode)
                if isSyncV1Supported {
                    let snap = await syncEngine.snapshot()
                    let pullAdvanced = snap.pullGeneration != prevPullGen
                    let dateAdvanced = snap.lastSyncDate != nil
                        && (snap.syncState == .synced || snap.lastSyncDate != prevSyncDate)
                    if pullAdvanced || dateAdvanced {
                        syncedAuthoritative = true
                    } else {
                        syncedAuthoritative = await runAuthoritativeSyncIfSupported(online: online, isDemoMode: isDemoMode)
                    }
                }
            }
        }
        await workspaceVM.loadAll(
            isOnline: online && !syncedAuthoritative,
            isDemoMode: isDemoMode || isUITesting
        )
        await chatVM.loadInitial(isOnline: online || isDemoMode, useSyncedChatList: syncedAuthoritative)
    }

    public func syncNow(
        client: TonaClientProtocol,
        isDemoMode: Bool,
        workspaceVM: WorkspaceViewModel
    ) async {
        if isDemoMode && !isUITesting {
            _ = await syncEngine.flushDemoOutbox()
            let online = await syncEngine.isOnline
            await workspaceVM.loadAll(isOnline: online, isDemoMode: true)
            return
        }
        await checkServerCompatibility(client: client, isDemoMode: isDemoMode)
        let online = await syncEngine.isOnline
        let syncedAuthoritative = await runAuthoritativeSyncIfSupported(online: online, isDemoMode: isDemoMode)
        await workspaceVM.loadAll(
            isOnline: online && !syncedAuthoritative,
            isDemoMode: isDemoMode || isUITesting
        )
    }

    public func dismissConflictNotice(id: String) async {
        await syncEngine.dismissConflictNotice(id: id)
    }

    public func seedStoreFromDemoIfNeeded() async {
        let noteEntries = OfflineDemoSeed.makeNotes().map { page, _ in
            CachedNote(path: page.path, name: page.name, text: page.text, rev: page.rev)
        }
        let chats = OfflineDemoSeed.makeChats()
        try? await offlineStore.seedIfEmpty(
            todos: OfflineDemoSeed.makeTodos(),
            notes: noteEntries,
            documents: OfflineDemoSeed.makeDocuments(),
            chats: chats.map(\.meta),
            chatDetails: chats,
            widgets: OfflineDemoSeed.makeCanvasWidgets()
        )
    }

    private func startObservingSync() {
        syncObserverTask?.cancel()
        let engine = self.syncEngine
        syncObserverTask = Task { [weak self] in
            let stream = await engine.stateStream()
            var previousSnapshot: SyncSnapshot?
            for await snap in stream {
                guard let self, !Task.isCancelled else { break }
                self.syncSnapshot = snap
                let prev = previousSnapshot
                previousSnapshot = snap
                if let prev, SyncSnapshot.shouldReloadWorkspace(from: prev, to: snap),
                   let handler = self.onSyncCompleted {
                    await handler()
                }
            }
        }
    }
}
