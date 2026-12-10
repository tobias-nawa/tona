// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Combine
import Foundation
import SwiftUI
import TonaCore
#if canImport(UIKit)
import UIKit
#endif

public enum AppTab: String, CaseIterable, Identifiable, Hashable {
    case chat
    case todos
    case docs
    case notes
    case settings

    public var id: String { rawValue }
}

@MainActor
public final class AppState: ObservableObject {
    @Published public var selectedTab: AppTab = .chat
    @Published public var showOnboarding: Bool = true
    @Published public var isDemoMode: Bool = false
    @Published public var language: AppLanguage {
        didSet {
            if !isUITesting {
                UserDefaults.standard.set(language.rawValue, forKey: Keys.language)
            }
        }
    }
    @Published public var appearance: AppAppearance {
        didSet { UserDefaults.standard.set(appearance.rawValue, forKey: Keys.appearance) }
    }
    @Published public var requireBiometrics: Bool {
        didSet { UserDefaults.standard.set(requireBiometrics, forKey: Keys.biometrics) }
    }
    @Published public var toastMessage: String?
    @Published public var pairingError: String?
    @Published public var isPairing: Bool = false
    @Published public var pendingPairingRequest: PendingPairingRequest?

    @Published public var syncSnapshot: SyncSnapshot = SyncSnapshot()
    @Published public var isManualOffline: Bool = false
    @Published public var compatibilityStatus: CompatibilityStatus = .compatible
    @Published public var serverDevicesInfo: DevicesInfo?
    @Published public var compatibilityBannerDismissed: Bool = false

    @Published public var pendingDocumentID: String?
    @Published public var pendingNotePath: String?

    public let offlineStore: OfflineWorkspaceStore
    public let syncEngine: SyncEngine
    public let chatVM: ChatViewModel
    public let workspaceVM: WorkspaceViewModel
    public let lockManager = BiometricLockManager()
    public let bonjour = BonjourBrowser()
    public let isUITesting: Bool

    private let sessionStore: SessionStoreProtocol
    private var client: TonaClientProtocol
    private var toastTask: Task<Void, Never>?
    private var syncObserverTask: Task<Void, Never>?
    private var bonjourCancellable: AnyCancellable?
    private var deferredDeepLinkURL: URL?

    private enum Keys {
        static let language = "tona.mobile.language"
        static let appearance = "tona.mobile.appearance"
        static let biometrics = "tona.mobile.biometrics"
    }

    public init(
        sessionStore: SessionStoreProtocol = KeychainSessionStore(
            accessGroup: KeychainSessionStore.resolvedAccessGroup()
        ),
        launchArguments: [String] = ProcessInfo.processInfo.arguments
    ) {
        self.sessionStore = sessionStore
        let uiTesting = launchArguments.contains("--ui-testing")
        let uiTestingOffline = launchArguments.contains("--ui-testing-offline")
        self.isUITesting = uiTesting

        let resolvedLang = Self.resolveInitialLanguage(arguments: launchArguments, uiTesting: uiTesting)
        let savedAppearance = UserDefaults.standard.string(forKey: Keys.appearance).flatMap(AppAppearance.init) ?? .system
        self.language = resolvedLang
        self.appearance = savedAppearance
        self.requireBiometrics = uiTesting ? false : UserDefaults.standard.bool(forKey: Keys.biometrics)

        if uiTesting {
            let tempDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("tona-uitest-\(UUIDv7.generate())", isDirectory: true)
            let store = OfflineWorkspaceStore(directoryURL: tempDir)
            let mockTransport = MockSyncTransport.seededForTesting()
            self.offlineStore = store
            self.syncEngine = SyncEngine(store: store, transport: mockTransport, initialOffline: uiTestingOffline)
            self.isManualOffline = uiTestingOffline
            self.client = OfflineDemoClient()
            self.showOnboarding = false
            self.isDemoMode = false
        } else {
            let store = OfflineWorkspaceStore()
            self.offlineStore = store
            if let existing = sessionStore.load() {
                let httpClient = TonaHTTPClient(pairedSession: existing, sessionStore: sessionStore)
                self.client = httpClient
                self.syncEngine = SyncEngine(store: store, transport: httpClient, initialOffline: false)
                self.showOnboarding = false
                self.isDemoMode = false
            } else {
                self.client = OfflineDemoClient()
                self.syncEngine = SyncEngine(store: store, transport: nil, initialOffline: false)
                self.showOnboarding = true
                self.isDemoMode = true
            }
        }

        self.chatVM = ChatViewModel(client: self.client, offlineStore: self.offlineStore)
        self.workspaceVM = WorkspaceViewModel(
            client: self.client,
            offlineStore: self.offlineStore,
            syncEngine: self.syncEngine
        )

        if AppLockPolicy.shouldLockOnColdLaunch(
            hasExistingSession: !self.showOnboarding && !self.isDemoMode,
            requireBiometrics: self.requireBiometrics,
            isUITesting: uiTesting
        ) {
            self.lockManager.lockIfRequired(enabled: true)
        }

        self.bonjourCancellable = self.bonjour.objectWillChange.sink { [weak self] _ in
            self?.objectWillChange.send()
        }
        startObservingSync()
    }

    public var currentClient: TonaClientProtocol { client }
    public var serverEndpoint: ServerEndpoint { client.serverEndpoint }
    public var isHostReachable: Bool { syncSnapshot.isOnline }
    public var hasPersistentDeviceToken: Bool {
        guard let http = client as? TonaHTTPClient else { return false }
        return !(http.currentSession.deviceToken ?? "").isEmpty
    }

    public var preferredColorScheme: ColorScheme? {
        switch appearance {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }

    public func t(_ key: String) -> String {
        L10n.t(key, language: language)
    }

    public func t(_ key: String, args: [String: String]) -> String {
        L10n.t(key, language: language, args: args)
    }

    public func tf(_ key: String, count: Int) -> String {
        L10n.count(key, count, language: language)
    }

    public func bootstrap() async {
        await offlineStore.preload()
        guard !showOnboarding else { return }
        guard !lockManager.isLocked else { return }

        if isUITesting {
            await seedStoreFromDemoIfNeeded()
            await syncEngine.setManualOffline(isManualOffline)
            await refreshAll()
            return
        }

        _ = await syncEngine.drainShareInbox()
        await syncEngine.startReachabilityMonitoring()
        if !isDemoMode && isHostReachable {
            if let ok = try? await client.verifySession(), !ok {
                showOnboarding = true
                return
            }
            await checkServerCompatibility()
        }
        await refreshAll()
    }

    public func handleSceneActive() async {
        guard !showOnboarding, !lockManager.isLocked, !isUITesting else { return }
        let ingested = await syncEngine.drainShareInbox()
        if !ingested.isEmpty {
            let online = await syncEngine.isOnline
            if online && !isDemoMode {
                _ = await syncEngine.syncNow()
            }
            await workspaceVM.loadDocuments(isOnline: online, isDemoMode: isDemoMode)
        }
    }

    public func checkServerCompatibility() async {
        guard !isDemoMode && !isUITesting else {
            compatibilityStatus = .compatible
            return
        }
        guard await syncEngine.isOnline else { return }
        guard let info = try? await client.fetchDevicesInfo() else { return }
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

    public func refreshAll() async {
        let online = await syncEngine.isOnline
        if online && !isDemoMode {
            _ = await syncEngine.syncNow()
        }
        await chatVM.loadInitial(isOnline: online || isDemoMode)
        await workspaceVM.loadAll(isOnline: online, isDemoMode: isDemoMode || isUITesting)
    }

    public func enterOfflineDemo() async {
        let demo = OfflineDemoClient()
        switchClient(to: demo, isDemo: true)
        compatibilityStatus = .compatible
        serverDevicesInfo = nil
        compatibilityBannerDismissed = false
        await syncEngine.setTransport(nil)
        await seedStoreFromDemoIfNeeded()
        showOnboarding = false
        selectedTab = .chat
        await refreshAll()
    }

    /// Stages incoming `tona://` deep links for explicit user confirmation instead of auto-pairing.
    public func handleIncomingPairingURL(_ url: URL) {
        if lockManager.isLocked {
            deferredDeepLinkURL = url
            showToast(t("pairing.lockedNotice"))
            return
        }
        let existing = sessionStore.load()
        do {
            let staged = try PairingPolicy.stageDeepLink(
                url.absoluteString,
                isLocked: lockManager.isLocked,
                existingSession: existing
            )
            pendingPairingRequest = staged
        } catch {
            pairingError = error.localizedDescription
            showToast(error.localizedDescription)
        }
    }

    public func confirmPendingPairing() async {
        guard let request = pendingPairingRequest else { return }
        pendingPairingRequest = nil
        await pair(rawURL: request.rawURL)
    }

    public func cancelPendingPairing() {
        pendingPairingRequest = nil
    }

    public var biometricUnlockLabel: String {
        switch lockManager.biometryDisplayType() {
        case .faceID: return t("lock.unlock")
        case .touchID: return t("lock.unlockTouchId")
        case .passcode: return t("lock.unlockPasscode")
        }
    }

    public func unlockBiometrics() async {
        let unlocked = await lockManager.unlock(reason: biometricUnlockLabel)
        guard unlocked else { return }
        if let deferred = deferredDeepLinkURL {
            deferredDeepLinkURL = nil
            handleIncomingPairingURL(deferred)
        }
        await bootstrap()
    }

    public func pair(rawURL: String, serverName: String? = nil) async {
        isPairing = true
        pairingError = nil
        defer { isPairing = false }

        let wasDemoMode = isDemoMode
        let previousBaseURL = (client as? TonaHTTPClient)?.currentSession.baseURL ?? sessionStore.load()?.baseURL

        do {
            #if canImport(UIKit)
            let deviceName = UIDevice.current.name
            #else
            let deviceName = "Tona iOS"
            #endif
            let session = try await PairingPolicy.pairVerified(
                rawURL: rawURL,
                serverName: serverName,
                deviceName: deviceName,
                sessionStore: sessionStore
            )
            if PairingPolicy.shouldResetOfflineStore(
                wasDemoMode: wasDemoMode,
                previousBaseURL: previousBaseURL,
                newBaseURL: session.baseURL
            ) {
                try? await offlineStore.reset()
            }
            let httpClient = TonaHTTPClient(pairedSession: session, sessionStore: sessionStore)
            switchClient(to: httpClient, isDemo: false)
            await syncEngine.setTransport(httpClient)
            showOnboarding = false
            selectedTab = .chat
            showToast(t("pairing.pairedToast", args: [
                "name": session.serverName,
                "host": serverEndpoint.hostDisplay,
            ]))
            await checkServerCompatibility()
            await refreshAll()
        } catch {
            pairingError = error.localizedDescription
        }
    }

    public func signOut(revokeAll: Bool) async {
        if !isDemoMode && isHostReachable {
            if revokeAll {
                _ = try? await client.revokeAllSessions()
            } else {
                try? await client.signOut()
            }
        }
        try? sessionStore.clear()
        try? await offlineStore.reset()
        compatibilityStatus = .compatible
        serverDevicesInfo = nil
        compatibilityBannerDismissed = false
        await syncEngine.stopReachabilityMonitoring()
        let demo = OfflineDemoClient()
        switchClient(to: demo, isDemo: true)
        await syncEngine.setTransport(nil)
        showOnboarding = true
        showToast(t(revokeAll ? "settings.revokedAllToast" : "settings.signedOutToast"))
    }

    public func setManualOffline(_ offline: Bool) async {
        isManualOffline = offline
        await syncEngine.setManualOffline(offline)
        let online = await syncEngine.isOnline
        if online {
            if isDemoMode && !isUITesting {
                _ = await syncEngine.flushDemoOutbox()
            } else {
                await checkServerCompatibility()
            }
        }
        await workspaceVM.loadAll(isOnline: online, isDemoMode: isDemoMode || isUITesting)
        await chatVM.loadInitial(isOnline: online || isDemoMode)
    }

    public func syncNow() async {
        if isDemoMode && !isUITesting {
            _ = await syncEngine.flushDemoOutbox()
            let online = await syncEngine.isOnline
            await workspaceVM.loadAll(isOnline: online, isDemoMode: true)
            return
        }
        await checkServerCompatibility()
        _ = await syncEngine.syncNow()
        let online = await syncEngine.isOnline
        await workspaceVM.loadAll(isOnline: online, isDemoMode: isDemoMode || isUITesting)
    }

    public func dismissConflictNotice(id: String) async {
        await syncEngine.dismissConflictNotice(id: id)
    }

    public func openDocument(id: String) {
        pendingDocumentID = id
        selectedTab = .docs
    }

    public func openNote(path: String) {
        pendingNotePath = path
        selectedTab = .notes
    }

    public func openChat(id: String) {
        selectedTab = .chat
        let online = isHostReachable || isDemoMode
        Task { await chatVM.selectChat(id: id, isOnline: online) }
    }

    public func askInChat(prompt: String) {
        guard isHostReachable else {
            showToast(t("hostOnly.notice"))
            return
        }
        selectedTab = .chat
        Task { await chatVM.sendMessage(prompt, isOnline: true) }
    }

    public func showToast(_ message: String) {
        toastTask?.cancel()
        toastMessage = message
        toastTask = Task {
            try? await Task.sleep(nanoseconds: 2_800_000_000)
            if !Task.isCancelled {
                toastMessage = nil
            }
        }
    }

    private func switchClient(to newClient: TonaClientProtocol, isDemo: Bool) {
        self.client = newClient
        self.isDemoMode = isDemo
        chatVM.replaceClient(newClient)
        workspaceVM.replaceClient(newClient)
    }

    private func startObservingSync() {
        syncObserverTask?.cancel()
        let engine = self.syncEngine
        syncObserverTask = Task { [weak self] in
            let stream = await engine.stateStream()
            for await snap in stream {
                guard let self, !Task.isCancelled else { break }
                self.syncSnapshot = snap
            }
        }
    }

    private func seedStoreFromDemoIfNeeded() async {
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

    private static func resolveInitialLanguage(arguments: [String], uiTesting: Bool) -> AppLanguage {
        if let idx = arguments.firstIndex(of: "--ui-testing-locale"), idx + 1 < arguments.count {
            let code = arguments[idx + 1].lowercased()
            if let parsed = AppLanguage(rawValue: code) {
                return parsed
            }
        }
        if uiTesting {
            return .en
        }
        if let saved = UserDefaults.standard.string(forKey: Keys.language),
           let parsed = AppLanguage(rawValue: saved) {
            return parsed
        }
        return L10n.systemDefault()
    }
}
