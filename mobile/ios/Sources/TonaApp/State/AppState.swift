// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Combine
import Foundation
import SwiftUI
import TonaCore

@MainActor
public final class AppState: ObservableObject {
    @Published public var language: AppLanguage {
        didSet {
            if !isUITesting {
                UserDefaults.standard.set(language.rawValue, forKey: AppBootstrap.PreferenceKeys.language)
            }
        }
    }
    @Published public var appearance: AppAppearance {
        didSet { UserDefaults.standard.set(appearance.rawValue, forKey: AppBootstrap.PreferenceKeys.appearance) }
    }
    @Published public var requireBiometrics: Bool {
        didSet {
            if !isUITesting {
                AppLockPolicy.saveRequireBiometrics(requireBiometrics)
            }
        }
    }

    @Published public private(set) var sessionID: UInt64 = 0

    public let auth: AuthCoordinator
    public let navigation: NavigationRouter
    public let sync: SyncCoordinator
    public let chatVM: ChatViewModel
    public let workspaceVM: WorkspaceViewModel

    private var cancellables: Set<AnyCancellable> = []
    private var sessionTransitionToken: UInt64 = 0
    private var detachedPairingToken: UInt64?
    private weak var pendingDeferredRevocationClient: TonaHTTPClient?
    private var postUnlockTask: Task<Void, Never>?

    public init(
        sessionStore: SessionStoreProtocol = KeychainSessionStore(accessGroup: nil),
        launchArguments: [String] = ProcessInfo.processInfo.arguments
    ) {
        let uiTesting = launchArguments.contains("--ui-testing")
        let uiTestingOffline = launchArguments.contains("--ui-testing-offline")

        self.language = AppBootstrap.resolveInitialLanguage(arguments: launchArguments, uiTesting: uiTesting)
        self.appearance = UserDefaults.standard
            .string(forKey: AppBootstrap.PreferenceKeys.appearance)
            .flatMap(AppAppearance.init) ?? .system
        self.requireBiometrics = uiTesting ? false : AppLockPolicy.loadAndSyncRequireBiometrics()

        let setup = AppBootstrap.buildInitialSetup(
            sessionStore: sessionStore, uiTesting: uiTesting, uiTestingOffline: uiTestingOffline
        )
        let authCoordinator = AuthCoordinator(
            sessionStore: sessionStore, initialClient: setup.client,
            showOnboarding: setup.showOnboarding, isDemoMode: setup.isDemoMode
        )
        self.auth = authCoordinator
        self.navigation = NavigationRouter()
        self.sync = SyncCoordinator(
            offlineStore: setup.offlineStore, syncEngine: setup.syncEngine, isUITesting: uiTesting,
            initialManualOffline: setup.isManualOffline, shouldResetOrphanedStore: setup.shouldResetOrphanedStore
        )
        self.chatVM = ChatViewModel(client: setup.client, offlineStore: setup.offlineStore)
        self.workspaceVM = WorkspaceViewModel(
            client: setup.client, offlineStore: setup.offlineStore, syncEngine: setup.syncEngine,
            isSessionActive: { [weak authCoordinator] in
                !(authCoordinator?.showOnboarding ?? true)
            }
        )

        self.auth.applyColdLaunchLockIfNeeded(requireBiometrics: self.requireBiometrics, isUITesting: uiTesting)
        forwardCoordinatorChanges()
        attachAuthRevokedHandler(to: setup.client)
        chatVM.setOnChatEvicted { [weak self] id in self?.workspaceVM.removeSearchHit(kind: "chat", src: id) }
        sync.setOnSyncCompleted { [weak self] in await self?.handleBackgroundSyncCompleted() }
    }

    public var offlineStore: OfflineWorkspaceStore { sync.offlineStore }
    public var syncEngine: SyncEngine { sync.syncEngine }
    public var lockManager: BiometricLockManager { auth.lockManager }
    public var bonjour: BonjourBrowser { auth.bonjour }
    public var isUITesting: Bool { sync.isUITesting }

    public var selectedTab: AppTab { get { navigation.selectedTab } set { navigation.selectedTab = newValue } }
    public var showOnboarding: Bool { get { auth.showOnboarding } set { auth.showOnboarding = newValue } }
    public var pendingDocumentID: String? { get { navigation.pendingDocumentID } set { navigation.pendingDocumentID = newValue } }
    public var pendingNotePath: String? { get { navigation.pendingNotePath } set { navigation.pendingNotePath = newValue } }

    public var isDemoMode: Bool { auth.isDemoMode }
    public var canDismissOnboarding: Bool { auth.canDismissOnboarding }
    public var hasActivePairedSession: Bool { auth.hasActivePairedSession }
    public var toastMessage: String? { navigation.toastMessage }
    public var pairingError: String? { auth.pairingError }
    public var isPairing: Bool { auth.isPairing }
    public var isRevokingAll: Bool { auth.isRevokingAll }
    public var revokeAllError: String? { auth.revokeAllError }
    public var pendingPairingRequest: PendingPairingRequest? { auth.pendingPairingRequest }
    public var syncSnapshot: SyncSnapshot { sync.syncSnapshot }
    public var isManualOffline: Bool { sync.isManualOffline }
    public var compatibilityStatus: CompatibilityStatus { sync.compatibilityStatus }
    public var serverDevicesInfo: DevicesInfo? { sync.serverDevicesInfo }
    public var compatibilityBannerDismissed: Bool { sync.compatibilityBannerDismissed }

    public var currentClient: TonaClientProtocol { auth.client }
    public var serverEndpoint: ServerEndpoint { auth.serverEndpoint }
    public var isHostReachable: Bool { sync.isHostReachable }
    public var hasPersistentDeviceToken: Bool { auth.hasPersistentDeviceToken }
    public var biometricUnlockLabel: String { auth.biometricUnlockLabel { t($0) } }

    public var preferredColorScheme: ColorScheme? {
        switch appearance {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }

    public func t(_ key: String) -> String { L10n.t(key, language: language) }
    public func t(_ key: String, args: [String: String]) -> String { L10n.t(key, language: language, args: args) }
    public func tf(_ key: String, count: Int) -> String { L10n.count(key, count, language: language) }

    public func bootstrap() async {
        let token = sessionTransitionToken
        await sync.preloadStore(allowOrphanedReset: AppBootstrap.shouldResetOrphanedOfflineStore(auth: auth, isUITesting: isUITesting))
        guard sessionTransitionToken == token else { return }
        if !isUITesting {
            let baseDir = await offlineStore.directoryURL
            guard sessionTransitionToken == token else { return }
            Task.detached(priority: .utility) {
                OfflineWorkspaceStore.pruneStaleShareStaging(baseDirectory: baseDir)
            }
        }
        guard !showOnboarding, !lockManager.isLocked else { return }

        if isUITesting {
            await sync.bootstrapUITesting(chatVM: chatVM, workspaceVM: workspaceVM)
            return
        }

        if !isDemoMode && auth.sessionStore.load() == nil {
            guard sessionTransitionToken == token else { return }
            await handleAuthRevoked()
            return
        }

        if !isDemoMode {
            await sync.prepareLiveBootstrap(isDemoMode: false)
            guard sessionTransitionToken == token else { return }
            if isHostReachable {
                let verified = await auth.verifySessionIfNeeded(
                    isHostReachable: true,
                    offlineStore: offlineStore,
                    shouldCommit: { [weak self] in
                        self?.sessionTransitionToken == token
                    }
                )
                guard sessionTransitionToken == token else { return }
                guard verified else {
                    await handleAuthRevoked()
                    return
                }
                await checkServerCompatibility()
                guard sessionTransitionToken == token else { return }
            }
        }
        guard sessionTransitionToken == token else { return }
        await refreshAll()
    }

    public func handleSceneActive() async {
        guard !lockManager.isLocked, !isUITesting else { return }
        if PairingPolicy.shouldRevokeMissingSession(
            isDemoMode: isDemoMode, isLocked: lockManager.isLocked, isPairing: auth.isPairing,
            isUITesting: isUITesting, isStoredSessionMissing: auth.sessionStore.load() == nil
        ) {
            await handleAuthRevoked()
            return
        }
        guard !showOnboarding else { return }
        await sync.handleSceneActive(isDemoMode: isDemoMode, workspaceVM: workspaceVM)
    }

    public func checkServerCompatibility() async {
        let token = sessionTransitionToken
        await sync.checkServerCompatibility(
            client: auth.client,
            isDemoMode: isDemoMode,
            shouldCommit: { [weak self] in
                self?.sessionTransitionToken == token
            }
        )
    }

    public func dismissCompatibilityBanner() { sync.dismissCompatibilityBanner() }
    public func refreshAll() async { await sync.refreshAll(isDemoMode: isDemoMode, chatVM: chatVM, workspaceVM: workspaceVM) }

    private func beginSessionTransition() -> UInt64 {
        sessionTransitionToken &+= 1
        return sessionTransitionToken
    }

    public func enterOfflineDemo() async {
        guard !isPairing else { return }
        let token = beginSessionTransition()
        if let outgoingHTTP = auth.client as? TonaHTTPClient {
            outgoingHTTP.detach(invalidateSession: false)
        }
        workspaceVM.invalidateSession()
        chatVM.invalidateSession()
        await sync.stopReachabilityMonitoring()
        guard sessionTransitionToken == token else { return }
        await sync.attachTransport(nil)
        guard sessionTransitionToken == token else { return }
        await sync.resetManualOffline()
        guard sessionTransitionToken == token else { return }
        sync.resetCompatibility()
        let demo = await auth.enterOfflineDemo(offlineStore: offlineStore)
        guard sessionTransitionToken == token else { return }
        switchClient(to: demo, isDemo: true, isActiveDemo: true)
        await sync.seedStoreFromDemoIfNeeded()
        guard sessionTransitionToken == token else { return }
        auth.showOnboarding = false
        navigation.resetToChat()
        await refreshAll()
    }

    public func handleIncomingPairingURL(_ url: URL) {
        auth.handleIncomingPairingURL(url, lockedNotice: t("pairing.lockedNotice"), showToast: { showToast($0) })
    }

    public func confirmPendingPairing() async {
        guard let request = auth.confirmPendingPairingRequest() else { return }
        await requestPair(rawURL: request.rawURL)
    }

    public func confirmPendingPairing(_ request: PendingPairingRequest) async {
        guard let confirmed = auth.confirmPendingPairingRequest(request) else { return }
        await requestPair(rawURL: confirmed.rawURL)
    }
    public func cancelPendingPairing() { auth.cancelPendingPairing() }

    public func unlockBiometrics() async {
        let unlocked = await auth.unlockBiometrics(
            reason: biometricUnlockLabel,
            lockedNotice: t("pairing.lockedNotice"),
            showToast: { showToast($0) }
        )
        guard unlocked else { return }
        postUnlockTask?.cancel()
        postUnlockTask = Task { @MainActor [weak self] in
            await self?.completePostUnlockBootstrap()
        }
        await postUnlockTask?.value
    }

    private func completePostUnlockBootstrap() async {
        if PairingPolicy.shouldRevokeMissingSession(
            isDemoMode: isDemoMode, isLocked: lockManager.isLocked, isPairing: auth.isPairing,
            isUITesting: isUITesting, isStoredSessionMissing: auth.sessionStore.load() == nil
        ) {
            await handleAuthRevoked()
            return
        }
        await bootstrap()
    }

    public func pair(rawURL: String, serverName: String? = nil) async {
        guard !lockManager.isLocked else { return }
        let token = beginSessionTransition()
        guard let outcome = await auth.pair(
            rawURL: rawURL,
            serverName: serverName,
            offlineStore: offlineStore,
            shouldCommit: { [weak self] in
                self?.sessionTransitionToken == token
            },
            beforeCommit: { [weak self] in
                guard let self, self.sessionTransitionToken == token else { return }
                self.detachedPairingToken = token
                self.pendingDeferredRevocationClient = nil
                if let outgoingHTTP = self.auth.client as? TonaHTTPClient {
                    outgoingHTTP.detach(invalidateSession: false)
                }
                self.workspaceVM.invalidateSession()
                self.chatVM.invalidateSession()
                await self.sync.stopReachabilityMonitoring()
                guard self.sessionTransitionToken == token else { return }
                await self.sync.attachTransport(nil)
            }
        ) else {
            let didDetach = detachedPairingToken == token
            if didDetach { detachedPairingToken = nil }
            if PairingPolicy.shouldRollbackFailedPairingCommit(
                didRunBeforeCommit: didDetach,
                isCurrentTransition: sessionTransitionToken == token
            ) {
                await rollbackFailedPairingCommit(token: token)
            } else {
                await flushDeferredRevocationIfNeeded()
            }
            return
        }
        if detachedPairingToken == token { detachedPairingToken = nil }
        pendingDeferredRevocationClient = nil
        guard sessionTransitionToken == token else {
            outcome.client.detach()
            return
        }
        await sync.resetManualOffline()
        guard sessionTransitionToken == token else {
            outcome.client.detach()
            return
        }
        sync.resetCompatibility()
        switchClient(to: outcome.client, isDemo: false)
        await sync.attachTransport(outcome.client)
        guard sessionTransitionToken == token else { return }
        auth.showOnboarding = false
        navigation.resetToChat()
        showToast(t("pairing.pairedToast", args: [
            "name": outcome.session.serverName,
            "host": serverEndpoint.hostDisplay,
        ]))
        if !isUITesting {
            await sync.prepareLiveBootstrap()
            guard sessionTransitionToken == token else { return }
        }
        await checkServerCompatibility()
        guard sessionTransitionToken == token else { return }
        await refreshAll()
    }

    public func signOut(revokeAll: Bool) async {
        if revokeAll && !isDemoMode {
            guard !auth.isRevokingAll else { return }
            let preToken = sessionTransitionToken
            let confirmed = await auth.confirmRevokeAllSessions(outgoingClient: auth.client)
            guard sessionTransitionToken == preToken else { return }
            guard confirmed else {
                let message = t("settings.revokeAllFailed")
                auth.revokeAllError = message
                showToast(message)
                return
            }
        }
        let token = beginSessionTransition()
        let outgoingClient = auth.client
        if let outgoingHTTP = outgoingClient as? TonaHTTPClient {
            _ = outgoingHTTP.adoptLatestMatchingSessionFromStore(from: auth.sessionStore)
            outgoingHTTP.setOnAuthRevoked(nil)
            outgoingHTTP.detach(invalidateSession: false)
        }
        workspaceVM.invalidateSession()
        chatVM.invalidateSession()
        let wasDemoMode = isDemoMode
        let wasReachable = isHostReachable
        await sync.stopReachabilityMonitoring()
        guard sessionTransitionToken == token else { return }
        await sync.attachTransport(nil)
        guard sessionTransitionToken == token else { return }
        await sync.resetManualOffline()
        guard sessionTransitionToken == token else { return }
        sync.resetCompatibility()
        await auth.signOut(
            outgoingClient: outgoingClient,
            wasDemoMode: wasDemoMode || revokeAll,
            revokeAll: false,
            isHostReachable: wasReachable,
            offlineStore: offlineStore
        )
        guard sessionTransitionToken == token else { return }
        let demo = OfflineDemoClient()
        switchClient(to: demo, isDemo: true)
        auth.showOnboarding = true
        showToast(t(revokeAll ? "settings.revokedAllToast" : "settings.signedOutToast"))
    }

    public func setManualOffline(_ offline: Bool) async {
        await sync.setManualOffline(offline, client: auth.client, isDemoMode: isDemoMode, chatVM: chatVM, workspaceVM: workspaceVM)
    }

    public func syncNow() async { await sync.syncNow(client: auth.client, isDemoMode: isDemoMode, workspaceVM: workspaceVM) }

    public func dismissOnboarding() {
        guard !auth.isPairing else { return }
        if PairingPolicy.shouldRevokeMissingSession(
            isDemoMode: isDemoMode, isLocked: lockManager.isLocked, isPairing: auth.isPairing,
            isUITesting: isUITesting, isStoredSessionMissing: auth.sessionStore.load() == nil
        ) {
            Task { await handleAuthRevoked() }
            return
        }
        auth.dismissOnboarding()
    }
    public func dismissConflictNotice(id: String) async { await sync.dismissConflictNotice(id: id) }
    public func openDocument(id: String) { navigation.openDocument(id: id) }
    public func openNote(path: String) { navigation.openNote(path: NotePage.stripLineFragment(path)) }
    public func openChat(id: String) { navigation.openChat(id: id, isOnline: isHostReachable || isDemoMode, chatVM: chatVM) }
    public func showToast(_ message: String) { navigation.showToast(message) }
    public func askInChat(prompt: String) {
        navigation.askInChat(prompt: prompt, isHostReachable: isHostReachable, offlineNotice: t("hostOnly.notice"), chatVM: chatVM)
    }

    private func rollbackFailedPairingCommit(token: UInt64) async {
        guard sessionTransitionToken == token else { return }
        await sync.resetForUnauthenticatedSession()
        guard sessionTransitionToken == token else { return }
        switchClient(to: OfflineDemoClient(), isDemo: true)
        auth.showOnboarding = true
    }

    private func switchClient(to newClient: TonaClientProtocol, isDemo: Bool, isActiveDemo: Bool = false) {
        pendingDeferredRevocationClient = nil
        sessionID &+= 1
        navigation.resetToChat()
        if !isDemo {
            attachAuthRevokedHandler(to: newClient)
        }
        auth.replaceClient(with: newClient, isDemo: isDemo, isActiveDemo: isActiveDemo)
        chatVM.replaceClient(newClient)
        workspaceVM.replaceClient(newClient)
    }

    private func handleBackgroundSyncCompleted() async {
        guard !showOnboarding, !lockManager.isLocked, !isPairing else { return }
        await workspaceVM.loadAll(isOnline: false, isDemoMode: isDemoMode || isUITesting)
        guard !showOnboarding, !lockManager.isLocked, !isPairing else { return }
        await chatVM.reloadCachedChatList(isOnline: isHostReachable && !isDemoMode && !isUITesting)
    }

    private func attachAuthRevokedHandler(to client: TonaClientProtocol) {
        guard let httpClient = client as? TonaHTTPClient else { return }
        httpClient.setOnAuthRevoked { [weak self, weak httpClient] in
            await self?.handleClientAuthRevoked(httpClient)
        }
    }

    private func handleClientAuthRevoked(_ revokedClient: TonaHTTPClient?) async {
        guard let revokedClient,
              let activeHTTP = auth.client as? TonaHTTPClient,
              activeHTTP === revokedClient else {
            return
        }
        if auth.isPairing {
            pendingDeferredRevocationClient = revokedClient
            return
        }
        await handleAuthRevoked()
    }

    private func flushDeferredRevocationIfNeeded() async {
        guard !auth.isPairing,
              let deferredClient = pendingDeferredRevocationClient else {
            return
        }
        pendingDeferredRevocationClient = nil
        if let activeHTTP = auth.client as? TonaHTTPClient, activeHTTP === deferredClient {
            await handleAuthRevoked()
        }
    }

    private func handleAuthRevoked() async {
        pendingDeferredRevocationClient = nil
        let token = beginSessionTransition()
        if let outgoingHTTP = auth.client as? TonaHTTPClient {
            outgoingHTTP.detach()
        }
        workspaceVM.invalidateSession()
        chatVM.invalidateSession()
        await sync.stopReachabilityMonitoring()
        guard sessionTransitionToken == token else { return }
        await sync.attachTransport(nil)
        guard sessionTransitionToken == token else { return }
        await sync.resetManualOffline()
        guard sessionTransitionToken == token else { return }
        sync.resetCompatibility()
        let demo = await auth.clearRevokedSession(offlineStore: offlineStore)
        guard sessionTransitionToken == token else { return }
        switchClient(to: demo, isDemo: true)
        auth.showOnboarding = true
    }

    private func forwardCoordinatorChanges() {
        auth.objectWillChange
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)
        navigation.objectWillChange
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)
        sync.objectWillChange
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)
    }
}
