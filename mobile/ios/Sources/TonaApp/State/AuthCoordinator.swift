// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Combine
import Foundation
import TonaCore
#if canImport(UIKit)
import UIKit
#endif

public struct PairingOutcome {
    public let client: TonaHTTPClient
    public let session: PairedSession

    public init(client: TonaHTTPClient, session: PairedSession) {
        self.client = client
        self.session = session
    }
}

@MainActor
public final class AuthCoordinator: ObservableObject {
    @Published public var showOnboarding: Bool
    @Published public var isDemoMode: Bool
    @Published public private(set) var hasActiveDemoSession: Bool = false
    @Published public var pairingError: String?
    @Published public var isPairing: Bool = false
    @Published public var isRevokingAll: Bool = false
    @Published public var revokeAllError: String?
    @Published public var pendingPairingRequest: PendingPairingRequest?
    @Published public var pendingLossPairing: PendingLossPairing?

    public private(set) var client: TonaClientProtocol
    public let lockManager: BiometricLockManager
    public let bonjour: BonjourBrowser
    public let sessionStore: SessionStoreProtocol

    private var deferredDeepLinkURL: URL?
    private var pairingAttemptID: UInt64 = 0
    private var cancellables: Set<AnyCancellable> = []

    public init(
        sessionStore: SessionStoreProtocol,
        initialClient: TonaClientProtocol,
        showOnboarding: Bool,
        isDemoMode: Bool,
        lockManager: BiometricLockManager? = nil,
        bonjour: BonjourBrowser? = nil
    ) {
        let resolvedLock = lockManager ?? BiometricLockManager()
        let resolvedBonjour = bonjour ?? BonjourBrowser()
        self.sessionStore = sessionStore
        self.client = initialClient
        self.showOnboarding = showOnboarding
        self.isDemoMode = isDemoMode
        self.lockManager = resolvedLock
        self.bonjour = resolvedBonjour

        resolvedBonjour.objectWillChange
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)
        resolvedLock.objectWillChange
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)
    }

    public var serverEndpoint: ServerEndpoint { client.serverEndpoint }

    public var hasPersistentDeviceToken: Bool {
        guard let http = client as? TonaHTTPClient else { return false }
        return !(http.currentSession.deviceToken ?? "").isEmpty
    }

    public var canDismissOnboarding: Bool {
        !isDemoMode || hasActiveDemoSession
    }

    public var hasActivePairedSession: Bool {
        !isDemoMode
    }

    public func dismissOnboarding() {
        guard canDismissOnboarding, !isPairing else { return }
        pairingError = nil
        showOnboarding = false
    }

    public func replaceClient(with newClient: TonaClientProtocol, isDemo: Bool, isActiveDemo: Bool = false) {
        client = newClient
        isDemoMode = isDemo
        hasActiveDemoSession = isDemo && isActiveDemo
        revokeAllError = nil
    }

    public func applyColdLaunchLockIfNeeded(requireBiometrics: Bool, isUITesting: Bool) {
        if AppLockPolicy.shouldLockOnColdLaunch(
            hasExistingSession: !showOnboarding && !isDemoMode,
            requireBiometrics: requireBiometrics,
            isUITesting: isUITesting
        ) {
            lockManager.lockIfRequired(enabled: true)
        }
    }

    public func verifySessionIfNeeded(
        isHostReachable: Bool,
        offlineStore: OfflineWorkspaceStore? = nil,
        shouldCommit: @MainActor () -> Bool = { true }
    ) async -> Bool {
        guard !isDemoMode && isHostReachable else { return true }
        let verifiedClient = client
        let verifiedSession = (verifiedClient as? TonaHTTPClient)?.currentSession ?? sessionStore.load()
        let verifiedBaseURL = verifiedSession?.baseURL.absoluteString
        let verifiedDeviceID = verifiedSession?.deviceID
        if let ok = try? await verifiedClient.verifySession(), !ok {
            guard shouldCommit() else { return true }
            if let verifiedBaseURL {
                if let offlineStore {
                    let cleared = await PairingPolicy.clearSessionAndWorkspaceIfMatching(
                        sessionStore: sessionStore,
                        offlineStore: offlineStore,
                        expectedBaseURL: verifiedBaseURL,
                        expectedDeviceID: verifiedDeviceID
                    )
                    guard cleared, shouldCommit() else { return true }
                } else {
                    let cleared = (try? sessionStore.clearIfMatching(
                        baseURL: verifiedBaseURL,
                        deviceID: verifiedDeviceID
                    )) ?? false
                    if !cleared && sessionStore.load() != nil {
                        return true
                    }
                }
            } else if let offlineStore {
                await PairingPolicy.clearSessionAndWorkspace(
                    sessionStore: sessionStore,
                    offlineStore: offlineStore
                )
            } else {
                try? sessionStore.clear()
            }
            guard shouldCommit() else { return true }
            showOnboarding = true
            return false
        }
        return true
    }

    public func enterOfflineDemo(offlineStore: OfflineWorkspaceStore) async -> OfflineDemoClient {
        await PairingPolicy.revokeSupersededSession(outgoingClient: isDemoMode ? nil : client)
        await PairingPolicy.clearSessionAndWorkspace(
            sessionStore: sessionStore,
            offlineStore: offlineStore
        )
        return OfflineDemoClient()
    }

    public func clearRevokedSession(offlineStore: OfflineWorkspaceStore) async -> OfflineDemoClient {
        await PairingPolicy.clearSessionAndWorkspace(
            sessionStore: sessionStore,
            offlineStore: offlineStore
        )
        return OfflineDemoClient()
    }

    /// Stages incoming `tona://` deep links for explicit user confirmation instead of auto-pairing.
    public func handleIncomingPairingURL(
        _ url: URL,
        lockedNotice: String,
        showToast: @MainActor (String) -> Void
    ) {
        if lockManager.isLocked {
            deferredDeepLinkURL = url
            showToast(lockedNotice)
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

    public func consumePendingPairingRequest(matchingID id: String? = nil) -> PendingPairingRequest? {
        var slot = PendingPairingSlot(pending: pendingPairingRequest)
        let consumed = slot.consume(matchingID: id)
        pendingPairingRequest = slot.pending
        return consumed
    }

    public func confirmPendingPairingRequest(_ captured: PendingPairingRequest? = nil) -> PendingPairingRequest? {
        var slot = PendingPairingSlot(pending: pendingPairingRequest)
        let confirmed = slot.confirm(captured: captured)
        pendingPairingRequest = slot.pending
        return confirmed
    }

    public func cancelPendingPairing() {
        pendingPairingRequest = nil
    }

    /// Holds a pairing that would discard unsynced work until the user confirms it (QR, manual entry,
    /// and deep link all go through here). Returns true when the pairing was held back.
    public func stagePairingIfLossy(
        rawURL: String,
        serverName: String?,
        offlineStore: OfflineWorkspaceStore
    ) async -> Bool {
        guard let parsed = try? PairingURLParser.parse(rawURL) else { return false }
        // A reset or another pairing during the awaits would make the pending count stale.
        let startGeneration = await offlineStore.storeGeneration
        let pending = await offlineStore.pendingCount()
        let endGeneration = await offlineStore.storeGeneration
        guard endGeneration == startGeneration else { return false }
        let previous = (client as? TonaHTTPClient)?.currentSession.baseURL ?? sessionStore.load()?.baseURL
        guard PairingPolicy.requiresPendingLossConfirmation(
            wasDemoMode: isDemoMode,
            previousBaseURL: previous,
            newBaseURL: parsed.baseURL,
            pendingCount: pending
        ) else { return false }
        let host = PendingPairingRequest(rawURL: rawURL, parsed: parsed).targetHost
        pendingLossPairing = PendingLossPairing(
            rawURL: rawURL, serverName: serverName, host: host, pendingCount: pending
        )
        return true
    }

    public func biometricUnlockLabel(translate: @MainActor (String) -> String) -> String {
        switch lockManager.biometryDisplayType() {
        case .faceID: return translate("lock.unlock")
        case .touchID: return translate("lock.unlockTouchId")
        case .passcode: return translate("lock.unlockPasscode")
        }
    }

    public func unlockBiometrics(
        reason: String,
        lockedNotice: String,
        showToast: @MainActor (String) -> Void
    ) async -> Bool {
        let unlocked = await lockManager.unlock(reason: reason)
        guard unlocked else { return false }
        if let deferred = deferredDeepLinkURL {
            deferredDeepLinkURL = nil
            handleIncomingPairingURL(deferred, lockedNotice: lockedNotice, showToast: showToast)
        }
        return true
    }

    public func pair(
        rawURL: String,
        serverName: String? = nil,
        offlineStore: OfflineWorkspaceStore,
        onAuthRevoked: (@Sendable () async -> Void)? = nil,
        shouldCommit: (@MainActor () -> Bool)? = nil,
        beforeCommit: (@MainActor () async -> Void)? = nil
    ) async -> PairingOutcome? {
        pairingAttemptID &+= 1
        let attemptID = pairingAttemptID
        isPairing = true
        pairingError = nil
        defer {
            if pairingAttemptID == attemptID {
                isPairing = false
            }
        }

        let wasDemoMode = isDemoMode
        let outgoingClient = client
        let previousBaseURL = (client as? TonaHTTPClient)?.currentSession.baseURL ?? sessionStore.load()?.baseURL
        var didRunBeforeCommit = false

        do {
            #if canImport(UIKit)
            let deviceName = UIDevice.current.name
            #else
            let deviceName = "Tona iOS"
            #endif
            let session = try await PairingPolicy.verifyPairing(
                rawURL: rawURL,
                serverName: serverName,
                deviceName: deviceName
            )
            if let shouldCommit, !shouldCommit() {
                return nil
            }
            // Detach outgoing client, view models, and sync transport before wiping store or saving Keychain.
            if let beforeCommit {
                didRunBeforeCommit = true
                await beforeCommit()
            }
            if let shouldCommit, !shouldCommit() {
                return nil
            }
            // Revoke the outgoing device token on its own host before the stored session is replaced.
            await PairingPolicy.revokeSupersededSession(outgoingClient: wasDemoMode ? nil : outgoingClient)
            if let shouldCommit, !shouldCommit() {
                return nil
            }
            if PairingPolicy.shouldResetOfflineStore(
                wasDemoMode: wasDemoMode,
                previousBaseURL: previousBaseURL,
                newBaseURL: session.baseURL
            ) {
                try? await offlineStore.reset()
            }
            if let shouldCommit, !shouldCommit() {
                return nil
            }
            try sessionStore.save(session)
            let httpClient = TonaHTTPClient(
                pairedSession: session,
                sessionStore: sessionStore,
                onAuthRevoked: onAuthRevoked
            )
            return PairingOutcome(client: httpClient, session: session)
        } catch {
            if pairingAttemptID == attemptID {
                pairingError = error.localizedDescription
                if PairingPolicy.shouldRollbackFailedPairingCommit(
                    didRunBeforeCommit: didRunBeforeCommit,
                    isCurrentTransition: shouldCommit?() ?? true
                ) {
                    replaceClient(with: OfflineDemoClient(), isDemo: true)
                    showOnboarding = true
                }
            }
            return nil
        }
    }

    /// Awaits server-side `POST /api/sessions/revoke-all` confirmation within a bounded timeout.
    /// Does not depend on cached reachability or manual offline mode.
    public func confirmRevokeAllSessions(outgoingClient: TonaClientProtocol) async -> Bool {
        isRevokingAll = true
        revokeAllError = nil
        defer { isRevokingAll = false }
        if case .revoked = await PairingPolicy.confirmRevokeAll(outgoingClient: outgoingClient) {
            return true
        }
        return false
    }

    @discardableResult
    public func signOut(
        outgoingClient: TonaClientProtocol,
        wasDemoMode: Bool,
        revokeAll: Bool,
        isHostReachable: Bool,
        offlineStore: OfflineWorkspaceStore
    ) async -> Task<Void, Never>? {
        revokeAllError = nil
        let clientToRevoke: TonaClientProtocol? = (!wasDemoMode && isHostReachable) ? outgoingClient : nil
        return await PairingPolicy.signOutLocallyAndRevokeInBackground(
            sessionStore: sessionStore,
            offlineStore: offlineStore,
            outgoingClient: clientToRevoke,
            revokeAll: revokeAll
        )
    }
}
