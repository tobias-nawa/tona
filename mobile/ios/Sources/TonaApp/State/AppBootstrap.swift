// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore

struct AppBootstrapSetup {
    let offlineStore: OfflineWorkspaceStore
    let syncEngine: SyncEngine
    let client: TonaClientProtocol
    let showOnboarding: Bool
    let isDemoMode: Bool
    let isManualOffline: Bool
    let shouldResetOrphanedStore: Bool
}

enum AppBootstrap {
    enum PreferenceKeys {
        static let language = "tona.mobile.language"
        static let appearance = "tona.mobile.appearance"
        static let biometrics = AppLockPolicy.biometricsPreferenceKey
    }

    static func buildInitialSetup(
        sessionStore: SessionStoreProtocol,
        uiTesting: Bool,
        uiTestingOffline: Bool,
        onAuthRevoked: (@Sendable () async -> Void)? = nil
    ) -> AppBootstrapSetup {
        if uiTesting {
            let tempDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("tona-uitest-\(UUIDv7.generate())", isDirectory: true)
            let store = OfflineWorkspaceStore(directoryURL: tempDir)
            let mockTransport = MockSyncTransport.seededForTesting()
            let engine = SyncEngine(store: store, transport: mockTransport, initialOffline: uiTestingOffline)
            return AppBootstrapSetup(
                offlineStore: store,
                syncEngine: engine,
                client: OfflineDemoClient(),
                showOnboarding: false,
                isDemoMode: false,
                isManualOffline: uiTestingOffline,
                shouldResetOrphanedStore: false
            )
        }

        let store = OfflineWorkspaceStore()
        if let existing = sessionStore.load() {
            let httpClient = TonaHTTPClient(
                pairedSession: existing,
                sessionStore: sessionStore,
                onAuthRevoked: onAuthRevoked
            )
            let engine = SyncEngine(store: store, transport: httpClient, initialOffline: false)
            return AppBootstrapSetup(
                offlineStore: store,
                syncEngine: engine,
                client: httpClient,
                showOnboarding: false,
                isDemoMode: false,
                isManualOffline: false,
                shouldResetOrphanedStore: false
            )
        }

        let engine = SyncEngine(store: store, transport: nil, initialOffline: false)
        return AppBootstrapSetup(
            offlineStore: store,
            syncEngine: engine,
            client: OfflineDemoClient(),
            showOnboarding: true,
            isDemoMode: true,
            isManualOffline: false,
            shouldResetOrphanedStore: true
        )
    }

    @MainActor
    static func shouldResetOrphanedOfflineStore(
        auth: AuthCoordinator,
        isUITesting: Bool
    ) -> Bool {
        LocalStorageProtection.shouldResetOrphanedOfflineStore(
            isUITesting: isUITesting,
            isPairing: auth.isPairing,
            hasActiveDemoSession: auth.hasActiveDemoSession,
            hasStoredSession: auth.sessionStore.load() != nil
        )
    }

    static func resolveInitialLanguage(arguments: [String], uiTesting: Bool) -> AppLanguage {
        if let idx = arguments.firstIndex(of: "--ui-testing-locale"), idx + 1 < arguments.count {
            let code = arguments[idx + 1].lowercased()
            if let parsed = AppLanguage(rawValue: code) {
                return parsed
            }
        }
        if uiTesting {
            return .en
        }
        if let saved = UserDefaults.standard.string(forKey: PreferenceKeys.language),
           let parsed = AppLanguage(rawValue: saved) {
            return parsed
        }
        return L10n.systemDefault()
    }
}
