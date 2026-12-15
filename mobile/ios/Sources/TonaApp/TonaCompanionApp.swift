// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

@main
public struct TonaCompanionApp: App {
    @StateObject private var appState = AppState()
    @Environment(\.scenePhase) private var scenePhase

    public init() {}

    public var body: some Scene {
        WindowGroup {
            RootShellView()
                .environmentObject(appState)
                .environmentObject(appState.chatVM)
                .environmentObject(appState.workspaceVM)
                .preferredColorScheme(appState.preferredColorScheme)
                .task {
                    await appState.bootstrap()
                }
                .onOpenURL { url in
                    // Stage deep links for explicit confirmation instead of auto-pairing.
                    appState.handleIncomingPairingURL(url)
                }
                .onChange(of: scenePhase) { _, newPhase in
                    if newPhase == .background {
                        Task { try? await appState.offlineStore.flushPendingPersist() }
                        appState.lockManager.lockIfRequired(
                            enabled: AppLockPolicy.shouldLockOnBackground(
                                hasActivePairedSession: appState.hasActivePairedSession,
                                requireBiometrics: appState.requireBiometrics,
                                isUITesting: appState.isUITesting
                            )
                        )
                    } else if newPhase == .active {
                        Task { await appState.handleSceneActive() }
                    }
                }
        }
    }
}
