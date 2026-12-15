// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Policy deciding whether the biometric lock screen must engage on cold launch or backgrounding
/// and syncing the biometric lock preference with the App Group for the Share Extension.
public enum AppLockPolicy: Sendable {
    public static let biometricsPreferenceKey = "tona.mobile.biometrics"

    public static func shouldLockOnColdLaunch(
        hasExistingSession: Bool,
        requireBiometrics: Bool,
        isUITesting: Bool = false
    ) -> Bool {
        hasExistingSession && requireBiometrics && !isUITesting
    }

    public static func shouldLockOnBackground(
        hasActivePairedSession: Bool,
        requireBiometrics: Bool,
        isUITesting: Bool = false
    ) -> Bool {
        hasActivePairedSession && requireBiometrics && !isUITesting
    }

    /// Returns true whenever an opaque privacy curtain must cover app or extension content
    /// (for example in App Switcher, Control Center, Stage Manager, or background snapshots).
    public static func shouldShowPrivacyCurtain(
        scenePhaseIsActive: Bool,
        hasActivePairedSession: Bool,
        requireBiometrics: Bool,
        isUITesting: Bool = false
    ) -> Bool {
        !scenePhaseIsActive && shouldLockOnBackground(
            hasActivePairedSession: hasActivePairedSession,
            requireBiometrics: requireBiometrics,
            isUITesting: isUITesting
        )
    }

    public static func sharedDefaults() -> UserDefaults? {
        UserDefaults(suiteName: OfflineWorkspaceStore.appGroupIdentifier)
    }

    /// Reads the biometric lock setting from standard defaults (migrating from shared defaults
    /// if absent) and mirrors the resolved value into the App Group container.
    public static func loadAndSyncRequireBiometrics(
        standard: UserDefaults = .standard,
        shared: UserDefaults? = sharedDefaults()
    ) -> Bool {
        let resolved: Bool
        if standard.object(forKey: biometricsPreferenceKey) != nil {
            resolved = standard.bool(forKey: biometricsPreferenceKey)
        } else if let shared, shared.object(forKey: biometricsPreferenceKey) != nil {
            resolved = shared.bool(forKey: biometricsPreferenceKey)
            standard.set(resolved, forKey: biometricsPreferenceKey)
        } else {
            resolved = false
        }
        shared?.set(resolved, forKey: biometricsPreferenceKey)
        return resolved
    }

    /// Writes the biometric lock preference to both standard defaults and the App Group container.
    public static func saveRequireBiometrics(
        _ enabled: Bool,
        standard: UserDefaults = .standard,
        shared: UserDefaults? = sharedDefaults()
    ) {
        standard.set(enabled, forKey: biometricsPreferenceKey)
        shared?.set(enabled, forKey: biometricsPreferenceKey)
    }

    /// Reads the biometric lock preference inside the Share Extension process.
    public static func isBiometricsRequiredForExtension(
        shared: UserDefaults? = sharedDefaults(),
        standard: UserDefaults = .standard
    ) -> Bool {
        if let shared, shared.object(forKey: biometricsPreferenceKey) != nil {
            return shared.bool(forKey: biometricsPreferenceKey)
        }
        return standard.bool(forKey: biometricsPreferenceKey)
    }
}
