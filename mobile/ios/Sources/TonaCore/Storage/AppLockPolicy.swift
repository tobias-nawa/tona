// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Policy deciding whether the biometric lock screen must engage on cold launch.
public enum AppLockPolicy: Sendable {
    public static func shouldLockOnColdLaunch(
        hasExistingSession: Bool,
        requireBiometrics: Bool,
        isUITesting: Bool = false
    ) -> Bool {
        hasExistingSession && requireBiometrics && !isUITesting
    }
}
