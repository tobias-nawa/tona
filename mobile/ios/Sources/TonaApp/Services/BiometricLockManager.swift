// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import LocalAuthentication

@MainActor
public final class BiometricLockManager: ObservableObject {
    @Published public var isLocked: Bool = false
    @Published public var lastError: String?

    public init() {}

    public var isBiometryAvailable: Bool {
        let context = LAContext()
        var error: NSError?
        return context.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: &error)
    }

    public func lockIfRequired(enabled: Bool) {
        if enabled {
            isLocked = true
        }
    }

    public func unlock(reason: String) async -> Bool {
        let context = LAContext()
        var error: NSError?
        let policy: LAPolicy = context.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: &error)
            ? .deviceOwnerAuthenticationWithBiometrics
            : .deviceOwnerAuthentication

        do {
            let success = try await context.evaluatePolicy(policy, localizedReason: reason)
            if success {
                isLocked = false
                lastError = nil
            }
            return success
        } catch {
            lastError = error.localizedDescription
            return false
        }
    }
}
