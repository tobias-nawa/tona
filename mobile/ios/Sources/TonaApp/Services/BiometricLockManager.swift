// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import LocalAuthentication

public enum BiometryDisplayKind: Equatable, Sendable {
    case faceID
    case touchID
    case passcode
}

@MainActor
public final class BiometricLockManager: ObservableObject {
    @Published public var isLocked: Bool = false
    @Published public private(set) var isAuthenticating: Bool = false
    @Published public var lastError: String?

    public init() {}

    public var isBiometryAvailable: Bool {
        let context = LAContext()
        var error: NSError?
        return context.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: &error)
    }

    public func canAuthenticate() -> Bool {
        let context = LAContext()
        var error: NSError?
        return context.canEvaluatePolicy(.deviceOwnerAuthentication, error: &error)
    }

    public func biometryDisplayType() -> BiometryDisplayKind {
        let context = LAContext()
        var error: NSError?
        if context.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: &error) {
            switch context.biometryType {
            case .faceID:
                return .faceID
            case .touchID:
                return .touchID
            default:
                return .passcode
            }
        }
        return .passcode
    }

    public func lockIfRequired(enabled: Bool) {
        guard enabled, canAuthenticate() else { return }
        isLocked = true
    }

    public func unlock(reason: String) async -> Bool {
        guard isLocked, !isAuthenticating else { return false }
        isAuthenticating = true
        defer { isAuthenticating = false }

        let context = LAContext()
        var error: NSError?
        guard context.canEvaluatePolicy(.deviceOwnerAuthentication, error: &error) else {
            if let laError = error as? LAError, laError.code == .passcodeNotSet {
                // Release lock only when no device passcode is enrolled so users cannot be locked out.
                isLocked = false
                lastError = nil
                return true
            }
            lastError = error?.localizedDescription
            return false
        }

        do {
            let success = try await context.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: reason)
            if success {
                isLocked = false
                lastError = nil
            }
            return success
        } catch let laError as LAError where laError.code == .passcodeNotSet {
            isLocked = false
            lastError = nil
            return true
        } catch {
            lastError = error.localizedDescription
            return false
        }
    }
}
