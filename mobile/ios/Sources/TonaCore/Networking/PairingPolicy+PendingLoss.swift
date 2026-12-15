// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// A pairing attempt held back until the user confirms that unsynced local work will be discarded.
public struct PendingLossPairing: Equatable, Identifiable, Sendable {
    public let id: String
    public let rawURL: String
    public let serverName: String?
    public let host: String
    public let pendingCount: Int

    public init(
        id: String = UUIDv7.generate(),
        rawURL: String,
        serverName: String? = nil,
        host: String,
        pendingCount: Int
    ) {
        self.id = id
        self.rawURL = rawURL
        self.serverName = serverName
        self.host = host
        self.pendingCount = pendingCount
    }
}

extension PairingPolicy {
    public static let supersededRevocationTimeoutNanoseconds: UInt64 = 2_000_000_000

    /// True when this pairing resets the offline store while unsynced outbox ops or uploads exist.
    /// Demo workspaces hold only seed data, so leaving demo never needs the confirmation.
    public static func requiresPendingLossConfirmation(
        wasDemoMode: Bool,
        previousBaseURL: URL?,
        newBaseURL: URL,
        pendingCount: Int
    ) -> Bool {
        guard !wasDemoMode, pendingCount > 0 else { return false }
        return shouldResetOfflineStore(
            wasDemoMode: wasDemoMode,
            previousBaseURL: previousBaseURL,
            newBaseURL: newBaseURL
        )
    }

    /// Best-effort revoke of the device token that is about to be overwritten or cleared (new pairing,
    /// server switch, demo mode). Reuses the sign-out revoke call and never blocks longer than
    /// `timeoutNanoseconds`; a failure leaves the token to expire on its host.
    public static func revokeSupersededSession(
        outgoingClient: TonaClientProtocol?,
        timeoutNanoseconds: UInt64 = supersededRevocationTimeoutNanoseconds
    ) async {
        guard let outgoingClient else { return }
        await runBoundedRevoke(timeoutNanoseconds: timeoutNanoseconds) { try await outgoingClient.signOut() }
    }

    /// Runs `revoke` and returns when it finishes or the timeout elapses, whichever comes first.
    public static func runBoundedRevoke(
        timeoutNanoseconds: UInt64,
        _ revoke: @escaping @Sendable () async throws -> Void
    ) async {
        await withTaskGroup(of: Void.self) { group in
            group.addTask { _ = try? await revoke() }
            group.addTask { _ = try? await Task.sleep(nanoseconds: timeoutNanoseconds) }
            _ = await group.next()
            group.cancelAll()
        }
    }
}
