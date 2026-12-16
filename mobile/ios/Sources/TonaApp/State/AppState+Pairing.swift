// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore

extension AppState {
    public var pendingLossPairing: PendingLossPairing? { auth.pendingLossPairing }

    /// Single entry for QR, manual, and deep-link pairing. A pairing that would reset the store while
    /// unsynced work exists waits for an explicit destructive confirmation, as sign-out does.
    public func requestPair(rawURL: String, serverName: String? = nil) async {
        let held = await auth.stagePairingIfLossy(
            rawURL: rawURL,
            serverName: serverName,
            offlineStore: offlineStore
        )
        if held { return }
        await pair(rawURL: rawURL, serverName: serverName)
    }

    public func confirmPendingLossPairing(_ staged: PendingLossPairing) async {
        // A biometric lock must not be bypassed by a destructive confirmation; the slot stays set for after unlock.
        guard !lockManager.isLocked else { return }
        // The alert clears the slot while dismissing, so the captured request carries the confirmation.
        auth.pendingLossPairing = nil
        await pair(rawURL: staged.rawURL, serverName: staged.serverName)
    }

    public func cancelPendingLossPairing() {
        auth.pendingLossPairing = nil
    }

    public func pendingLossMessage(_ staged: PendingLossPairing) -> String {
        let key = staged.pendingCount == 1 ? "pairing.pendingLossOne" : "pairing.pendingLossMany"
        return t(key, args: ["n": String(staged.pendingCount), "host": staged.host])
    }
}
