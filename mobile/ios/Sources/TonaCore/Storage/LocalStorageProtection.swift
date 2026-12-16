// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Protects on-device workspace, inbox, and staging storage from iCloud and device backups.
public enum LocalStorageProtection: Sendable {
    /// Marks a file or directory as excluded from iCloud and Finder/iTunes device backups.
    public static func excludeFromBackup(_ url: URL) {
        #if os(iOS) || os(macOS)
        var mutableURL = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? mutableURL.setResourceValues(values)
        #endif
    }

    /// Returns true on cold launch when no paired session exists in Keychain and neither UI
    /// testing, active pairing, nor an active demo session owns the offline workspace directory.
    public static func shouldResetOrphanedOfflineStore(
        isUITesting: Bool,
        isPairing: Bool,
        hasActiveDemoSession: Bool,
        hasStoredSession: Bool
    ) -> Bool {
        !isUITesting && !isPairing && !hasActiveDemoSession && !hasStoredSession
    }
}
