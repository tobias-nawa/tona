// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Client-side mirror of the host's note size cap so an oversized edit is refused before it is queued.
public enum NoteLimits: Sendable {
    /// Same value as `MaxNoteBytes` in `app/internal/notes/names.go` (UTF-8 bytes of text per page).
    public static let maxNoteBytes = 256 << 10

    public static func exceedsMaxBytes(_ text: String) -> Bool {
        text.utf8.count > maxNoteBytes
    }
}
