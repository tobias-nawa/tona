// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore

extension WorkspaceViewModel {
    /// Refuses an oversized note edit before it is queued; the editor keeps the text so nothing is lost.
    public func refusesOversizedNote(_ text: String) -> Bool {
        guard NoteLimits.exceedsMaxBytes(text) else { return false }
        errorMessage = OfflineWorkspaceError.noteTooLarge(limitKiB: NoteLimits.maxNoteBytes / 1024).errorDescription
        return true
    }
}
