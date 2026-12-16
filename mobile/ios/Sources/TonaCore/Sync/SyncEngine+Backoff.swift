// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

extension SyncEngine {
    static let retryBackoffBaseSeconds: TimeInterval = 2
    static let retryBackoffMaxSeconds: TimeInterval = 60

    /// Exponential delay for the n-th consecutive push that returned a `retry` status.
    static func retryDelay(attempt: Int) -> TimeInterval {
        let exponent = Double(max(0, min(attempt, 16) - 1))
        return min(retryBackoffMaxSeconds, retryBackoffBaseSeconds * pow(2, exponent))
    }

    internal func isPushBackedOff(now: Date = Date()) -> Bool {
        guard let until = pushBackoffUntil else { return false }
        return now < until
    }

    /// Tracks `retry` results so a transient host failure is not hammered. The op stays queued with
    /// its `op_id`; one delayed sync pass pushes it again.
    internal func notePushResults(_ response: SyncPushResponse) {
        guard response.results.contains(where: \.isRetry) else {
            pushRetryAttempts = 0
            pushBackoffUntil = nil
            return
        }
        pushRetryAttempts += 1
        let delay = Self.retryDelay(attempt: pushRetryAttempts)
        pushBackoffUntil = Date().addingTimeInterval(delay)
        backoffResyncTask?.cancel()
        backoffResyncTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))
            guard !Task.isCancelled else { return }
            _ = await self?.syncNow()
        }
    }
}
