// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Monotonic generation tracker preventing cancelled or superseded async recording starts
/// from mutating active state or leaking hardware sessions.
public struct RecordingSessionGate: Equatable, Sendable {
    public private(set) var generation: UInt64 = 0

    public init() {}

    public mutating func beginSession() -> UInt64 {
        generation &+= 1
        return generation
    }

    @discardableResult
    public mutating func invalidate() -> UInt64 {
        generation &+= 1
        return generation
    }

    public func isCurrent(_ token: UInt64, taskCancelled: Bool = Task.isCancelled) -> Bool {
        token == generation && !taskCancelled
    }
}
