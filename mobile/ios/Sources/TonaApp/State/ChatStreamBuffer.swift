// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Combine
import Foundation

/// Dedicated leaf observable that batches streaming tokens (~30 Hz) so only `StreamingBubbleView`
/// invalidates during token generation instead of re-rendering the entire `ChatView` tree.
@MainActor
public final class ChatStreamBuffer: ObservableObject {
    @Published public private(set) var text: String = ""

    /// True once the server marked the streamed message as local scope; later text is discarded.
    public private(set) var isDropped = false
    private var pendingText: String = ""
    private var flushTask: Task<Void, Never>?
    private var lastFlushUptime: UInt64 = 0
    private let throttleNanoseconds: UInt64 = 33_000_000

    public init() {}

    public func append(_ delta: String) {
        guard !delta.isEmpty, !isDropped else { return }
        pendingText += delta
        let now = DispatchTime.now().uptimeNanoseconds
        if lastFlushUptime == 0 || now &- lastFlushUptime >= throttleNanoseconds {
            flushNow()
        } else if flushTask == nil {
            let elapsed = now &- lastFlushUptime
            let remaining = elapsed < throttleNanoseconds ? (throttleNanoseconds - elapsed) : 0
            flushTask = Task { @MainActor [weak self] in
                if remaining > 0 {
                    try? await Task.sleep(nanoseconds: remaining)
                }
                guard let self, !Task.isCancelled else { return }
                self.flushNow()
            }
        }
    }

    public func flushNow() {
        flushTask?.cancel()
        flushTask = nil
        guard !pendingText.isEmpty else { return }
        text += pendingText
        pendingText = ""
        lastFlushUptime = DispatchTime.now().uptimeNanoseconds
    }

    public func drop() {
        reset()
        isDropped = true
    }

    public func reset() {
        isDropped = false
        flushTask?.cancel()
        flushTask = nil
        pendingText = ""
        lastFlushUptime = 0
        if !text.isEmpty {
            text = ""
        }
    }
}
