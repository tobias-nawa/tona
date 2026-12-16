// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Splits a raw SSE byte stream into lines with a hard cap, so a server that never sends a newline
/// cannot grow the buffer without bound.
internal struct SSELineAccumulator: Sendable {
    /// Longest accepted line. Larger than any single chat event line the server emits.
    static let maxLineBytes = 1024 * 1024

    private var buffer: [UInt8] = []
    private let limit: Int

    init(limit: Int = SSELineAccumulator.maxLineBytes) {
        self.limit = limit
    }

    static func overflowError() -> TonaAPIError {
        TonaAPIError(
            statusCode: 0,
            code: "invalid_stream",
            message: L10n.t("error.api.invalidStream", language: L10n.systemDefault())
        )
    }

    /// Returns a completed line (without CR/LF) on a newline byte, otherwise nil.
    mutating func append(_ byte: UInt8) throws -> String? {
        if byte == 0x0A {
            if buffer.last == 0x0D { buffer.removeLast() }
            let line = String(decoding: buffer, as: UTF8.self)
            buffer.removeAll(keepingCapacity: true)
            return line
        }
        guard buffer.count < limit else { throw Self.overflowError() }
        buffer.append(byte)
        return nil
    }

    /// Returns the unterminated tail at end of stream, if any.
    mutating func takeRemainder() -> String? {
        guard !buffer.isEmpty else { return nil }
        if buffer.last == 0x0D { buffer.removeLast() }
        let tail = String(decoding: buffer, as: UTF8.self)
        buffer.removeAll()
        return tail
    }
}
