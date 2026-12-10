// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// RFC 9562 time-ordered UUIDv7 generator with monotonic sub-millisecond ordering.
public enum UUIDv7: Sendable {
    private final class MonotonicState: @unchecked Sendable {
        private let lock = NSLock()
        private var lastTimestampMs: UInt64 = 0
        private var counter: UInt16 = 0
        private var rng = SystemRandomNumberGenerator()

        func nextComponents(nowMs: UInt64) -> (timestampMs: UInt64, randA: UInt16, randB: UInt64) {
            lock.lock()
            defer { lock.unlock() }

            var ts = nowMs
            if ts > lastTimestampMs {
                lastTimestampMs = ts
                counter = UInt16(rng.next() & 0x0FFF)
            } else {
                ts = lastTimestampMs
                if counter < 0x0FFF {
                    counter &+= 1
                } else {
                    ts &+= 1
                    lastTimestampMs = ts
                    counter = 0
                }
            }
            let randB = rng.next() & 0x3FFF_FFFF_FFFF_FFFF
            return (ts, counter, randB)
        }
    }

    private static let state = MonotonicState()

    public static func generate(now: Date = Date()) -> String {
        let ms = UInt64(max(0, Int64((now.timeIntervalSince1970 * 1000.0).rounded(.towardZero))))
        let parts = state.nextComponents(nowMs: ms)
        return format(timestampMs: parts.timestampMs, randA: parts.randA, randB: parts.randB)
    }

    public static func extractTimestampMillis(from uuid: String) -> UInt64? {
        let hex = uuid.replacingOccurrences(of: "-", with: "")
        guard hex.count == 32 else { return nil }
        let prefix = String(hex.prefix(12))
        return UInt64(prefix, radix: 16)
    }

    private static func format(timestampMs: UInt64, randA: UInt16, randB: UInt64) -> String {
        var bytes = [UInt8](repeating: 0, count: 16)

        // 48-bit big-endian Unix timestamp in milliseconds.
        bytes[0] = UInt8((timestampMs >> 40) & 0xFF)
        bytes[1] = UInt8((timestampMs >> 32) & 0xFF)
        bytes[2] = UInt8((timestampMs >> 24) & 0xFF)
        bytes[3] = UInt8((timestampMs >> 16) & 0xFF)
        bytes[4] = UInt8((timestampMs >> 8) & 0xFF)
        bytes[5] = UInt8(timestampMs & 0xFF)

        // 4-bit version (0x7) + 12-bit monotonic rand_a.
        bytes[6] = 0x70 | UInt8((randA >> 8) & 0x0F)
        bytes[7] = UInt8(randA & 0xFF)

        // 2-bit RFC 9562 variant (0b10) + 62-bit rand_b.
        bytes[8] = 0x80 | UInt8((randB >> 56) & 0x3F)
        bytes[9] = UInt8((randB >> 48) & 0xFF)
        bytes[10] = UInt8((randB >> 40) & 0xFF)
        bytes[11] = UInt8((randB >> 32) & 0xFF)
        bytes[12] = UInt8((randB >> 24) & 0xFF)
        bytes[13] = UInt8((randB >> 16) & 0xFF)
        bytes[14] = UInt8((randB >> 8) & 0xFF)
        bytes[15] = UInt8(randB & 0xFF)

        let hexDigits = Array("0123456789abcdef".utf8)
        var out: [UInt8] = []
        out.reserveCapacity(36)
        for (idx, byte) in bytes.enumerated() {
            if idx == 4 || idx == 6 || idx == 8 || idx == 10 {
                out.append(45) // '-'
            }
            out.append(hexDigits[Int(byte >> 4)])
            out.append(hexDigits[Int(byte & 0x0F)])
        }
        return String(decoding: out, as: UTF8.self)
    }
}
