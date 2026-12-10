// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Lexicographical base-62 (`0-9A-Za-z`) fractional indexing compatible with the Go sync backend.
///
/// Keys follow standard ASCII/UTF-8 byte ordering (`'0' < '9' < 'A' < 'Z' < 'a' < 'z'`) and never
/// emit a trailing `'0'` so a midpoint always exists between any two canonical keys.
public enum FractionalIndex: Sendable {
    public static let alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    private static let digits: [UInt8] = Array(alphabet.utf8)
    private static let base = 62
    private static let maxDigit = 61
    private static let midpointByte: UInt8 = digits[base / 2]

    public static func isValid(_ key: String) -> Bool {
        guard !key.isEmpty else { return false }
        let bytes = Array(key.utf8)
        if bytes.last == digits[0] {
            return false
        }
        return bytes.allSatisfy { digitValue($0) != nil }
    }

    public static func between(_ left: String?, _ right: String?) -> String {
        let leftBytes = sanitize(left)
        let rightBytes = sanitize(right)

        if leftBytes.isEmpty && rightBytes.isEmpty {
            return String(UnicodeScalar(midpointByte))
        }
        if !leftBytes.isEmpty && !rightBytes.isEmpty && compare(leftBytes, rightBytes) >= 0 {
            return generateAfter(leftBytes)
        }
        if rightBytes.isEmpty {
            return generateAfter(leftBytes)
        }
        return generateBetween(leftBytes, rightBytes)
    }

    public static func initial(count: Int) -> [String] {
        guard count > 0 else { return [] }
        if count == 1 {
            return [between(nil, nil)]
        }
        if count <= base - 2 {
            var indices: [Int] = []
            indices.reserveCapacity(count)
            var previous = 0
            for step in 1...count {
                let target = Int((Double(step) * Double(base - 1) / Double(count + 1)).rounded())
                let clamped = min(maxDigit - (count - step), max(previous + 1, target))
                indices.append(clamped)
                previous = clamped
            }
            return indices.map { String(UnicodeScalar(digits[$0])) }
        }
        var out: [String] = []
        out.reserveCapacity(count)
        fillBalanced(left: nil, right: nil, count: count, into: &out)
        return out
    }

    private static func fillBalanced(left: String?, right: String?, count: Int, into out: inout [String]) {
        guard count > 0 else { return }
        let mid = between(left, right)
        let leftCount = (count - 1) / 2
        let rightCount = count - 1 - leftCount
        fillBalanced(left: left, right: mid, count: leftCount, into: &out)
        out.append(mid)
        fillBalanced(left: mid, right: right, count: rightCount, into: &out)
    }

    private static func generateAfter(_ left: [UInt8]) -> String {
        var result: [UInt8] = []
        var idx = 0
        while idx < left.count && left[idx] == digits[maxDigit] {
            result.append(digits[maxDigit])
            idx += 1
        }
        let low = idx < left.count ? (digitValue(left[idx]) ?? 0) : 0
        let mid = (low + base) / 2
        result.append(digits[mid])
        return String(decoding: result, as: UTF8.self)
    }

    private static func generateBetween(_ left: [UInt8], _ right: [UInt8]) -> String {
        var result: [UInt8] = []
        var idx = 0

        while true {
            let low = idx < left.count ? (digitValue(left[idx]) ?? 0) : 0
            let high = idx < right.count ? (digitValue(right[idx]) ?? base) : base

            if low == high {
                result.append(digits[low])
                idx += 1
                // Guard against non-canonical trailing-'0' upper bounds such as between("a", "a0").
                if idx >= right.count && idx >= left.count {
                    result.append(midpointByte)
                    return String(decoding: result, as: UTF8.self)
                }
                continue
            }

            if high - low > 1 {
                let mid = (low + high) / 2
                result.append(digits[mid])
                return String(decoding: result, as: UTF8.self)
            }

            // Adjacent digits (high - low == 1): step to `low` and climb past remaining `left` digits.
            result.append(digits[low])
            idx += 1
            while idx < left.count && (digitValue(left[idx]) ?? 0) == maxDigit {
                result.append(digits[maxDigit])
                idx += 1
            }
            let tailLow = idx < left.count ? (digitValue(left[idx]) ?? 0) : 0
            let mid = (tailLow + base) / 2
            result.append(digits[mid])
            return String(decoding: result, as: UTF8.self)
        }
    }

    private static func sanitize(_ raw: String?) -> [UInt8] {
        guard let raw, !raw.isEmpty else { return [] }
        let bytes = Array(raw.utf8)
        guard bytes.allSatisfy({ digitValue($0) != nil }) else { return [] }
        return bytes
    }

    private static func compare(_ lhs: [UInt8], _ rhs: [UInt8]) -> Int {
        let count = min(lhs.count, rhs.count)
        for i in 0..<count {
            if lhs[i] < rhs[i] { return -1 }
            if lhs[i] > rhs[i] { return 1 }
        }
        if lhs.count < rhs.count { return -1 }
        if lhs.count > rhs.count { return 1 }
        return 0
    }

    private static func digitValue(_ byte: UInt8) -> Int? {
        switch byte {
        case 48...57: return Int(byte - 48)
        case 65...90: return Int(byte - 65) + 10
        case 97...122: return Int(byte - 97) + 36
        default: return nil
        }
    }
}
