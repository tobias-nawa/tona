// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Pure per-field last-writer-wins merge helpers matching the Go backend's RFC3339Nano field clocks.
public enum SyncMerge: Sendable {
    private struct ParsedTS: Sendable {
        let epochSeconds: Int64
        let nanos: Int32
        let suffix: String
    }

    /// Parses an RFC3339Nano or Sync v1 HLC (`<RFC3339Nano>-<suffix>`) timestamp into a `Date`.
    public static func parseDate(_ s: String) -> Date? {
        let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let parsed = parseTS(trimmed) else { return nil }
        return Date(timeIntervalSince1970: Double(parsed.epochSeconds) + Double(parsed.nanos) / 1_000_000_000.0)
    }

    /// Compares two RFC3339Nano or HLC (`<RFC3339Nano>-<suffix>`) timestamps chronologically.
    /// Returns -1 if `a < b`, 0 if `a == b`, +1 if `a > b`. Empty timestamps sort before non-empty ones.
    public static func compareTS(_ a: String, _ b: String) -> Int {
        let sa = a.trimmingCharacters(in: .whitespacesAndNewlines)
        let sb = b.trimmingCharacters(in: .whitespacesAndNewlines)
        if sa == sb { return 0 }
        if sa.isEmpty { return -1 }
        if sb.isEmpty { return 1 }
        if let pa = parseTS(sa), let pb = parseTS(sb) {
            if pa.epochSeconds != pb.epochSeconds {
                return pa.epochSeconds < pb.epochSeconds ? -1 : 1
            }
            if pa.nanos != pb.nanos {
                return pa.nanos < pb.nanos ? -1 : 1
            }
            if pa.suffix != pb.suffix {
                return pa.suffix < pb.suffix ? -1 : 1
            }
            return 0
        }
        return sa < sb ? -1 : 1
    }

    public static func mergeTodo(
        local: TodoItem,
        remote: TodoItem,
        hasPendingLocal: Bool = false
    ) -> TodoItem {
        let localClocks = cleanClocks(local.fieldClocks)
        let remoteClocks = cleanClocks(remote.fieldClocks)
        var clocks = localClocks
        let localRev = local.syncRev ?? 0
        let remoteRev = remote.syncRev ?? 0

        func useRemote(for field: String) -> Bool {
            let lts = (localClocks[field] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let rts = (remoteClocks[field] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if !rts.isEmpty && !lts.isEmpty {
                let cmp = compareTS(rts, lts)
                let win = hasPendingLocal ? (cmp > 0) : (cmp >= 0)
                clocks[field] = win ? rts : lts
                return win
            }
            if !rts.isEmpty {
                clocks[field] = rts
                return true
            }
            if !lts.isEmpty {
                clocks[field] = lts
            }
            return !hasPendingLocal && remoteRev >= localRev
        }

        func pick<T>(_ field: String, localVal: T, remoteVal: T) -> T {
            useRemote(for: field) ? remoteVal : localVal
        }

        var merged = local
        merged.title = pick("title", localVal: local.title, remoteVal: remote.title)
        if useRemote(for: "due_date") {
            merged.dueDate = remote.dueDate
            merged.dueBucket = remote.dueBucket
            merged.dueLabel = remote.dueLabel
        } else {
            merged.dueDate = local.dueDate
            merged.dueBucket = local.dueBucket
            merged.dueLabel = local.dueLabel
        }
        merged.listName = pick("list_name", localVal: local.listName, remoteVal: remote.listName)
        merged.done = pick("done", localVal: local.done, remoteVal: remote.done)
        merged.subtasks = pick("subtasks", localVal: local.subtasks, remoteVal: remote.subtasks)
        merged.sortKey = pick("sort_key", localVal: local.sortKey, remoteVal: remote.sortKey)
        merged.deletedAt = pick("deleted_at", localVal: local.deletedAt, remoteVal: remote.deletedAt)
        if localClocks["excerpt"] != nil || remoteClocks["excerpt"] != nil {
            merged.excerpt = pick("excerpt", localVal: local.excerpt, remoteVal: remote.excerpt)
        } else if merged.excerpt == nil {
            merged.excerpt = remote.excerpt
        }

        if let rRev = remote.syncRev {
            merged.syncRev = max(localRev, rRev)
        }
        if merged.sourceRef == nil {
            merged.sourceKind = remote.sourceKind
            merged.sourceRef = remote.sourceRef
            merged.sourceLabel = remote.sourceLabel
        }
        merged.fieldClocks = clocks.isEmpty ? nil : clocks
        return merged
    }

    public static func sortTodos(_ items: [TodoItem]) -> [TodoItem] {
        items.sorted { lhs, rhs in
            let lk = lhs.sortKey ?? ""
            let rk = rhs.sortKey ?? ""
            if lk != rk {
                if lk.isEmpty { return false }
                if rk.isEmpty { return true }
                return lk < rk
            }
            return lhs.id < rhs.id
        }
    }

    public static func assignMissingSortKeys(_ items: [TodoItem]) -> [TodoItem] {
        guard items.contains(where: { ($0.sortKey ?? "").isEmpty }) else {
            return sortTodos(items)
        }
        let keys = FractionalIndex.initial(count: items.count)
        var out = items
        for idx in out.indices where (out[idx].sortKey ?? "").isEmpty {
            out[idx].sortKey = keys[idx]
        }
        return sortTodos(out)
    }

    private static func cleanClocks(_ raw: [String: String]?) -> [String: String] {
        var clocks = raw ?? [:]
        // Drop legacy non-canonical clock keys so due fields always converge under "due_date".
        clocks.removeValue(forKey: "due_bucket")
        clocks.removeValue(forKey: "due_label")
        return clocks
    }

    private static func parseTS(_ s: String) -> ParsedTS? {
        if let parsed = parseRFC3339(s, suffix: "") {
            return parsed
        }
        let bytes = Array(s.utf8)
        if let zIdx = bytes.firstIndex(of: 90), zIdx > 0, zIdx + 1 < bytes.count, bytes[zIdx + 1] == 45 {
            let iso = String(decoding: bytes[0...zIdx], as: UTF8.self)
            let suffix = String(decoding: bytes[(zIdx + 2)...], as: UTF8.self)
            return parseRFC3339(iso, suffix: suffix)
        }
        return nil
    }

    private static func parseRFC3339(_ s: String, suffix: String) -> ParsedTS? {
        let bytes = Array(s.utf8)
        guard bytes.count >= 20,
              bytes[4] == 45, bytes[7] == 45, bytes[10] == 84,
              bytes[13] == 58, bytes[16] == 58,
              let year = parseDigits(bytes, 0, 4),
              let month = parseDigits(bytes, 5, 2),
              let day = parseDigits(bytes, 8, 2),
              let hour = parseDigits(bytes, 11, 2),
              let minute = parseDigits(bytes, 14, 2),
              let second = parseDigits(bytes, 17, 2),
              month >= 1, month <= 12,
              day >= 1, day <= daysInMonth(year: year, month: month),
              hour <= 23, minute <= 59, second <= 59 else {
            return nil
        }

        var idx = 19
        var nanos: Int32 = 0
        if idx < bytes.count && bytes[idx] == 46 {
            idx += 1
            let fracStart = idx
            var scale: Int32 = 100_000_000
            while idx < bytes.count && bytes[idx] >= 48 && bytes[idx] <= 57 {
                if idx - fracStart >= 9 { return nil }
                nanos += Int32(bytes[idx] - 48) * scale
                scale /= 10
                idx += 1
            }
            if idx == fracStart { return nil }
        }

        guard let tzOffset = parseTimezoneOffset(bytes, from: idx) else {
            return nil
        }
        let days = daysFromCivil(year: Int64(year), month: Int64(month), day: Int64(day))
        let secs = days * 86_400 + Int64(hour) * 3600 + Int64(minute) * 60 + Int64(second) - tzOffset
        return ParsedTS(epochSeconds: secs, nanos: nanos, suffix: suffix)
    }

    private static func parseTimezoneOffset(_ bytes: [UInt8], from idx: Int) -> Int64? {
        guard idx < bytes.count else { return nil }
        if bytes[idx] == 90 {
            return idx + 1 == bytes.count ? 0 : nil
        }
        if bytes[idx] == 43 || bytes[idx] == 45 {
            let sign: Int64 = bytes[idx] == 43 ? 1 : -1
            guard idx + 6 == bytes.count, bytes[idx + 3] == 58,
                  let tzH = parseDigits(bytes, idx + 1, 2),
                  let tzM = parseDigits(bytes, idx + 4, 2),
                  tzH <= 23, tzM <= 59 else {
                return nil
            }
            return sign * (Int64(tzH) * 3600 + Int64(tzM) * 60)
        }
        return nil
    }

    private static func parseDigits(_ bytes: [UInt8], _ start: Int, _ count: Int) -> Int? {
        guard start + count <= bytes.count else { return nil }
        var value = 0
        for i in start..<(start + count) {
            let b = bytes[i]
            guard b >= 48 && b <= 57 else { return nil }
            value = value * 10 + Int(b - 48)
        }
        return value
    }

    private static func daysInMonth(year: Int, month: Int) -> Int {
        switch month {
        case 1, 3, 5, 7, 8, 10, 12: return 31
        case 4, 6, 9, 11: return 30
        case 2:
            let leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
            return leap ? 29 : 28
        default: return 0
        }
    }

    private static func daysFromCivil(year: Int64, month: Int64, day: Int64) -> Int64 {
        let yr = month <= 2 ? year - 1 : year
        let era = (yr >= 0 ? yr : yr - 399) / 400
        let yoe = yr - era * 400
        let mp = month + (month > 2 ? -3 : 9)
        let doy = (153 * mp + 2) / 5 + day - 1
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy
        return era * 146_097 + doe - 719_468
    }
}
