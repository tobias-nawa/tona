// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public struct NoteNode: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { path }
    public let path: String
    public let name: String
    public let virtual: Bool?
    public let scope: String?
    public let children: [NoteNode]?
    public let snippet: String?
    public let updatedLabel: String?

    enum CodingKeys: String, CodingKey {
        case path, name, virtual, scope, children, snippet
        case updatedLabel = "updated_label"
    }

    public init(
        path: String,
        name: String,
        virtual: Bool? = nil,
        children: [NoteNode]? = nil,
        snippet: String? = nil,
        updatedLabel: String? = nil,
        scope: String? = nil
    ) {
        self.path = path
        self.name = name
        self.virtual = virtual
        self.scope = scope
        self.children = children
        self.snippet = snippet
        self.updatedLabel = updatedLabel
    }

    public func flattenedPages() -> [NoteNode] {
        if scope?.lowercased() == "local" {
            return []
        }
        var result: [NoteNode] = []
        if virtual != true {
            result.append(self)
        }
        for child in children ?? [] {
            result.append(contentsOf: child.flattenedPages())
        }
        return result
    }
}

public struct NotePage: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { path }
    public let path: String
    public let name: String
    public var text: String
    public var rev: String
    public var syncRev: Int64?
    public var scope: String?

    enum CodingKeys: String, CodingKey {
        case path, name, text, rev, scope
        case syncRev = "sync_rev"
    }

    public init(
        path: String,
        name: String,
        text: String,
        rev: String = "1",
        syncRev: Int64? = nil,
        scope: String? = nil
    ) {
        self.path = path
        self.name = name
        self.text = text
        self.rev = rev
        self.syncRev = syncRev
        self.scope = scope
    }

    public var isLocalScope: Bool {
        scope?.lowercased() == "local" || Self.hasLocalFrontmatter(text)
    }

    private static let frontmatterScanLineLimit = 40
    private static let frontmatterQuoteChars = CharacterSet(charactersIn: "\"'")

    /// Reports whether Markdown text opens with YAML frontmatter declaring `scope: local`,
    /// mirroring Go `notes.HasLocalFrontmatter`.
    public static func hasLocalFrontmatter(_ text: String) -> Bool {
        guard text.hasPrefix("---\n") || text.hasPrefix("---\r\n") else {
            return false
        }
        let normalized = text.replacingOccurrences(of: "\r\n", with: "\n")
        let lines = normalized.split(separator: "\n", omittingEmptySubsequences: false)
        let limit = min(lines.count, frontmatterScanLineLimit)
        for idx in 1..<limit {
            let line = lines[idx].trimmingCharacters(in: .whitespacesAndNewlines)
            if line == "---" || line == "..." {
                return false
            }
            if let colon = line.firstIndex(of: ":") {
                let key = line[..<colon].trimmingCharacters(in: .whitespacesAndNewlines)
                let rawVal = line[line.index(after: colon)...].trimmingCharacters(in: .whitespacesAndNewlines)
                let val = rawVal.trimmingCharacters(in: frontmatterQuoteChars)
                if key.caseInsensitiveCompare("scope") == .orderedSame
                    && val.caseInsensitiveCompare("local") == .orderedSame {
                    return true
                }
            }
        }
        return false
    }

    public static func stripLineFragment(_ ref: String) -> String {
        ref.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false).first.map(String.init) ?? ref
    }
}

public struct NoteVersion: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let time: Date
    public let size: Int64
    public let label: String?

    public init(id: String, time: Date = Date(), size: Int64 = 0, label: String? = nil) {
        self.id = id
        self.time = time
        self.size = size
        self.label = label
    }

    public var displayLabel: String {
        if let label, !label.isEmpty { return label }
        let formatter = DateFormatter()
        formatter.dateFormat = "MMM dd, HH:mm"
        return formatter.string(from: time)
    }

    public static let currentSentinelID = "__current__"

    /// Orders raw server versions chronologically (oldest to newest) and appends a Current entry
    /// at the rightmost index so sliders scrub left (older) to right (Current).
    public static func chronologicalTimeline(
        from rawVersions: [NoteVersion],
        currentLabel: String = "Current"
    ) -> [NoteVersion] {
        let filtered = rawVersions.filter { $0.id != currentSentinelID }
        guard !filtered.isEmpty else { return [] }
        let ordered: [NoteVersion]
        if filtered.count >= 2,
           let first = filtered.first,
           let last = filtered.last,
           first.time < last.time {
            ordered = filtered
        } else {
            ordered = Array(filtered.reversed())
        }
        let current = NoteVersion(
            id: currentSentinelID,
            time: ordered.last?.time ?? Date(),
            size: ordered.last?.size ?? 0,
            label: currentLabel
        )
        return ordered + [current]
    }
}

public struct SearchHit: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { "\(kind):\(src):\(page ?? 0)" }
    public let kind: String
    public let src: String
    public let title: String
    public let loc: String?
    public let page: Int?
    public let snippet: String
    public let score: Double
    public let scope: String?

    public init(
        kind: String,
        src: String,
        title: String,
        snippet: String = "",
        page: Int? = nil,
        score: Double = 1.0,
        scope: String? = nil
    ) {
        self.kind = kind
        self.src = src
        self.title = title
        self.loc = nil
        self.page = page
        self.snippet = snippet
        self.score = score
        self.scope = scope
    }

    public var isLocalScope: Bool {
        scope?.lowercased() == "local"
    }

    public func matches(kind targetKind: String, src targetSrc: String) -> Bool {
        guard kind == targetKind else { return false }
        if kind == "note" {
            return NotePage.stripLineFragment(src) == NotePage.stripLineFragment(targetSrc)
        }
        return src == targetSrc
    }
}

public struct AudioTranscript: Codable, Equatable, Sendable {
    public let text: String
    public let language: String?
    public let duration: Double?

    public init(text: String, language: String? = nil, duration: Double? = nil) {
        self.text = text
        self.language = language
        self.duration = duration
    }
}
