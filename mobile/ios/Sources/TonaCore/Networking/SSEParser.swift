// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public struct RawSSEFrame: Equatable, Sendable {
    public let event: String
    public let data: String

    public init(event: String, data: String) {
        self.event = event
        self.data = data
    }
}

private final class LockedSSEDecoder: @unchecked Sendable {
    private let lock = NSLock()
    private let decoder = TonaJSONCoding.makeDecoder()

    func decode<T: Decodable>(_ type: T.Type, from data: Data) -> T? {
        lock.lock()
        defer { lock.unlock() }
        return try? decoder.decode(type, from: data)
    }
}

public struct SSEParser: Sendable {
    private static let sharedDecoder = LockedSSEDecoder()

    private var currentEvent: String = "message"
    private var dataLines: [String] = []
    private var dataBytes = 0
    private let decoderBox = LockedSSEDecoder()

    /// Per-frame cap on accumulated `data:` bytes. A chat delta is a few KiB; 4 MiB leaves room for a long
    /// `done` message while a hostile or broken server cannot grow memory without bound.
    public static let maxFrameBytes = 4 * 1024 * 1024

    /// Set once a frame exceeded `maxFrameBytes`; the caller must end the stream with `invalid_stream`.
    public private(set) var overflowed = false

    public init() {}

    public mutating func feedLine(_ rawLine: String) -> RawSSEFrame? {
        let line = rawLine.hasSuffix("\r") ? String(rawLine.dropLast()) : rawLine
        if line.isEmpty {
            return flushFrame()
        }
        if line.hasPrefix(":") {
            return nil
        }
        if line.hasPrefix("event:") {
            currentEvent = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
            return nil
        }
        if line.hasPrefix("data:") {
            let value = String(line.dropFirst(5))
            let trimmed = value.hasPrefix(" ") ? String(value.dropFirst()) : value
            dataBytes += trimmed.utf8.count + 1
            if dataBytes > Self.maxFrameBytes {
                overflowed = true
                dataLines.removeAll()
                return nil
            }
            dataLines.append(trimmed)
            return nil
        }
        return nil
    }

    public mutating func finish() -> RawSSEFrame? {
        flushFrame()
    }

    /// Decodes a chat stream event reusing this parser's single `JSONDecoder` instance.
    public func decodeChatEvent(from frame: RawSSEFrame) -> ChatStreamEvent? {
        Self.decodeChatEvent(from: frame, using: decoderBox, language: L10n.systemDefault())
    }

    /// Decodes a chat stream event reusing a single shared `JSONDecoder` instance.
    public static func decodeChatEvent(from frame: RawSSEFrame) -> ChatStreamEvent? {
        decodeChatEvent(from: frame, using: sharedDecoder, language: L10n.systemDefault())
    }

    /// Decodes a chat stream event with fallback error strings resolved in the given language.
    public static func decodeLocalizedChatEvent(from frame: RawSSEFrame, language: AppLanguage) -> ChatStreamEvent? {
        decodeChatEvent(from: frame, using: sharedDecoder, language: language)
    }

    private mutating func flushFrame() -> RawSSEFrame? {
        dataBytes = 0
        guard !dataLines.isEmpty else {
            currentEvent = "message"
            return nil
        }
        let frame = RawSSEFrame(
            event: currentEvent.isEmpty ? "message" : currentEvent,
            data: dataLines.joined(separator: "\n")
        )
        currentEvent = "message"
        dataLines.removeAll(keepingCapacity: true)
        return frame
    }

    private static func decodeChatEvent(
        from frame: RawSSEFrame,
        using decoder: LockedSSEDecoder,
        language: AppLanguage
    ) -> ChatStreamEvent? {
        guard let payload = frame.data.data(using: .utf8) else { return nil }

        switch frame.event {
        case "start":
            if let meta = decoder.decode(ChatMeta.self, from: payload) {
                return .start(meta)
            }
        case "delta":
            struct DeltaPayload: Decodable {
                let text: String?
                let reasoning: String?
                let scope: String?
            }
            if let delta = decoder.decode(DeltaPayload.self, from: payload) {
                if delta.scope?.lowercased() == "local" { return .droppedLocalScope }
                return .delta(text: delta.text ?? "", reasoning: delta.reasoning ?? "")
            }
        case "done":
            if let msg = decoder.decode(ChatMessage.self, from: payload) {
                return .done(msg)
            }
        case "context_too_long":
            struct ContextPayload: Decodable {
                let message: String?
                let lookbackEnabled: Bool?
                enum CodingKeys: String, CodingKey {
                    case message
                    case lookbackEnabled = "lookback_enabled"
                }
            }
            if let ctx = decoder.decode(ContextPayload.self, from: payload) {
                return .contextTooLong(
                    message: ctx.message ?? L10n.t("error.stream.contextTooLong", language: language),
                    lookbackEnabled: ctx.lookbackEnabled ?? false
                )
            }
        case "error":
            struct ErrorPayload: Decodable {
                let error: String?
                let message: String?
            }
            if let err = decoder.decode(ErrorPayload.self, from: payload) {
                return .error(
                    code: err.error ?? "error",
                    message: err.message ?? L10n.t("error.stream.failed", language: language)
                )
            }
        default:
            break
        }
        return nil
    }
}
