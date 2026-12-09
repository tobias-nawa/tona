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

public struct SSEParser: Sendable {
    private var currentEvent: String = "message"
    private var dataLines: [String] = []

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
            dataLines.append(trimmed)
            return nil
        }
        return nil
    }

    public mutating func finish() -> RawSSEFrame? {
        flushFrame()
    }

    private mutating func flushFrame() -> RawSSEFrame? {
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

    public static func decodeChatEvent(from frame: RawSSEFrame) -> ChatStreamEvent? {
        guard let payload = frame.data.data(using: .utf8) else { return nil }
        let decoder = TonaJSONCoding.makeDecoder()

        switch frame.event {
        case "start":
            if let meta = try? decoder.decode(ChatMeta.self, from: payload) {
                return .start(meta)
            }
        case "delta":
            struct DeltaPayload: Decodable {
                let text: String?
                let reasoning: String?
            }
            if let delta = try? decoder.decode(DeltaPayload.self, from: payload) {
                return .delta(text: delta.text ?? "", reasoning: delta.reasoning ?? "")
            }
        case "done":
            if let msg = try? decoder.decode(ChatMessage.self, from: payload) {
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
            if let ctx = try? decoder.decode(ContextPayload.self, from: payload) {
                return .contextTooLong(
                    message: ctx.message ?? "Context limit reached.",
                    lookbackEnabled: ctx.lookbackEnabled ?? false
                )
            }
        case "error":
            struct ErrorPayload: Decodable {
                let error: String?
                let message: String?
            }
            if let err = try? decoder.decode(ErrorPayload.self, from: payload) {
                return .error(code: err.error ?? "error", message: err.message ?? "Stream failed.")
            }
        default:
            break
        }
        return nil
    }
}
