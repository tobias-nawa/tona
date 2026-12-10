// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import XCTest
@testable import TonaCore

final class SSEParserTests: XCTestCase {
    func testParsesStartDeltaDoneEvents() {
        let lines = [
            "event: start",
            "data: {\"id\":\"chat1\",\"title\":\"Invoices\",\"created\":\"2026-04-11T09:00:00Z\",\"updated\":\"2026-04-11T09:00:00Z\"}",
            "",
            ": keep-alive comment",
            "event: delta",
            "data: {\"text\":\"Hello \",\"reasoning\":\"\"}",
            "",
            "event: delta",
            "data: {\"text\":\"world\",\"reasoning\":\"thinking\"}",
            "",
            "event: done",
            "data: {\"role\":\"assistant\",\"content\":\"Hello world\",\"time\":\"2026-04-11T09:00:02Z\"}",
            "",
        ]

        var parser = SSEParser()
        var events: [ChatStreamEvent] = []
        for line in lines {
            if let frame = parser.feedLine(line), let event = SSEParser.decodeChatEvent(from: frame) {
                events.append(event)
            }
        }

        XCTAssertEqual(events.count, 4)
        if case let .start(meta) = events[0] {
            XCTAssertEqual(meta.id, "chat1")
            XCTAssertEqual(meta.title, "Invoices")
        } else {
            XCTFail("Expected start event")
        }
        XCTAssertEqual(events[1], .delta(text: "Hello ", reasoning: ""))
        XCTAssertEqual(events[2], .delta(text: "world", reasoning: "thinking"))
        if case let .done(msg) = events[3] {
            XCTAssertEqual(msg.role, "assistant")
            XCTAssertEqual(msg.content, "Hello world")
        } else {
            XCTFail("Expected done event")
        }
    }

    func testParsesErrorAndContextTooLong() {
        var parser = SSEParser()
        _ = parser.feedLine("event: context_too_long\r")
        _ = parser.feedLine("data: {\"error\":\"context_too_long\",\"message\":\"Too long\",\"lookback_enabled\":true}\r")
        let frame = parser.feedLine("\r")
        XCTAssertNotNil(frame)
        let event = frame.flatMap(SSEParser.decodeChatEvent)
        XCTAssertEqual(event, .contextTooLong(message: "Too long", lookbackEnabled: true))
    }

    func testInstanceDecodeChatEventReusesDecoderAcrossFrames() {
        var parser = SSEParser()
        let lines = [
            "event: delta",
            "data: {\"text\":\"Alpha\",\"reasoning\":\"\"}",
            "",
            "event: delta",
            "data: {\"text\":\"Beta\",\"reasoning\":\"\"}",
            "",
        ]
        var decoded: [ChatStreamEvent] = []
        for line in lines {
            if let frame = parser.feedLine(line), let event = parser.decodeChatEvent(from: frame) {
                decoded.append(event)
            }
        }
        XCTAssertEqual(decoded, [
            .delta(text: "Alpha", reasoning: ""),
            .delta(text: "Beta", reasoning: ""),
        ])
    }

    func testChatMessageDeterministicStableIDAndCodablePersistence() throws {
        let jsonWithoutID = Data(
            #"{"role":"assistant","content":"Invoice total is 42 EUR","time":"2026-04-11T09:00:02Z"}"#.utf8
        )
        let decoder = TonaJSONCoding.makeDecoder()
        let first = try decoder.decode(ChatMessage.self, from: jsonWithoutID)
        let second = try decoder.decode(ChatMessage.self, from: jsonWithoutID)

        XCTAssertEqual(first.id, second.id)
        let expectedID = ChatMessage.stableFallbackID(
            role: "assistant",
            time: first.time,
            content: "Invoice total is 42 EUR"
        )
        XCTAssertEqual(first.id, expectedID)

        // Persisting and decoding preserves explicit message IDs.
        let explicit = ChatMessage(id: "msg-stable-99", role: "user", content: "Check invoice", time: first.time)
        let encoded = try TonaJSONCoding.makeEncoder().encode(explicit)
        let roundTripped = try decoder.decode(ChatMessage.self, from: encoded)
        XCTAssertEqual(roundTripped.id, "msg-stable-99")
    }
}
