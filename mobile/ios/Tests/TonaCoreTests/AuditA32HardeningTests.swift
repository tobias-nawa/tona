// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class AuditA32HardeningTests: XCTestCase {
    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }

    private func source(_ relativePath: String) throws -> String {
        try String(contentsOf: iosRootURL().appendingPathComponent(relativePath), encoding: .utf8)
    }

    // MARK: - Compact summaries after local content (parity with Go filterChatForPairedDevice)

    func testCompactSummaryAfterLocalMessageIsDropped() {
        let chat = ChatDetail(id: "c1", title: "Plan", messages: [
            ChatMessage(id: "m1", role: "user", content: "shared question"),
            ChatMessage(id: "m2", role: "compact", content: "summary before local"),
            ChatMessage(id: "m3", role: "user", content: "secret", scope: "local"),
            ChatMessage(id: "m4", role: "compact", content: "summary mentioning secret"),
            ChatMessage(id: "m5", role: "assistant", content: "shared answer"),
        ])
        let filtered = chat.filteringLocalScope()
        XCTAssertEqual(filtered.messages.map(\.id), ["m1", "m2", "m5"])
    }

    func testCompactSummaryAfterLocalAttachmentIsDropped() {
        let local = ChatAttachment(name: "tax.pdf", kind: "document", mime: "application/pdf", scope: "local")
        let chat = ChatDetail(id: "c2", title: "Docs", messages: [
            ChatMessage(id: "a1", role: "user", content: "see file", attachments: [local]),
            ChatMessage(id: "a2", role: "compact", content: "summary of the file"),
            ChatMessage(id: "a3", role: "assistant", content: "ok"),
        ])
        let filtered = chat.filteringLocalScope()
        XCTAssertEqual(filtered.messages.map(\.id), ["a1", "a3"])
        XCTAssertNil(filtered.messages.first?.attachments)
    }

    func testCompactSummaryWithoutLocalContentIsKept() {
        let chat = ChatDetail(id: "c3", title: "Plain", messages: [
            ChatMessage(id: "p1", role: "user", content: "hello"),
            ChatMessage(id: "p2", role: "compact", content: "summary"),
        ])
        XCTAssertEqual(chat.filteringLocalScope().messages.map(\.id), ["p1", "p2"])
    }

    // MARK: - Streaming: a local-scope delta drops the streamed text

    func testDeltaWithLocalScopeDecodesToDropEvent() {
        var parser = SSEParser()
        var events: [ChatStreamEvent] = []
        for line in [
            "event: delta", "data: {\"text\":\"visible\",\"reasoning\":\"\"}", "",
            "event: delta", "data: {\"text\":\"secret\",\"reasoning\":\"\",\"scope\":\"local\"}", "",
        ] {
            if let frame = parser.feedLine(line), let event = parser.decodeChatEvent(from: frame) {
                events.append(event)
            }
        }
        XCTAssertEqual(events, [.delta(text: "visible", reasoning: ""), .droppedLocalScope])
    }

    func testChatViewModelDiscardsStreamAfterDrop() throws {
        let vm = try source("Sources/TonaApp/State/ChatViewModel.swift")
        XCTAssertTrue(vm.contains("case .droppedLocalScope:\n            streamBuffer.drop()"))
        let doneRange = try XCTUnwrap(vm.range(of: "case let .done(message):"))
        let doneSlice = String(vm[doneRange.lowerBound...])
        XCTAssertTrue(doneSlice.contains("let wasDropped = streamBuffer.isDropped"))
        XCTAssertTrue(doneSlice.contains("guard !wasDropped else { return }"))
        let buffer = try source("Sources/TonaApp/State/ChatStreamBuffer.swift")
        XCTAssertTrue(buffer.contains("guard !delta.isEmpty, !isDropped else { return }"))
    }

    // MARK: - Invalidated chat without cached detail fails closed

    func testReconcileStaleChatWriteClearsInvalidatedActiveChat() throws {
        let vm = try source("Sources/TonaApp/State/ChatViewModel.swift")
        let start = try XCTUnwrap(vm.range(of: "private func reconcileStaleChatWrite("))
        let end = try XCTUnwrap(vm.range(of: "private func isCurrentSelection(", range: start.upperBound..<vm.endIndex))
        let slice = String(vm[start.lowerBound..<end.lowerBound])
        XCTAssertTrue(slice.contains("} else if activeChat?.id == id { clearEvictedActiveChat() }"))
    }

    // MARK: - Note detail: eviction after version fetch and reload during reload

    func testNoteDetailChecksCacheAfterVersionFetchAndRerunsPendingReload() throws {
        let detail = try source("Sources/TonaApp/Views/Notes/NoteDetailView.swift")
        let start = try XCTUnwrap(detail.range(of: "private func refreshVersions("))
        let end = try XCTUnwrap(detail.range(of: "private func reloadIfInvalidated()", range: start.upperBound..<detail.endIndex))
        let slice = String(detail[start.lowerBound..<end.lowerBound])
        XCTAssertTrue(slice.contains("offlineStore.cachedNote(path:"))
        XCTAssertTrue(slice.contains("guard isCached else { return dismissUnavailableNote() }"))
        XCTAssertTrue(detail.contains("if isReloading { reloadPending = true }"))
        XCTAssertTrue(detail.contains(".onChange(of: isReloading)"))
        XCTAssertTrue(detail.contains("guard !nowReloading, reloadPending else { return }"))
    }

    // MARK: - Search: evictions and sync changes during a search

    func testSearchRechecksStoreAfterEvictionOrSyncChange() throws {
        let search = try source("Sources/TonaApp/State/WorkspaceViewModel+Search.swift")
        XCTAssertTrue(search.contains("searchEvictionGeneration &+= 1"))
        XCTAssertTrue(search.contains("offlineStore.syncMutationGeneration != syncGen || searchEvictionGeneration != evictionGen"))
        let perform = try XCTUnwrap(search.range(of: "public func performSearch("))
        let slice = String(search[perform.lowerBound...])
        let commits = slice.components(separatedBy: "await commitSearchHits(").count - 1
        XCTAssertEqual(commits, 2, "Remote and offline results must both go through commitSearchHits")
        XCTAssertFalse(slice.contains("searchHits = offlineHits"))
    }
}
