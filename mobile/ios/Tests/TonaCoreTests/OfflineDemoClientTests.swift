// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import XCTest
@testable import TonaCore

final class OfflineDemoClientTests: XCTestCase {
    func testChatStreamAndCanvasWidgets() async throws {
        let client = OfflineDemoClient()
        let chats = try await client.listChats()
        XCTAssertGreaterThanOrEqual(chats.count, 3)

        let widgets = try await client.listCanvasWidgets(chatID: "c1")
        XCTAssertEqual(widgets.count, 2)

        let created = try await client.createChat(title: "")
        var sawDelta = false
        var finalMessage: ChatMessage?
        for try await event in client.streamMessage(chatID: created.id, content: "Check Sonnenberg invoice", attachments: []) {
            switch event {
            case .delta: sawDelta = true
            case let .done(msg): finalMessage = msg
            default: break
            }
        }
        XCTAssertTrue(sawDelta)
        XCTAssertNotNil(finalMessage)
        XCTAssertFalse(finalMessage?.citations?.isEmpty ?? true)
    }

    func testTodosDocumentsNotesAndSearch() async throws {
        let client = OfflineDemoClient()

        let createdTodo = try await client.createTodo(raw: "Order spare Viton seals", dueBucket: "today", listName: "Workshop")
        let toggled = try await client.toggleTodo(id: createdTodo.id)
        XCTAssertTrue(toggled.done)

        let uploaded = try await client.uploadDocument(filename: "receipt.pdf", data: Data([0x25, 0x50, 0x44, 0x46]))
        XCTAssertEqual(uploaded.folder, "Cloud / AWS")

        let notes = try await client.listNoteTree()
        XCTAssertEqual(notes.count, 3)
        let versions = try await client.listNoteVersions(path: notes[0].path)
        XCTAssertEqual(versions.count, 3)
        let v1Text = try await client.getNoteVersionText(path: notes[0].path, versionID: versions[0].id)
        XCTAssertTrue(v1Text.contains("Initial inspection"))

        let hits = try await client.search(query: "Helios", limit: 5)
        XCTAssertFalse(hits.isEmpty)

        let transcript = try await client.transcribeAudio(wavData: Data(repeating: 0, count: 64), filename: "clip.wav", language: "en")
        XCTAssertFalse(transcript.text.isEmpty)
    }
}
