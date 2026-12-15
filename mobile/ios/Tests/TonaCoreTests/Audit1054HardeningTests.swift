// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class Audit1054HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1054-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testSaveNoteIfCurrentRejectsStaleGenerationAfterRevocationReset() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let noteA = CachedNote(
            path: "private/secret.md",
            name: "Secret",
            text: "Original secret body",
            rev: "r1",
            syncRev: 1,
            contentRev: "r1",
            bodyLoaded: true
        )
        try await store.seedIfEmpty(todos: [], notes: [noteA], documents: [], chats: [])
        let engine = SyncEngine(store: store, transport: nil, initialOffline: false)

        let capturedGen = await store.storeGeneration

        // Remote revocation wipes local workspace state and increments storeGeneration.
        try await store.reset()
        let genAfterReset = await store.storeGeneration
        XCTAssertNotEqual(capturedGen, genAfterReset)

        // Stale onDisappear note save from the revoked session must be a strict no-op.
        let saved = try await engine.saveNoteIfCurrent(
            path: "private/secret.md",
            name: "Secret",
            text: "Edited secret leaked during teardown",
            baseRev: "r1",
            syncRev: 1,
            expectedStoreGeneration: capturedGen
        )
        XCTAssertNil(saved)

        let outbox = await store.outbox()
        XCTAssertTrue(outbox.isEmpty, "Revoked session write must not enqueue an outbox op")
        let cached = await store.cachedNote(path: "private/secret.md")
        XCTAssertNil(cached, "Revoked session write must not re-insert note into wiped store")

        // Verify disk reload remains wiped.
        let reloaded = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let reloadedState = await reloaded.currentState()
        XCTAssertTrue(reloadedState.notes.isEmpty)
        XCTAssertTrue(reloadedState.outbox.isEmpty)
    }

    func testSaveNoteIfCurrentBlocksCrossServerWriteAfterServerSwitch() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let serverANote = CachedNote(
            path: "work/roadmap.md",
            name: "Roadmap",
            text: "Server A confidential roadmap",
            rev: "r4",
            syncRev: 4,
            contentRev: "r4",
            bodyLoaded: true
        )
        try await store.seedIfEmpty(todos: [], notes: [serverANote], documents: [], chats: [])
        let serverATransport = MockSyncTransport(notes: [serverANote])
        let engine = SyncEngine(store: store, transport: serverATransport, initialOffline: false)

        let genServerA = await store.storeGeneration

        // Switch from Server A to Server B: reset store and attach Server B transport.
        try await store.reset()
        let serverBNote = CachedNote(
            path: "personal/journal.md",
            name: "Journal",
            text: "Server B journal",
            rev: "r1",
            syncRev: 1,
            contentRev: "r1",
            bodyLoaded: true
        )
        try await store.seedIfEmpty(todos: [], notes: [serverBNote], documents: [], chats: [])
        let serverBTransport = MockSyncTransport(notes: [serverBNote])
        await engine.setTransport(serverBTransport)

        // Teardown save from Server A's NoteDetailView must not write into Server B's store or transport.
        let crossServerResult = try await engine.saveNoteIfCurrent(
            path: "work/roadmap.md",
            name: "Roadmap",
            text: "Server A edited draft",
            baseRev: "r4",
            syncRev: 4,
            expectedStoreGeneration: genServerA
        )
        XCTAssertNil(crossServerResult)

        let serverBPushCount = await serverBTransport.pushCallCount
        XCTAssertEqual(serverBPushCount, 0, "Stale Server A write must never push to Server B")
        let serverBNotes = await serverBTransport.currentServerNotes()
        XCTAssertEqual(Array(serverBNotes.keys).sorted(), ["personal/journal.md"])
        let storeNotes = await store.cachedNoteNodes()
        XCTAssertEqual(storeNotes.map(\.path), ["personal/journal.md"])
        let remainingOutbox = await store.outbox()
        XCTAssertTrue(remainingOutbox.isEmpty)

        // Current Server B session edits still succeed cleanly.
        let genServerB = await store.storeGeneration
        let serverBSaved = try await engine.saveNoteIfCurrent(
            path: "personal/journal.md",
            name: "Journal",
            text: "Server B updated journal",
            baseRev: "r1",
            syncRev: 1,
            expectedStoreGeneration: genServerB
        )
        XCTAssertEqual(serverBSaved?.text, "Server B updated journal")
        let updatedServerBNotes = await serverBTransport.currentServerNotes()
        XCTAssertEqual(updatedServerBNotes["personal/journal.md"]?.text, "Server B updated journal")
    }

    func testNoteDetailAndWorkspaceViewModelSessionIsolationGuards() throws {
        let root = iosRootURL()
        let noteView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NoteDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(noteView.contains("@State private var editSessionGeneration: UInt64?"))
        XCTAssertTrue(noteView.contains("workspaceVM.currentSessionGeneration"))
        XCTAssertTrue(noteView.contains("guard !appState.showOnboarding,"))
        XCTAssertTrue(noteView.contains("expectedSessionGeneration: capturedSessionGen"))

        let todoView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Todos/TodoDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(todoView.contains("@State private var sessionGeneration: UInt64?"))
        XCTAssertTrue(todoView.contains("guard !appState.showOnboarding,"))
        XCTAssertTrue(todoView.contains("expectedSessionGeneration: capturedGen"))

        let workspaceVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        let workspaceTodos = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel+Todos.swift"),
            encoding: .utf8
        )
        let workspaceCombined = workspaceVM + "\n" + workspaceTodos
        XCTAssertTrue(workspaceVM.contains("public var currentSessionGeneration: UInt64 { sessionGeneration }"))
        XCTAssertTrue(workspaceVM.contains("public func canMutate(expectedSessionGeneration: UInt64? = nil) -> Bool"))
        XCTAssertTrue(workspaceVM.contains("syncEngine.saveNoteIfCurrent("))
        let mutateGuardCount = workspaceCombined.components(
            separatedBy: "guard canMutate(expectedSessionGeneration: expectedSessionGeneration) else { return"
        ).count - 1
        XCTAssertGreaterThanOrEqual(
            mutateGuardCount,
            7,
            "All WorkspaceViewModel mutation entry points must check canMutate(expectedSessionGeneration:)"
        )

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appState.contains("isSessionActive: { [weak authCoordinator] in"))
        XCTAssertTrue(appState.contains("workspaceVM.invalidateSession()"))
    }
}
