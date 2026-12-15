// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class AuditA26HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audita26-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func readWorkspaceStateText(in dir: URL) throws -> String {
        try String(contentsOf: dir.appendingPathComponent("workspace-state.json"), encoding: .utf8)
    }

    // MARK: - 1. saveNoteIfCurrent eviction and NoteDetailView dismissal invariants

    func testSaveNoteIfCurrentReturnsNilWhenEvictedDuringSync() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let note = CachedNote(
            path: "private/secret-note.md", name: "SecretNote", text: "Initial body",
            rev: "r1", syncRev: 1, contentRev: "r1", bodyLoaded: true
        )
        try await store.seedIfEmpty(todos: [], notes: [note], documents: [], chats: [])
        let gen1 = await store.storeGeneration

        // Case A: Server rejects note.save as local-only during finishLocalMutation().
        let localRejectTransport = AuditA26SyncTransport(
            rejectNoteReason: "note is local-only",
            pullResponse: SyncPullResponse(cursor: 10)
        )
        let engine = SyncEngine(store: store, transport: localRejectTransport, initialOffline: false)
        let savedLocal = try await engine.saveNoteIfCurrent(
            path: "private/secret-note.md", name: "SecretNote", text: "Updated secret draft",
            baseRev: "r1", syncRev: 1, expectedStoreGeneration: gen1
        )
        XCTAssertNil(savedLocal, "saveNoteIfCurrent must return nil when note is evicted as local-only")
        let cachedAfterLocal = await store.cachedNote(path: "private/secret-note.md")
        XCTAssertNil(cachedAfterLocal)

        // Case B: Server pull delta deletes the note during finishLocalMutation().
        try await store.cacheNotePage(NotePage(path: "shared/ephemeral.md", name: "Ephemeral", text: "Body v1", rev: "r1", syncRev: 1))
        let deletePullTransport = AuditA26SyncTransport(
            pullResponse: SyncPullResponse(
                cursor: 11,
                notes: [CachedNote(path: "shared/ephemeral.md", name: "Ephemeral", text: "", rev: "2", syncRev: 2, deletedAt: Date())]
            )
        )
        await engine.setTransport(deletePullTransport)
        let savedDeleted = try await engine.saveNoteIfCurrent(
            path: "shared/ephemeral.md", name: "Ephemeral", text: "Edited right before delete",
            baseRev: "r1", syncRev: 1, expectedStoreGeneration: gen1
        )
        XCTAssertNil(savedDeleted, "saveNoteIfCurrent must return nil when pull delta deletes note")
        let cachedAfterDelete = await store.cachedNote(path: "shared/ephemeral.md")
        XCTAssertNil(cachedAfterDelete)

        // Case C: Shared note saved normally still returns the cached NotePage.
        try await store.cacheNotePage(NotePage(path: "shared/keep.md", name: "Keep", text: "Original", rev: "r1", syncRev: 1))
        await engine.setTransport(AuditA26SyncTransport(pullResponse: SyncPullResponse(cursor: 12)))
        let savedOK = try await engine.saveNoteIfCurrent(
            path: "shared/keep.md", name: "Keep", text: "Updated body",
            baseRev: "r1", syncRev: 1, expectedStoreGeneration: gen1
        )
        XCTAssertEqual(savedOK?.text, "Updated body")
    }

    func testNoteDetailViewEvictionDismissalWiringInvariants() throws {
        let root = iosRootURL()
        let detail = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NoteDetailView.swift"),
            encoding: .utf8
        )

        // reloadIfInvalidated must check cachedNote == nil before guard appState.isHostReachable.
        let reloadStart = try XCTUnwrap(detail.range(of: "private func reloadIfInvalidated() async"))
        let toggleStart = try XCTUnwrap(
            detail.range(of: "private func toggleEditMode()", range: reloadStart.upperBound..<detail.endIndex)
        )
        let reloadSlice = String(detail[reloadStart.lowerBound..<toggleStart.lowerBound])
        let cachedCheckRange = try XCTUnwrap(reloadSlice.range(of: "appState.offlineStore.cachedNote(path: cleanPath)"))
        let reachableRange = try XCTUnwrap(reloadSlice.range(of: "guard appState.isHostReachable else { return }"))
        XCTAssertLessThan(cachedCheckRange.lowerBound, reachableRange.lowerBound)
        XCTAssertTrue(reloadSlice.contains("dismissUnavailableNote()"))

        // resolvePostSave must accept optional saved NotePage and dismiss on nil or evicted note.
        let postSaveStart = try XCTUnwrap(detail.range(of: "private func resolvePostSave("))
        let beginEditStart = try XCTUnwrap(
            detail.range(of: "private func beginEditingIfLoaded()", range: postSaveStart.upperBound..<detail.endIndex)
        )
        let postSaveSlice = String(detail[postSaveStart.lowerBound..<beginEditStart.lowerBound])
        XCTAssertTrue(postSaveSlice.contains("saved: NotePage?"))
        XCTAssertTrue(postSaveSlice.contains("appState.offlineStore.cachedNote(path: pathToSave)"))
        XCTAssertTrue(postSaveSlice.contains("dismissUnavailableNote()"))

        // beginEditingIfLoaded / reloadBeforeEdit must dismiss when note is evicted.
        let editSlice = String(detail[beginEditStart.lowerBound...])
        XCTAssertTrue(editSlice.contains("appState.offlineStore.cachedNote(path: cleanPath)"))
        XCTAssertTrue(editSlice.contains("dismissUnavailableNote()"))
        XCTAssertTrue(detail.contains("private func clearUnavailableNote()"))
        XCTAssertTrue(detail.contains("private func dismissUnavailableNote()"))

        let workspaceVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        let saveStart = try XCTUnwrap(workspaceVM.range(of: "public func saveNotePage("))
        let versionsStart = try XCTUnwrap(
            workspaceVM.range(of: "public func fetchNoteVersions(", range: saveStart.upperBound..<workspaceVM.endIndex)
        )
        let saveSlice = String(workspaceVM[saveStart.lowerBound..<versionsStart.lowerBound])
        XCTAssertTrue(saveSlice.contains("let saved = try await syncEngine.saveNoteIfCurrent("))
        XCTAssertTrue(saveSlice.contains("await loadNotes()"))
    }

    // MARK: - 2. Incremental sync purges deleted and local-scope notes and todos from disk

    func testIncrementalSyncPurgesDeletedAndLocalNotesFromDisk() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let keepNote = CachedNote(
            path: "shared/keep.md", name: "Keep Title", text: "Shared body content",
            rev: "r1", syncRev: 1, updatedLabel: "Today", snippet: "Shared snippet", bodyLoaded: true
        )
        let delNote = CachedNote(
            path: "shared/deleted.md", name: "DeletedSecretTitle", text: "DeletedSecretBody",
            rev: "r2", syncRev: 2, updatedLabel: "DeletedTimeLabel", snippet: "DeletedSecretSnippet", bodyLoaded: true
        )
        let localNote = CachedNote(
            path: "private/local.md", name: "LocalSecretTitle", text: "LocalSecretBody",
            rev: "r3", syncRev: 3, updatedLabel: "LocalTimeLabel", snippet: "LocalSecretSnippet", bodyLoaded: true
        )
        try await store.seedIfEmpty(todos: [], notes: [keepNote, delNote, localNote], documents: [], chats: [])

        let delta = SyncPullResponse(
            cursor: 20,
            notes: [
                CachedNote(path: "shared/deleted.md", name: "DeletedSecretTitle", text: "", rev: "3", syncRev: 3, deletedAt: Date()),
                CachedNote(path: "private/local.md", name: "LocalSecretTitle", text: "", rev: "4", syncRev: 4, scope: "local"),
                CachedNote(
                    path: "shared/ghost.md", name: "GhostSecretTitle", text: "",
                    rev: "5", syncRev: 5, snippet: "GhostSecretSnippet", deletedAt: Date()
                ),
            ]
        )
        try await store.applyPullDelta(delta)

        let state = await store.currentState()
        XCTAssertEqual(Array(state.notes.keys), ["shared/keep.md"])

        let rawJSON = try readWorkspaceStateText(in: dir)
        for leaked in [
            "DeletedSecretTitle", "DeletedSecretBody", "DeletedSecretSnippet", "DeletedTimeLabel",
            "LocalSecretTitle", "LocalSecretBody", "LocalSecretSnippet", "LocalTimeLabel",
            "GhostSecretTitle", "GhostSecretSnippet", "shared/deleted.md", "private/local.md", "shared/ghost.md",
        ] {
            XCTAssertFalse(rawJSON.contains(leaked), "workspace-state.json must not retain \(leaked)")
        }

        let reloaded = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let reloadedNotes = await reloaded.cachedNoteNodes()
        XCTAssertEqual(reloadedNotes.map(\.path), ["shared/keep.md"])
    }

    func testIncrementalSyncPurgesDeletedAndLocalTodosFromDisk() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        var keepTodo = TodoItem(id: "t-keep", title: "Keep Task", sortKey: "V", syncRev: 1)
        keepTodo.excerpt = "Keep excerpt"

        var delTodo = TodoItem(
            id: "t-del", title: "DeletedSecretTodoTitle",
            subtasks: [TodoSubtask(text: "DeletedSecretSubtask", done: false)], sortKey: "W", syncRev: 1
        ).withSource(TodoSource(kind: "note", ref: "notes/deleted-source.md", label: "DeletedSourceLabel"))
        delTodo.excerpt = "DeletedSecretExcerpt"

        var localTodo = TodoItem(
            id: "t-local", title: "LocalSecretTodoTitle",
            subtasks: [TodoSubtask(text: "LocalSecretSubtask", done: false)], sortKey: "X", syncRev: 1
        ).withSource(TodoSource(kind: "document", ref: "doc-secret-local", label: "LocalSourceLabel"))
        localTodo.excerpt = "LocalSecretExcerpt"

        try await store.seedIfEmpty(todos: [keepTodo, delTodo, localTodo], notes: [], documents: [], chats: [])

        var ghostTodo = TodoItem(id: "t-ghost", title: "GhostDeletedTodo", deletedAt: Date(), syncRev: 2)
            .withSource(TodoSource(kind: "note", ref: "notes/ghost-source.md", label: "GhostSourceLabel"))
        ghostTodo.excerpt = "GhostSecretExcerpt"

        let delta = SyncPullResponse(
            cursor: 30,
            todos: [
                TodoItem(id: "t-del", title: "", deletedAt: Date(), syncRev: 2),
                TodoItem(id: "t-local", title: "", syncRev: 2, scope: "local"),
                ghostTodo,
            ]
        )
        try await store.applyPullDelta(delta)

        let state = await store.currentState()
        XCTAssertEqual(state.todos.map(\.id), ["t-keep"])
        let active = await store.activeTodos()
        XCTAssertEqual(active.map(\.id), ["t-keep"])

        let rawJSON = try readWorkspaceStateText(in: dir)
        for leaked in [
            "DeletedSecretTodoTitle", "DeletedSecretSubtask", "DeletedSecretExcerpt",
            "notes/deleted-source.md", "DeletedSourceLabel",
            "LocalSecretTodoTitle", "LocalSecretSubtask", "LocalSecretExcerpt",
            "doc-secret-local", "LocalSourceLabel",
            "GhostDeletedTodo", "GhostSecretExcerpt", "notes/ghost-source.md", "GhostSourceLabel",
        ] {
            XCTAssertFalse(rawJSON.contains(leaked), "workspace-state.json must not retain \(leaked)")
        }
    }

    // MARK: - 3. PairingURLParser IPv6-only zone ID handling

    func testPairingURLHostSecurityRestrictsPercentZoneToValidIPv6Literals() throws {
        let token = String(repeating: "a1", count: 8)
        let rejectedHosts = [
            "localhost%2eattacker.com", "127.0.0.1%2eattacker.com", "192.168.1.50%00",
            "10.0.0.1%2f", "mac.local%2f", "box.lan%00.evil.com",
            "[localhost]", "[127.0.0.1]", "[mac.local]",
            "fe80::1%", "fe80::1%en0/evil", "fe80::1%en0%2f", "fe80::1%en0:80", "fe80::1%en 0",
            "foo:bar.local%en0", "foo:bar.local", "2001:db8::1%en0",
        ]
        for host in rejectedHosts {
            XCTAssertFalse(PairingURLParser.isPrivateLANHost(host), "Host must be rejected: \(host)")
        }

        let allowedHosts = [
            "fe80::1%en0", "[fe80::1%en0]", "[fe80::1%25en0]", "fe80::1%eth0.1_~-2",
            "::1%lo0", "[::1%lo0]", "fd12:3456::1%utun0",
            "localhost", "127.0.0.1", "192.168.1.50", "mac.local",
        ]
        for host in allowedHosts {
            XCTAssertTrue(PairingURLParser.isPrivateLANHost(host), "Expected private LAN host to be allowed: \(host)")
        }

        XCTAssertThrowsError(try PairingURLParser.parse("http://localhost%2eattacker.com:8667/#token=\(token)"))
        XCTAssertThrowsError(try PairingURLParser.parse("http://127.0.0.1%2eattacker.com:8667/#token=\(token)"))
    }

    // MARK: - 4. Sibling A: Local-only note rejections never persist paths or notices

    func testLocalScopeNoteRejectionNeverPersistsPathOrNotice() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let note = CachedNote(
            path: "private/payroll-2026.md", name: "Payroll", text: "Draft v1",
            rev: "r1", syncRev: 1, contentRev: "r1", bodyLoaded: true
        )
        try await store.seedIfEmpty(todos: [], notes: [note], documents: [], chats: [])

        // Seed an earlier non-local rejection and conflict notice for the same path.
        let (_, earlierOp) = try await store.saveNoteOffline(
            path: "private/payroll-2026.md", name: "Payroll", text: "Oversized", baseRev: "r1", syncRev: 1
        )
        try await store.quarantineOutboxOp(opID: earlierOp.opID, reason: "HTTP 413")
        try await store.cacheNotePage(note.asNotePage)
        let (_, conflictOp) = try await store.saveNoteOffline(
            path: "private/payroll-2026.md", name: "Payroll", text: "Conflict draft", baseRev: "r1", syncRev: 1
        )
        _ = try await store.recordPushResults(SyncPushResponse(results: [
            SyncPushResultItem(
                opID: conflictOp.opID, status: "conflict_copy",
                entityID: "private/payroll-2026.md", conflictCopy: "private/payroll-2026-conflict.md"
            ),
        ]))

        // Queue two edits and sync when server rejects as local-only.
        try await store.cacheNotePage(note.asNotePage)
        let (_, firstOp) = try await store.saveNoteOffline(
            path: "private/payroll-2026.md", name: "Payroll", text: "Edit 1", baseRev: "r1", syncRev: 1
        )
        await store.setInFlightOutboxOpIDs([firstOp.opID])
        _ = try await store.saveNoteOffline(
            path: "private/payroll-2026.md", name: "Payroll", text: "Edit 2", baseRev: "r1", syncRev: 1
        )

        let transport = AuditA26SyncTransport(rejectNoteReason: "note is local-only", pullResponse: SyncPullResponse(cursor: 40))
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let snap = await engine.syncNow()

        XCTAssertEqual(snap.syncState, .synced)
        XCTAssertEqual(snap.rejectedOpsCount, 0)
        XCTAssertNil(snap.lastRejectedMessage)
        XCTAssertTrue(snap.conflictNotices.isEmpty)

        let outboxAfter = await store.outbox()
        let rejectedAfter = await store.rejectedOps()
        let cachedAfter = await store.cachedNote(path: "private/payroll-2026.md")
        XCTAssertTrue(outboxAfter.isEmpty)
        XCTAssertTrue(rejectedAfter.isEmpty)
        XCTAssertNil(cachedAfter)

        let rawJSON = try readWorkspaceStateText(in: dir)
        XCTAssertFalse(rawJSON.contains("private/payroll-2026.md"))
        XCTAssertFalse(rawJSON.contains("payroll-2026"))
    }

    func testQuarantineOutboxLocalReasonAndEntityEvictionScrubRejectedOps() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let (_, directOp) = try await store.saveNoteOffline(
            path: "private/direct-local.md", name: "Direct", text: "Secret", baseRev: "0", syncRev: 0
        )
        try await store.quarantineOutboxOp(opID: directOp.opID, reason: "note is local-only")
        let rejectedAfterDirect = await store.rejectedOps()
        let cachedAfterDirect = await store.cachedNote(path: "private/direct-local.md")
        XCTAssertTrue(rejectedAfterDirect.isEmpty)
        XCTAssertNil(cachedAfterDirect)

        let (_, scrubNoteOp) = try await store.saveNoteOffline(
            path: "notes/evicted-later.md", name: "Evicted", text: "Draft", baseRev: "0", syncRev: 0
        )
        try await store.quarantineOutboxOp(opID: scrubNoteOp.opID, reason: "HTTP 413")
        let (scrubTodo, scrubTodoOp) = try await store.createTodoOffline(title: "Later evicted todo")
        try await store.quarantineOutboxOp(opID: scrubTodoOp.opID, reason: "invalid todo")
        let beforeEvictCount = await store.rejectedOps().count
        XCTAssertEqual(beforeEvictCount, 2)

        try await store.evictNote(path: "notes/evicted-later.md")
        try await store.applyPullDelta(SyncPullResponse(
            cursor: 41,
            todos: [TodoItem(id: scrubTodo.id, title: "", deletedAt: Date(), syncRev: 2)]
        ))
        let afterEvictRejected = await store.rejectedOps()
        XCTAssertTrue(afterEvictRejected.isEmpty)
    }

    // MARK: - 5. Sibling B: SSE done event with scope "local" is dropped and never cached

    func testSSELocalScopeDoneEventIsDroppedAndChatViewModelGuardsCache() throws {
        var parser = SSEParser()
        let lines = [
            "event: delta",
            "data: {\"text\":\"Private answer\",\"reasoning\":\"\"}",
            "",
            "event: done",
            "data: {\"role\":\"assistant\",\"content\":\"Private answer\",\"time\":\"2026-12-15T12:00:00Z\",\"scope\":\"local\"}",
            "",
        ]
        var events: [ChatStreamEvent] = []
        for line in lines {
            if let frame = parser.feedLine(line), let event = parser.decodeChatEvent(from: frame) {
                events.append(event)
            }
        }
        guard case let .done(doneMsg)? = events.last else {
            return XCTFail("Expected decoded done event")
        }
        XCTAssertTrue(doneMsg.isLocalScope)
        XCTAssertNil(ChatSelectionPolicy.sanitizedStreamMessage(doneMsg))

        let root = iosRootURL()
        let chatVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"),
            encoding: .utf8
        )
        let doneRange = try XCTUnwrap(chatVM.range(of: "case let .done(message):"))
        let doneSlice = String(chatVM[doneRange.lowerBound...])
        XCTAssertTrue(doneSlice.contains("streamBuffer.reset()"))
        XCTAssertTrue(doneSlice.contains("guard let sanitized = ChatSelectionPolicy.sanitizedStreamMessage(message) else { return }"))

        let refreshStart = try XCTUnwrap(chatVM.range(of: "private func refreshAfterStream("))
        let handleStart = try XCTUnwrap(
            chatVM.range(of: "private func handleStreamEvent(", range: refreshStart.upperBound..<chatVM.endIndex)
        )
        let refreshSlice = String(chatVM[refreshStart.lowerBound..<handleStart.lowerBound])
        let catchRange = try XCTUnwrap(refreshSlice.range(of: "} catch {"))
        let fallbackSlice = String(refreshSlice[catchRange.lowerBound...])
        XCTAssertFalse(
            fallbackSlice.contains("cacheChatDetail"),
            "Transient getChat failure after stream must never persist unverified stream messages"
        )
    }
}

private actor AuditA26SyncTransport: SyncTransportProtocol {
    let rejectNoteReason: String?
    let pullResponse: SyncPullResponse

    init(rejectNoteReason: String? = nil, pullResponse: SyncPullResponse) {
        self.rejectNoteReason = rejectNoteReason
        self.pullResponse = pullResponse
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        let results = request.ops.map { op -> SyncPushResultItem in
            if op.kind == .noteSave, let reason = rejectNoteReason {
                return SyncPushResultItem(opID: op.opID, status: "rejected", entityID: op.entityID, message: reason)
            }
            return SyncPushResultItem(opID: op.opID, status: "applied", entityID: op.entityID, noteRev: op.baseRev + 1)
        }
        return SyncPushResponse(results: results)
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        pullResponse
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        TonaDocument(id: "d-1", origName: filename, title: filename, folder: "Inbox", docDate: "2026-12-15", amount: "-")
    }
}
