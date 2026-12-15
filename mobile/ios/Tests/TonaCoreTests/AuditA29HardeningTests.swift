// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class AuditA29HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audita29-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }

    private func readWorkspaceStateText(in dir: URL) throws -> String {
        try String(contentsOf: dir.appendingPathComponent("workspace-state.json"), encoding: .utf8)
    }

    private func makeMockClient(
        handler: @escaping @Sendable (URLRequest) throws -> (HTTPURLResponse, Data)
    ) throws -> TonaHTTPClient {
        AuditA29MockURLProtocol.handlerBox.set(handler)
        let session = TonaHTTPClient.makeHardenedSession(protocolClasses: [AuditA29MockURLProtocol.self])
        let paired = PairedSession(
            serverName: "Audit Host",
            baseURL: try XCTUnwrap(URL(string: "http://127.0.0.1:8667")),
            cookieHeader: "tona_app_8667=tok",
            transport: .lan,
            deviceToken: "dev-tok",
            deviceID: "dev-1"
        )
        return TonaHTTPClient(pairedSession: paired, urlSession: session)
    }

    private static func okJSON(_ url: URL, _ body: String) -> (HTTPURLResponse, Data) {
        let resp = HTTPURLResponse(
            url: url, statusCode: 200, httpVersion: nil,
            headerFields: ["Content-Type": "application/json"]
        )!
        return (resp, Data(body.utf8))
    }

    // MARK: - D6-1: All-local chat returned by GET /api/chats/{id} without top-level scope

    func testAllLocalChatWithoutTopLevelScopeIsDetectedAndEvicted() async throws {
        let dir = makeTempDirectory()
        defer {
            AuditA29MockURLProtocol.handlerBox.set(nil)
            try? FileManager.default.removeItem(at: dir)
        }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let staleDetail = ChatDetail(
            id: "chat-all-local", title: "StaleSecretChatTitle",
            messages: [ChatMessage(role: "user", content: "Old shared turn")]
        )
        let staleWidget = CanvasWidget(
            id: "w-stale", type: "text", title: "StaleWidgetSecret", content: CanvasContent(text: "stale")
        )
        try await store.cacheChatDetail(staleDetail, widgets: [staleWidget])

        // Go chats.Chat wire JSON omits top-level "scope"; all non-compact messages have "scope":"local".
        let goAllLocalJSON = """
        {
          "id": "chat-all-local", "title": "SecretLocalPromptTitle",
          "created": "2026-12-15T10:00:00Z", "updated": "2026-12-15T10:05:00Z",
          "messages": [
            {"role": "user", "content": "SecretLocalPromptTitle", "scope": "local", "time": "2026-12-15T10:01:00Z"},
            {"role": "compact", "content": "Summary", "time": "2026-12-15T10:02:00Z"},
            {"role": "assistant", "content": "LocalReplySecret", "scope": "local", "time": "2026-12-15T10:03:00Z"}
          ]
        }
        """
        let client = try makeMockClient { req in Self.okJSON(req.url!, goAllLocalJSON) }

        let fetched = try await client.getChat(id: "chat-all-local")
        XCTAssertTrue(fetched.isLocalScope)
        XCTAssertEqual(fetched.scope, "local")
        XCTAssertTrue(fetched.messages.isEmpty)
        XCTAssertEqual(fetched.title, "")

        try await store.cacheChatDetail(fetched, widgets: [staleWidget])
        let cachedDetail = await store.cachedChatDetail(id: "chat-all-local")
        let cachedWidgets = await store.cachedCanvasWidgets(chatID: "chat-all-local")
        let cachedChats = await store.cachedChats()
        XCTAssertNil(cachedDetail)
        XCTAssertTrue(cachedWidgets.isEmpty)
        XCTAssertFalse(cachedChats.contains(where: { $0.id == "chat-all-local" }))

        let rawJSON = try readWorkspaceStateText(in: dir)
        for leaked in ["SecretLocalPromptTitle", "StaleSecretChatTitle", "LocalReplySecret", "StaleWidgetSecret"] {
            XCTAssertFalse(rawJSON.contains(leaked), "workspace-state.json must not retain \(leaked)")
        }
        XCTAssertFalse(ChatDetail(id: "chat-empty", title: "New chat", messages: []).isLocalScope)
    }

    // MARK: - D6-2: Initial since=0 pull promotes to reset snapshot

    func testInitialCursorZeroPullEvictsStaleRESTItemsAndPreservesOutbox() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let staleTodo = TodoItem(id: "t-stale", title: "StaleRESTTodo", sortKey: "U", syncRev: 1)
        let staleNote = CachedNote(path: "private/stale.md", name: "Stale", text: "StaleRESTNoteBody", rev: "1", syncRev: 1)
        let staleDoc = TonaDocument(
            id: "d-stale", origName: "stale.pdf", title: "StaleRESTDoc",
            folder: "Tax", docDate: "2026-01-01", amount: "1.00"
        )
        let staleChat = ChatDetail(
            id: "c-stale", title: "StaleRESTChat",
            messages: [ChatMessage(role: "user", content: "StaleChatBody")]
        )
        let staleWidget = CanvasWidget(id: "w-stale", type: "text", title: "StaleWidget", content: CanvasContent(text: "x"))
        try await store.seedIfEmpty(
            todos: [staleTodo], notes: [staleNote], documents: [staleDoc],
            chats: [staleChat.meta], chatDetails: [staleChat], widgets: ["c-stale": [staleWidget]]
        )

        let (pendingTodo, _) = try await store.createTodoOffline(title: "PendingOfflineTodo")
        _ = try await store.saveNoteOffline(path: "notes/pending.md", name: "Pending", text: "PendingDraft", baseRev: "0")

        let keepTodo = TodoItem(id: "t-live", title: "LiveServerTodo", sortKey: "V", syncRev: 5)
        let keepNote = CachedNote(path: "notes/live.md", name: "Live", text: "LiveBody", rev: "5", syncRev: 5)
        let transport = AuditA29SyncTransport(
            leaveOutboxPending: true,
            pullResponse: SyncPullResponse(
                cursor: 10, epoch: "ep-initial", reset: false,
                todos: [keepTodo], notes: [keepNote], documents: [], chats: []
            )
        )
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let snap = await engine.syncNow()

        XCTAssertEqual(snap.syncState, .synced)
        let activeTodos = await store.activeTodos()
        let activeNotes = await store.cachedNoteNodes()
        let activeDocs = await store.cachedDocuments().documents
        let activeChats = await store.cachedChats()
        let staleDetailAfter = await store.cachedChatDetail(id: "c-stale")
        let staleWidgetsAfter = await store.cachedCanvasWidgets(chatID: "c-stale")

        XCTAssertEqual(Set(activeTodos.map(\.id)), Set([pendingTodo.id, "t-live"]))
        XCTAssertEqual(Set(activeNotes.map(\.path)), Set(["notes/pending.md", "notes/live.md"]))
        XCTAssertTrue(activeDocs.isEmpty)
        XCTAssertTrue(activeChats.isEmpty)
        XCTAssertNil(staleDetailAfter)
        XCTAssertTrue(staleWidgetsAfter.isEmpty)

        let rawJSON = try readWorkspaceStateText(in: dir)
        for leaked in ["StaleRESTTodo", "StaleRESTNoteBody", "StaleRESTDoc", "StaleRESTChat", "StaleChatBody", "StaleWidget"] {
            XCTAssertFalse(rawJSON.contains(leaked), "Initial since=0 reset must purge \(leaked)")
        }
    }

    // MARK: - D6-3: applyResetSnapshot scrubs orphaned rejectedOps and conflictNotices

    func testApplyResetSnapshotScrubsOrphanedRejectedOpsAndConflictNotices() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let keepTodo = TodoItem(id: "t-keep", title: "Keep Todo", sortKey: "U", syncRev: 1)
        let droppedTodo = TodoItem(id: "t-drop", title: "Drop Todo", sortKey: "V", syncRev: 1)
        let keepNote = CachedNote(path: "notes/keep.md", name: "Keep", text: "Keep", rev: "1", syncRev: 1)
        let initialState = OfflineWorkspaceState(
            syncCursor: 20,
            syncEpoch: "ep-1",
            todos: [keepTodo, droppedTodo],
            notes: ["notes/keep.md": keepNote],
            conflictNotices: [
                NoteConflictNotice(originalPath: "notes/keep.md", conflictCopyPath: "notes/keep-conflict.md"),
                NoteConflictNotice(originalPath: "private/orphan.md#L1", conflictCopyPath: "private/orphan-conflict.md"),
            ],
            rejectedOps: [
                RejectedSyncOp(opID: "op-todo-keep", kind: .todoPatch, entityID: "t-keep", reason: "keep todo err"),
                RejectedSyncOp(opID: "op-todo-drop", kind: .todoPatch, entityID: "t-drop", reason: "DroppedTodoSecretReason"),
                RejectedSyncOp(opID: "op-todo-ghost", kind: .todoUpsert, entityID: "t-ghost", reason: "GhostTodoSecretReason"),
                RejectedSyncOp(opID: "op-note-keep", kind: .noteSave, entityID: "notes/keep.md#L2", reason: "keep note err"),
                RejectedSyncOp(opID: "op-note-orphan", kind: .noteSave, entityID: "private/orphan.md#L5", reason: "OrphanNoteSecretReason"),
            ]
        )
        let data = try TonaJSONCoding.makeEncoder().encode(initialState)
        try data.write(to: dir.appendingPathComponent("workspace-state.json"), options: [.atomic])

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.applyPullDelta(SyncPullResponse(
            cursor: 5, epoch: "ep-2", reset: true, todos: [keepTodo], notes: [keepNote]
        ))

        let rejectedAfter = await store.rejectedOps()
        let noticesAfter = await store.conflictNotices()
        XCTAssertEqual(Set(rejectedAfter.map(\.opID)), Set(["op-todo-keep", "op-note-keep"]))
        XCTAssertEqual(noticesAfter.map(\.originalPath), ["notes/keep.md"])

        let rawJSON = try readWorkspaceStateText(in: dir)
        for leaked in ["DroppedTodoSecretReason", "GhostTodoSecretReason", "OrphanNoteSecretReason", "private/orphan.md"] {
            XCTAssertFalse(rawJSON.contains(leaked), "Reset snapshot must scrub \(leaked)")
        }
    }

    // MARK: - Sibling D7-1: Upload failure with successful pull + REST fallback scope confirmation

    func testUploadFailureWithSuccessfulPullAdvancesPullGenerationAndFallbackHydratorVerifiesScope() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        _ = try await store.queueUpload(filename: "retry.pdf", data: Data("%PDF-1.7".utf8))
        let transport = AuditA29SyncTransport(
            uploadError: TonaAPIError(statusCode: 503, code: "unavailable", message: "Busy"),
            pullResponse: SyncPullResponse(cursor: 12, epoch: "ep-1", chats: [ChatMeta(id: "c-sync", title: "Synced")])
        )
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let beforePullGen = await engine.currentPullGeneration()
        let snap = await engine.syncNow()
        XCTAssertNotEqual(snap.pullGeneration, beforePullGen)
        if case .error = snap.syncState {
            // Upload error stays visible while pullGeneration confirms delta pull succeeded.
        } else {
            XCTFail("Expected upload error state, got \(snap.syncState)")
        }

        let fallbackClient = AuditA29FallbackChatClient(
            details: [
                "c-shared": ChatDetail(id: "c-shared", title: "Shared Work", messages: [ChatMessage(role: "user", content: "Hello")]),
                "c-all-local": ChatDetail(
                    id: "c-all-local", title: "AllLocalSecret",
                    messages: [ChatMessage(role: "user", content: "AllLocalSecret", scope: "local")]
                ),
                "c-mixed": ChatDetail(
                    id: "c-mixed", title: "SecretFirstLine",
                    messages: [
                        ChatMessage(role: "user", content: "SecretFirstLine", scope: "local"),
                        ChatMessage(role: "user", content: "Public follow-up"),
                    ]
                ),
            ],
            failingIDs: ["c-unverified"]
        )
        let rawMetas = [
            ChatMeta(id: "c-shared", title: "Shared Work"),
            ChatMeta(id: "c-all-local", title: "AllLocalSecret"),
            ChatMeta(id: "c-mixed", title: "SecretFirstLine"),
            ChatMeta(id: "c-unverified", title: "UnhydratedSecret"),
        ]
        let verified = await ChatFallbackHydrator.loadVerifiedSharedChats(
            from: rawMetas, client: fallbackClient, store: store
        )
        XCTAssertEqual(Set(verified.map(\.id)), Set(["c-shared", "c-mixed"]))
        XCTAssertEqual(verified.first(where: { $0.id == "c-mixed" })?.title, "")

        let rawJSON = try readWorkspaceStateText(in: dir)
        for leaked in ["AllLocalSecret", "SecretFirstLine", "UnhydratedSecret", "c-all-local", "c-unverified"] {
            XCTAssertFalse(rawJSON.contains(leaked), "REST fallback must never persist \(leaked)")
        }

        let root = iosRootURL()
        let syncCoord = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/SyncCoordinator.swift"), encoding: .utf8)
        XCTAssertTrue(syncCoord.contains("snap.pullGeneration != prevPullGen"))
        let chatVM = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"), encoding: .utf8)
        XCTAssertTrue(chatVM.contains("ChatFallbackHydrator.loadVerifiedSharedChats("))
    }

    // MARK: - Sibling D7-2: Auto-derived local chat title redaction matching Go SafeTitle/TitleFrom

    func testMixedChatAutoDerivedLocalTitleIsRedactedAndExplicitTitlePreserved() async throws {
        defer { AuditA29MockURLProtocol.handlerBox.set(nil) }

        let longLocal = "  Confidential\tpayroll   planning for quarterly executive review across regions  "
        let expectedAuto = ChatDetail.derivedTitle(from: longLocal)
        XCTAssertEqual(expectedAuto, "Confidential payroll planning for quarterly executive review")
        XCTAssertLessThanOrEqual(expectedAuto.unicodeScalars.count, 60)

        let goMixedJSON = """
        {
          "id": "chat-mixed", "title": "\(expectedAuto)",
          "created": "2026-12-15T10:00:00Z", "updated": "2026-12-15T10:10:00Z",
          "messages": [
            {"role": "user", "content": "  Confidential\\tpayroll   planning for quarterly executive review across regions  ", "scope": "local", "time": "2026-12-15T10:01:00Z"},
            {"role": "user", "content": "Shared follow-up question", "time": "2026-12-15T10:05:00Z"}
          ]
        }
        """
        let client = try makeMockClient { req in Self.okJSON(req.url!, goMixedJSON) }
        let fetched = try await client.getChat(id: "chat-mixed")
        XCTAssertFalse(fetched.isLocalScope)
        XCTAssertEqual(fetched.title, "")
        XCTAssertEqual(fetched.messages.map(\.content), ["Shared follow-up question"])

        let manualChat = ChatDetail(
            id: "chat-manual", title: "Team Sync",
            messages: [
                ChatMessage(role: "user", content: "Private first note", scope: "local"),
                ChatMessage(role: "user", content: "Shared agenda"),
            ]
        ).filteringLocalScope()
        XCTAssertEqual(manualChat.title, "Team Sync")
        XCTAssertEqual(manualChat.messages.count, 1)
        XCTAssertEqual(ChatDetail.derivedTitle(from: String(repeating: "a", count: 80)).unicodeScalars.count, 60)

        let root = iosRootURL()
        let drawer = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Chat/ChatsDrawerView.swift"), encoding: .utf8)
        XCTAssertTrue(drawer.contains("appState.t(\"chat.newChat\")"))
        let shell = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/RootShellView.swift"), encoding: .utf8)
        XCTAssertTrue(shell.contains("appState.t(\"chat.newChat\")"))
    }

    // MARK: - Sibling D7-3: GET /api/notes/version local frontmatter and scope rejection

    func testNoteVersionRejectsLocalFrontmatterAndScopeField() async throws {
        defer { AuditA29MockURLProtocol.handlerBox.set(nil) }

        XCTAssertTrue(NotePage.hasLocalFrontmatter("---\nscope: local\n---\nSecret"))
        XCTAssertTrue(NotePage.hasLocalFrontmatter("---\r\ntitle: X\r\nScope: \"LOCAL\"\r\n---\r\nSecret"))
        XCTAssertTrue(NotePage.hasLocalFrontmatter("---\nscope: 'local'\n---\nSecret"))
        XCTAssertFalse(NotePage.hasLocalFrontmatter("---\nscope: shared\n---\nscope: local"))
        XCTAssertFalse(NotePage.hasLocalFrontmatter("---\ntitle: X\n...\nscope: local"))
        XCTAssertFalse(NotePage.hasLocalFrontmatter("scope: local\nNo frontmatter"))

        let client = try makeMockClient { req in
            let query = req.url?.query ?? ""
            if query.contains("id=v-local-fm") {
                return Self.okJSON(req.url!, #"{"text":"---\ntitle: Private\nscope: local\n---\nSecret history"}"#)
            }
            if query.contains("id=v-local-json") {
                return Self.okJSON(req.url!, #"{"text":"Plain body","scope":"local"}"#)
            }
            return Self.okJSON(req.url!, #"{"text":"---\nscope: shared\n---\nPublic history"}"#)
        }

        for blockedVersion in ["v-local-fm", "v-local-json"] {
            do {
                _ = try await client.getNoteVersionText(path: "notes/plan.md", versionID: blockedVersion)
                XCTFail("Expected local version \(blockedVersion) to be rejected")
            } catch let apiError as TonaAPIError {
                XCTAssertEqual(apiError.statusCode, 403)
                XCTAssertEqual(apiError.code, "local_scope")
            }
        }
        let sharedText = try await client.getNoteVersionText(path: "notes/plan.md", versionID: "v-shared")
        XCTAssertTrue(sharedText.contains("Public history"))

        let fmNoteJSON = #"{"path":"notes/fm.md","name":"FM","text":"---\nscope: local\n---\nSecretBody","rev":"1"}"#
        let decodedNote = try TonaJSONCoding.makeDecoder().decode(CachedNote.self, from: Data(fmNoteJSON.utf8))
        XCTAssertTrue(decodedNote.isLocalScope)
        XCTAssertEqual(decodedNote.text, "")

        let root = iosRootURL()
        let workspaceVM = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"), encoding: .utf8)
        XCTAssertTrue(workspaceVM.contains("NotePage.hasLocalFrontmatter(text)"))
        XCTAssertTrue(workspaceVM.contains("evictUnavailableNote("))
        let detailView = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NoteDetailView.swift"), encoding: .utf8)
        XCTAssertTrue(detailView.contains("fetchNoteVersionText("))
        XCTAssertTrue(detailView.contains("dismissUnavailableNote()"))
    }
}

private actor AuditA29SyncTransport: SyncTransportProtocol {
    let leaveOutboxPending: Bool
    let uploadError: Error?
    let pullResponse: SyncPullResponse

    init(leaveOutboxPending: Bool = false, uploadError: Error? = nil, pullResponse: SyncPullResponse) {
        self.leaveOutboxPending = leaveOutboxPending
        self.uploadError = uploadError
        self.pullResponse = pullResponse
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        if leaveOutboxPending { return SyncPushResponse(cursor: pullResponse.cursor, results: []) }
        let results = request.ops.map { SyncPushResultItem(opID: $0.opID, status: "applied", entityID: $0.entityID) }
        return SyncPushResponse(cursor: pullResponse.cursor, results: results)
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse { pullResponse }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        if let uploadError { throw uploadError }
        return TonaDocument(id: "d-up", origName: filename, title: filename, folder: "Inbox", docDate: "2026-12-15", amount: "-")
    }
}

private final class AuditA29FallbackChatClient: TonaClientProtocol, @unchecked Sendable {
    let isDemoMode = false
    let serverEndpoint = ServerEndpoint(name: "Audit", baseURL: URL(string: "http://127.0.0.1:8667")!, transport: .lan)
    private let base = OfflineDemoClient()
    private let details: [String: ChatDetail]
    private let failingIDs: Set<String>

    init(details: [String: ChatDetail], failingIDs: Set<String> = []) {
        self.details = details
        self.failingIDs = failingIDs
    }

    func verifySession() async throws -> Bool { true }
    func signOut() async throws {}
    func revokeAllSessions() async throws -> Int { 0 }
    func fetchDevicesInfo() async throws -> DevicesInfo { try await base.fetchDevicesInfo() }
    func listModels() async throws -> [ModelInfo] { try await base.listModels() }
    func useModel(id: String) async throws {}
    func listChats() async throws -> [ChatMeta] { Array(details.values.map(\.meta)) }
    func createChat(title: String) async throws -> ChatDetail { try await base.createChat(title: title) }
    func getChat(id: String) async throws -> ChatDetail {
        if failingIDs.contains(id) { throw TonaAPIError(statusCode: 500, code: "server_error", message: "Transient") }
        guard let detail = details[id] else { throw TonaAPIError(statusCode: 404, code: "not_found", message: "Missing") }
        return detail.filteringLocalScope()
    }
    func deleteChat(id: String) async throws {}
    func streamMessage(chatID: String, content: String, attachments: [ChatAttachment]) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        base.streamMessage(chatID: chatID, content: content, attachments: attachments)
    }
    func listCanvasWidgets(chatID: String) async throws -> [CanvasWidget] { [] }
    func updateCalculatorWidget(_ request: CalculatorUpdateRequest) async throws -> CanvasWidget { try await base.updateCalculatorWidget(request) }
    func listTodos(view: String, listName: String?) async throws -> TodoListResponse { try await base.listTodos(view: view, listName: listName) }
    func createTodo(raw: String, dueBucket: String?, listName: String?) async throws -> TodoItem { try await base.createTodo(raw: raw, dueBucket: dueBucket, listName: listName) }
    func toggleTodo(id: String) async throws -> TodoItem { try await base.toggleTodo(id: id) }
    func updateTodo(id: String, request: TodoUpdateRequest) async throws -> TodoItem { try await base.updateTodo(id: id, request: request) }
    func deleteTodo(id: String) async throws {}
    func listDocuments(folder: String?) async throws -> DocumentListResponse { try await base.listDocuments(folder: folder) }
    func getDocument(id: String) async throws -> TonaDocument { try await base.getDocument(id: id) }
    func uploadDocument(filename: String, data: Data) async throws -> TonaDocument { try await base.uploadDocument(filename: filename, data: data) }
    func fetchDocumentPreview(id: String) async throws -> Data? { nil }
    func fetchDocumentPage(id: String, page: Int, maxDim: Int) async throws -> Data? { nil }
    func listNoteTree() async throws -> [NoteNode] { [] }
    func getNotePage(path: String) async throws -> NotePage { try await base.getNotePage(path: path) }
    func saveNotePage(path: String, text: String, rev: String) async throws -> NotePage { try await base.saveNotePage(path: path, text: text, rev: rev) }
    func listNoteVersions(path: String) async throws -> [NoteVersion] { [] }
    func getNoteVersionText(path: String, versionID: String) async throws -> String { "" }
    func search(query: String, limit: Int) async throws -> [SearchHit] { [] }
    func transcribeAudio(wavData: Data, filename: String, language: String?) async throws -> AudioTranscript { try await base.transcribeAudio(wavData: wavData, filename: filename, language: language) }
}

private final class AuditA29HandlerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var handler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?
    func set(_ newHandler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?) { lock.lock(); handler = newHandler; lock.unlock() }
    func get() -> (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))? { lock.lock(); defer { lock.unlock() }; return handler }
}

private final class AuditA29MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = AuditA29HandlerBox()
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        guard let handler = Self.handlerBox.get() else {
            client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
            return
        }
        do {
            let (response, data) = try handler(request)
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }
    override func stopLoading() {}
}
