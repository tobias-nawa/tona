// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class AuditA31HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audita31-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }

    private func readWorkspaceStateText(in dir: URL) throws -> String {
        let data = try Data(contentsOf: dir.appendingPathComponent("workspace-state.json"))
        return String(decoding: data, as: UTF8.self)
    }

    // MARK: - Sibling D7-001: Stale REST writes blocked after concurrent sync mutation

    func testSyncMutationGenerationAdvancesAndBlocksStaleResurrection() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let note = CachedNote(path: "notes/plan.md", name: "Plan", text: "v2", rev: "2", syncRev: 2, bodyLoaded: true)
        let doc = TonaDocument(id: "doc-1", origName: "bill.pdf", title: "Bill", folder: "Finance", docDate: "2026-12-01", amount: "40.00")
        let chat = ChatMeta(id: "chat-1", title: "Planning")
        let todo = TodoItem(id: "todo-1", title: "Review plan", dueBucket: "today", listName: "Work", syncRev: 2)
        try await store.seedIfEmpty(todos: [todo], notes: [note], documents: [doc], chats: [chat])

        let storeGen = await store.storeGeneration
        let genBeforePull = await store.syncMutationGeneration

        // Concurrent pullRemoteDelta evicts all four entities as local/deleted and advances cursor.
        let evictionDelta = SyncPullResponse(
            cursor: 10,
            epoch: "ep-1",
            todos: [TodoItem(id: "todo-1", title: "Secret", dueBucket: "today", listName: "Work", syncRev: 3, scope: "local")],
            notes: [CachedNote(path: "notes/plan.md", name: "Plan", text: "", rev: "3", syncRev: 3, bodyLoaded: false, scope: "local")],
            documents: [TonaDocument(id: "doc-1", origName: "bill.pdf", title: "Bill", folder: "Finance", docDate: "2026-12-01", amount: "40.00", scope: "local")],
            chats: [ChatMeta(id: "chat-1", title: "Planning", deleted: true)]
        )
        try await store.applyPullDelta(evictionDelta, expectedStoreGeneration: storeGen)

        let genAfterPull = await store.syncMutationGeneration
        XCTAssertGreaterThan(genAfterPull, genBeforePull)

        // In-flight REST responses captured before the pull must be rejected atomically.
        let staleNote = NotePage(path: "notes/plan.md", name: "Plan", text: "ResurrectedNoteBody", rev: "2", syncRev: 2)
        let noteCommitted = try await store.cacheNotePage(
            staleNote, expectedStoreGeneration: storeGen, expectedSyncMutationGeneration: genBeforePull
        )
        XCTAssertFalse(noteCommitted)

        let staleDoc = TonaDocument(id: "doc-1", origName: "bill.pdf", title: "ResurrectedDoc", folder: "Finance", docDate: "2026-12-01", amount: "40.00")
        let docCommitted = try await store.cacheDocument(
            staleDoc, expectedStoreGeneration: storeGen, expectedSyncMutationGeneration: genBeforePull
        )
        XCTAssertFalse(docCommitted)

        let staleChat = ChatDetail(id: "chat-1", title: "ResurrectedChat", messages: [ChatMessage(role: "user", content: "Old message")])
        let chatCommitted = try await store.cacheChatDetail(
            staleChat, expectedStoreGeneration: storeGen, expectedSyncMutationGeneration: genBeforePull
        )
        XCTAssertFalse(chatCommitted)

        let snapCommitted = try await store.cacheRemoteSnapshot(
            todos: [todo], notes: [note], documents: [staleDoc], chats: [chat],
            expectedStoreGeneration: storeGen, expectedSyncMutationGeneration: genBeforePull
        )
        XCTAssertFalse(snapCommitted)

        let cachedNote = await store.cachedNote(path: "notes/plan.md")
        let cachedDoc = await store.cachedDocument(id: "doc-1")
        let cachedChat = await store.cachedChatDetail(id: "chat-1")
        let activeTodos = await store.activeTodos()
        let cachedChats = await store.cachedChats()
        XCTAssertNil(cachedNote)
        XCTAssertNil(cachedDoc)
        XCTAssertNil(cachedChat)
        XCTAssertTrue(activeTodos.isEmpty)
        XCTAssertTrue(cachedChats.isEmpty)

        let rawJSON = try readWorkspaceStateText(in: dir)
        for leaked in ["ResurrectedNoteBody", "ResurrectedDoc", "ResurrectedChat", "Old message"] {
            XCTAssertFalse(rawJSON.contains(leaked), "Stale REST write must not persist \(leaked)")
        }

        // Eviction and snapshot mutations also advance syncMutationGeneration monotonically.
        try await store.evictNote(path: "notes/other.md", expectedStoreGeneration: storeGen)
        let genAfterEvict = await store.syncMutationGeneration
        XCTAssertGreaterThan(genAfterEvict, genAfterPull)
        let committedFresh = try await store.cacheRemoteSnapshot(
            todos: [], expectedStoreGeneration: storeGen, expectedSyncMutationGeneration: genAfterEvict
        )
        XCTAssertTrue(committedFresh)
        let genAfterSnap = await store.syncMutationGeneration
        XCTAssertGreaterThan(genAfterSnap, genAfterEvict)
    }

    // MARK: - Sibling D7-001: cacheNotePage blocks syncRev downgrade

    func testCacheNotePageRejectsSyncRevDowngradeAndStaleBodyLoad() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let initial = CachedNote(path: "notes/spec.md", name: "Spec", text: "v2 text", rev: "2", syncRev: 2, bodyLoaded: true)
        try await store.seedIfEmpty(todos: [], notes: [initial], documents: [], chats: [])

        // Delta pull advances syncRev to 5 and clears bodyLoaded so stale text is invalidated.
        let bumpDelta = SyncPullResponse(
            cursor: 15,
            epoch: "ep-1",
            notes: [CachedNote(path: "notes/spec.md", name: "Spec", text: "", rev: "5", syncRev: 5, bodyLoaded: false)]
        )
        try await store.applyPullDelta(bumpDelta)

        let needsFetchBefore = await store.noteNeedsRemoteFetch(path: "notes/spec.md")
        let bumped = await store.cachedNote(path: "notes/spec.md")
        XCTAssertTrue(needsFetchBefore)
        XCTAssertEqual(bumped?.syncRev, 5)
        XCTAssertEqual(bumped?.bodyLoaded, false)

        // Older getNotePage with explicit syncRev 3 must be rejected even without syncGen guard.
        let olderExplicit = NotePage(path: "notes/spec.md", name: "Spec", text: "stale v3 body", rev: "sha-v3", syncRev: 3)
        let explicitCommitted = try await store.cacheNotePage(olderExplicit)
        XCTAssertFalse(explicitCommitted)

        // Older getNotePage with numeric rev "4" (syncRev omitted) must also be rejected.
        let olderNumeric = NotePage(path: "notes/spec.md", name: "Spec", text: "stale v4 body", rev: "4", syncRev: nil)
        let numericCommitted = try await store.cacheNotePage(olderNumeric)
        XCTAssertFalse(numericCommitted)

        let afterStale = await store.cachedNote(path: "notes/spec.md")
        XCTAssertEqual(afterStale?.syncRev, 5)
        XCTAssertEqual(afterStale?.bodyLoaded, false)
        XCTAssertEqual(afterStale?.text, "")

        // Current rev 5 fetch succeeds and marks bodyLoaded true.
        let currentGen = await store.syncMutationGeneration
        let freshPage = NotePage(path: "notes/spec.md", name: "Spec", text: "fresh v5 body", rev: "sha-v5", syncRev: 5)
        let freshCommitted = try await store.cacheNotePage(freshPage, expectedSyncMutationGeneration: currentGen)
        XCTAssertTrue(freshCommitted)

        let afterFresh = await store.cachedNote(path: "notes/spec.md")
        XCTAssertEqual(afterFresh?.syncRev, 5)
        XCTAssertEqual(afterFresh?.bodyLoaded, true)
        XCTAssertEqual(afterFresh?.text, "fresh v5 body")
    }

    // MARK: - Sibling D7-001: Hydrators reject stale REST responses on concurrent pull eviction

    func testHydratorsRejectStaleResponsesWhenPullDeltaEvictsConcurrently() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let doc = TonaDocument(id: "doc-race", origName: "tax.pdf", title: "Tax", folder: "Finance", docDate: "2026-12-01", amount: "10.00")
        let todo = TodoItem(id: "todo-race", title: "Secret todo", dueBucket: "today", listName: "Work", syncRev: 2)
        let chat = ChatMeta(id: "chat-race", title: "Secret chat")
        try await store.seedIfEmpty(todos: [todo], notes: [], documents: [doc], chats: [chat])

        let client = AuditA31RacingMockClient(store: store, doc: doc, todo: todo, chat: chat)

        // 1. DocumentDetailHydrator must not resurrect or return remote doc after concurrent eviction.
        let refreshedDoc = await DocumentDetailHydrator.refreshDocument(id: "doc-race", store: store, client: client)
        XCTAssertNil(refreshedDoc)
        let cachedDocAfter = await store.cachedDocument(id: "doc-race")
        XCTAssertNil(cachedDocAfter)

        // 2. TodoFallbackHydrator must not resurrect todo after concurrent eviction.
        let todosCommitted = await TodoFallbackHydrator.refreshSnapshot(client: client, store: store)
        XCTAssertFalse(todosCommitted)
        let activeTodosAfter = await store.activeTodos()
        XCTAssertTrue(activeTodosAfter.isEmpty)

        // 3. ChatFallbackHydrator must not resurrect chat after concurrent eviction.
        let syncGenBeforeChat = await store.syncMutationGeneration
        let chatsAfter = await ChatFallbackHydrator.loadVerifiedSharedChats(
            from: [chat],
            client: client,
            store: store,
            expectedSyncMutationGeneration: syncGenBeforeChat
        )
        XCTAssertTrue(chatsAfter.isEmpty)
        let cachedChatsAfter = await store.cachedChats()
        XCTAssertTrue(cachedChatsAfter.isEmpty)
    }

    // MARK: - Sibling D7-002: Partial transient failure in ChatFallbackHydrator preserves cached chats

    func testChatFallbackHydratorPartialTransientFailurePreservesCachedChats() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let t1 = Date(timeIntervalSince1970: 1_700_000_100)
        let t2 = Date(timeIntervalSince1970: 1_700_000_200)
        let t3 = Date(timeIntervalSince1970: 1_700_000_300)
        let t4 = Date(timeIntervalSince1970: 1_700_000_400)

        let okDetail = ChatDetail(id: "c-ok", title: "Old OK", created: t1, updated: t1, messages: [ChatMessage(role: "user", content: "hi")])
        let transientDetail = ChatDetail(
            id: "c-transient", title: "Cached Shared", created: t2, updated: t2,
            messages: [ChatMessage(role: "user", content: "Keep my history")]
        )
        let localDetail = ChatDetail(id: "c-local", title: "Now Local", created: t3, updated: t3, messages: [ChatMessage(role: "user", content: "old")])
        let goneDetail = ChatDetail(id: "c-gone", title: "Deleted", created: t4, updated: t4, messages: [ChatMessage(role: "user", content: "gone")])
        let keepWidget = CanvasWidget(id: "w-keep", type: "markdown", title: "Summary", content: CanvasContent(text: "Preserved widget"))
        let localWidget = CanvasWidget(id: "w-local", type: "markdown", title: "Secret", content: CanvasContent(text: "Drop me"))

        try await store.seedIfEmpty(
            todos: [],
            notes: [],
            documents: [],
            chats: [okDetail.meta, transientDetail.meta, localDetail.meta, goneDetail.meta],
            chatDetails: [okDetail, transientDetail, localDetail, goneDetail],
            widgets: ["c-transient": [keepWidget], "c-local": [localWidget]]
        )

        let updatedOK = ChatDetail(id: "c-ok", title: "Verified OK", created: t1, updated: t4, messages: [ChatMessage(role: "user", content: "hi")])
        let nowLocal = ChatDetail(
            id: "c-local", title: "Now Local", created: t3, updated: t3,
            messages: [ChatMessage(role: "user", content: "PrivateSecret", scope: "local")]
        )
        let client = AuditA31FallbackChatClient(
            details: ["c-ok": updatedOK, "c-local": nowLocal],
            notFoundIDs: ["c-gone"],
            transientFailIDs: ["c-transient", "c-new-unverified"]
        )
        let rawMetas = [
            ChatMeta(id: "c-ok", title: "Verified OK", created: t1, updated: t4),
            ChatMeta(id: "c-transient", title: "Cached Shared", created: t2, updated: t2),
            ChatMeta(id: "c-local", title: "Now Local", created: t3, updated: t3),
            ChatMeta(id: "c-gone", title: "Deleted", created: t4, updated: t4),
            ChatMeta(id: "c-new-unverified", title: "UnhydratedNewSecret", created: t4, updated: t4),
        ]

        let result = await ChatFallbackHydrator.loadVerifiedSharedChats(from: rawMetas, client: client, store: store)
        XCTAssertEqual(Set(result.map(\.id)), Set(["c-ok", "c-transient"]))
        XCTAssertEqual(result.first(where: { $0.id == "c-ok" })?.title, "Verified OK")

        let keptDetail = await store.cachedChatDetail(id: "c-transient")
        let keptWidgets = await store.cachedCanvasWidgets(chatID: "c-transient")
        XCTAssertEqual(keptDetail?.messages.first?.content, "Keep my history")
        XCTAssertEqual(keptWidgets.map(\.id), ["w-keep"])

        let evictedLocal = await store.cachedChatDetail(id: "c-local")
        let evictedLocalWidgets = await store.cachedCanvasWidgets(chatID: "c-local")
        let evictedGone = await store.cachedChatDetail(id: "c-gone")
        XCTAssertNil(evictedLocal)
        XCTAssertTrue(evictedLocalWidgets.isEmpty)
        XCTAssertNil(evictedGone)

        let rawJSON = try readWorkspaceStateText(in: dir)
        for leaked in ["PrivateSecret", "UnhydratedNewSecret", "c-local", "c-gone", "c-new-unverified"] {
            XCTAssertFalse(rawJSON.contains(leaked), "Fallback hydration must not retain \(leaked)")
        }
    }

    // MARK: - ViewModel wiring invariants

    func testViewModelsGuardRestWritesAndReadsWithSyncMutationGeneration() throws {
        let root = iosRootURL()
        let workspaceVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertGreaterThanOrEqual(
            workspaceVM.components(separatedBy: "offlineStore.syncMutationGeneration").count - 1,
            8
        )
        XCTAssertGreaterThanOrEqual(
            workspaceVM.components(separatedBy: "expectedSyncMutationGeneration: syncGen").count - 1,
            3
        )
        XCTAssertTrue(workspaceVM.contains("if committed {"))
        XCTAssertTrue(workspaceVM.contains("validatedDocumentBinary("))

        let chatVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertGreaterThanOrEqual(
            chatVM.components(separatedBy: "offlineStore.syncMutationGeneration").count - 1,
            4
        )
        XCTAssertGreaterThanOrEqual(
            chatVM.components(separatedBy: "expectedSyncMutationGeneration: syncGen").count - 1,
            4
        )
        XCTAssertGreaterThanOrEqual(
            chatVM.components(separatedBy: "reconcileStaleChatWrite(").count - 1,
            4
        )
    }
}

private final class AuditA31RacingMockClient: TonaClientProtocol, @unchecked Sendable {
    let isDemoMode = false
    let serverEndpoint = ServerEndpoint(name: "Audit", baseURL: URL(string: "http://127.0.0.1:8667")!, transport: .lan)
    private let base = OfflineDemoClient()
    private let store: OfflineWorkspaceStore
    private let doc: TonaDocument
    private let todo: TodoItem
    private let chat: ChatMeta

    init(store: OfflineWorkspaceStore, doc: TonaDocument, todo: TodoItem, chat: ChatMeta) {
        self.store = store
        self.doc = doc
        self.todo = todo
        self.chat = chat
    }

    func verifySession() async throws -> Bool { true }
    func signOut() async throws {}
    func revokeAllSessions() async throws -> Int { 0 }
    func fetchDevicesInfo() async throws -> DevicesInfo { try await base.fetchDevicesInfo() }
    func listModels() async throws -> [ModelInfo] { [] }
    func useModel(id: String) async throws {}
    func listChats() async throws -> [ChatMeta] { [chat] }
    func createChat(title: String) async throws -> ChatDetail { try await base.createChat(title: title) }
    func getChat(id: String) async throws -> ChatDetail {
        let delta = SyncPullResponse(cursor: 30, epoch: "ep-1", chats: [ChatMeta(id: id, title: chat.title, scope: "local")])
        try await store.applyPullDelta(delta)
        return ChatDetail(id: id, title: "Stale Shared Chat", messages: [ChatMessage(role: "user", content: "Stale")])
    }
    func deleteChat(id: String) async throws {}
    func streamMessage(chatID: String, content: String, attachments: [ChatAttachment]) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        base.streamMessage(chatID: chatID, content: content, attachments: attachments)
    }
    func listCanvasWidgets(chatID: String) async throws -> [CanvasWidget] { [] }
    func updateCalculatorWidget(_ request: CalculatorUpdateRequest) async throws -> CanvasWidget { try await base.updateCalculatorWidget(request) }
    func listTodos(view: String, listName: String?) async throws -> TodoListResponse {
        if view == "all" {
            let delta = SyncPullResponse(
                cursor: 20, epoch: "ep-1",
                todos: [TodoItem(id: todo.id, title: todo.title, dueBucket: "today", listName: "Work", syncRev: 5, scope: "local")]
            )
            try await store.applyPullDelta(delta)
            return TodoListResponse(todos: [todo], counts: TodoCounts(), lists: [])
        }
        return TodoListResponse(todos: [], counts: TodoCounts(), lists: [])
    }
    func createTodo(raw: String, dueBucket: String?, listName: String?) async throws -> TodoItem { try await base.createTodo(raw: raw, dueBucket: dueBucket, listName: listName) }
    func toggleTodo(id: String) async throws -> TodoItem { try await base.toggleTodo(id: id) }
    func updateTodo(id: String, request: TodoUpdateRequest) async throws -> TodoItem { try await base.updateTodo(id: id, request: request) }
    func deleteTodo(id: String) async throws {}
    func listDocuments(folder: String?) async throws -> DocumentListResponse { try await base.listDocuments(folder: folder) }
    func getDocument(id: String) async throws -> TonaDocument {
        let evicted = TonaDocument(id: id, origName: doc.origName, title: doc.title, folder: doc.folder, docDate: doc.docDate, amount: doc.amount, scope: "local")
        try await store.applyPullDelta(SyncPullResponse(cursor: 10, epoch: "ep-1", documents: [evicted]))
        return doc.withDetails(
            summary: "Stale details",
            pageCount: 1,
            lineItems: [DocumentLineItem(lineNo: 1, service: "Stale", amount: 10.0, currency: "EUR")]
        )
    }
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

private final class AuditA31FallbackChatClient: TonaClientProtocol, @unchecked Sendable {
    let isDemoMode = false
    let serverEndpoint = ServerEndpoint(name: "Audit", baseURL: URL(string: "http://127.0.0.1:8667")!, transport: .lan)
    private let base = OfflineDemoClient()
    private let details: [String: ChatDetail]
    private let notFoundIDs: Set<String>
    private let transientFailIDs: Set<String>

    init(details: [String: ChatDetail], notFoundIDs: Set<String>, transientFailIDs: Set<String>) {
        self.details = details
        self.notFoundIDs = notFoundIDs
        self.transientFailIDs = transientFailIDs
    }

    func verifySession() async throws -> Bool { true }
    func signOut() async throws {}
    func revokeAllSessions() async throws -> Int { 0 }
    func fetchDevicesInfo() async throws -> DevicesInfo { try await base.fetchDevicesInfo() }
    func listModels() async throws -> [ModelInfo] { [] }
    func useModel(id: String) async throws {}
    func listChats() async throws -> [ChatMeta] { [] }
    func createChat(title: String) async throws -> ChatDetail { try await base.createChat(title: title) }
    func getChat(id: String) async throws -> ChatDetail {
        if notFoundIDs.contains(id) {
            throw TonaAPIError(statusCode: 404, code: "not_found", message: "Not found")
        }
        if transientFailIDs.contains(id) {
            throw TonaAPIError(statusCode: 503, code: "unavailable", message: "Busy")
        }
        guard let detail = details[id] else {
            throw TonaAPIError(statusCode: 404, code: "not_found", message: "Not found")
        }
        return detail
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
