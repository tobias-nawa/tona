// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class AuditA30HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audita30-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }

    private static func makeTodo(
        id: String,
        title: String,
        done: Bool = false,
        syncRev: Int64? = nil,
        scope: String? = nil
    ) -> TodoItem {
        var item = TodoItem(id: id, title: title, dueBucket: "today", listName: "Work", syncRev: syncRev, scope: scope)
        item.done = done
        return item
    }

    private func makeMockHTTPClient(
        handler: @escaping @Sendable (URLRequest) throws -> (HTTPURLResponse, Data)
    ) throws -> TonaHTTPClient {
        AuditA30MockURLProtocol.handlerBox.store(handler)
        let session = TonaHTTPClient.makeHardenedSession(protocolClasses: [AuditA30MockURLProtocol.self])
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

    private static func hasValidTitleScalars(_ value: String) -> Bool {
        for scalar in value.unicodeScalars {
            let cat = scalar.properties.generalCategory
            if cat == .control || cat == .format {
                return false
            }
        }
        return true
    }

    private static func readBody(from request: URLRequest) -> Data {
        if let body = request.httpBody {
            return body
        }
        guard let stream = request.httpBodyStream else { return Data() }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count <= 0 { break }
            data.append(buffer, count: count)
        }
        return data
    }

    // MARK: - D6-01: REST todo snapshot preserves both open and completed todos

    func testTodoFallbackHydratorPreservesOpenAndCompletedTodosAgainstGoContract() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let staleOpen = Self.makeTodo(id: "t-stale-open", title: "Stale Open", done: false, syncRev: 1)
        let staleDone = Self.makeTodo(id: "t-stale-done", title: "Stale Done", done: true, syncRev: 1)
        try await store.seedIfEmpty(todos: [staleOpen, staleDone], notes: [], documents: [], chats: [])

        let openOne = Self.makeTodo(id: "t-open-1", title: "Open Task 1", done: false, syncRev: 4)
        let openTwo = Self.makeTodo(id: "t-open-2", title: "Open Task 2", done: false, syncRev: 5)
        let localSecret = Self.makeTodo(id: "t-local", title: "Local Secret", done: false, syncRev: 6, scope: "local")
        let doneOne = Self.makeTodo(id: "t-done-1", title: "Done Task 1", done: true, syncRev: 7)
        let doneTwo = Self.makeTodo(id: "t-done-2", title: "Done Task 2", done: true, syncRev: 8)
        let dupOpenOlder = Self.makeTodo(id: "t-open-1", title: "Older Duplicate", done: true, syncRev: 2)

        let client = AuditA30TodoMockClient(
            openTodos: [openOne, openTwo, localSecret],
            completedTodos: [doneOne, doneTwo, dupOpenOlder]
        )

        let refreshed = await TodoFallbackHydrator.refreshSnapshot(client: client, store: store)
        XCTAssertTrue(refreshed)

        let active = await store.activeTodos()
        let byID = Dictionary(uniqueKeysWithValues: active.map { ($0.id, $0) })
        XCTAssertEqual(Set(byID.keys), Set(["t-open-1", "t-open-2", "t-done-1", "t-done-2"]))
        XCTAssertEqual(byID["t-open-1"]?.done, false)
        XCTAssertEqual(byID["t-open-1"]?.title, "Open Task 1")
        XCTAssertEqual(byID["t-done-1"]?.done, true)
        XCTAssertEqual(byID["t-done-2"]?.done, true)

        let listResp = await store.todoListResponse(view: "lists", listName: nil)
        XCTAssertEqual(listResp.counts.completed, 2)
        XCTAssertEqual(listResp.todos.filter(\.done).count, 2)

        let root = iosRootURL()
        let todosView = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Todos/TodosView.swift"), encoding: .utf8)
        let onChangeStart = try XCTUnwrap(todosView.range(of: ".onChange(of: workspaceVM.todoFilter)"))
        let onChangeSlice = String(todosView[onChangeStart.lowerBound..<todosView.index(onChangeStart.lowerBound, offsetBy: min(260, todosView.distance(from: onChangeStart.lowerBound, to: todosView.endIndex)))])
        XCTAssertTrue(onChangeSlice.contains("isOnline: false"))
        XCTAssertFalse(onChangeSlice.contains("isOnline: appState.isHostReachable"))

        let workspaceVM = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"), encoding: .utf8)
        XCTAssertTrue(workspaceVM.contains("TodoFallbackHydrator.refreshSnapshot("))
    }

    func testTodoFallbackHydratorSkipsSnapshotOverwriteWhenEitherViewFails() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let keepOpen = Self.makeTodo(id: "t-keep-open", title: "Keep Open", done: false, syncRev: 2)
        let keepDone = Self.makeTodo(id: "t-keep-done", title: "Keep Done", done: true, syncRev: 3)
        try await store.seedIfEmpty(todos: [keepOpen, keepDone], notes: [], documents: [], chats: [])

        let failCompletedClient = AuditA30TodoMockClient(
            openTodos: [Self.makeTodo(id: "t-new-open", title: "New Open", done: false, syncRev: 9)],
            completedTodos: [],
            failCompletedView: true
        )
        let firstResult = await TodoFallbackHydrator.refreshSnapshot(client: failCompletedClient, store: store)
        XCTAssertFalse(firstResult)
        let afterFirst = await store.activeTodos()
        XCTAssertEqual(Set(afterFirst.map(\.id)), Set(["t-keep-open", "t-keep-done"]))

        let failAllClient = AuditA30TodoMockClient(
            openTodos: [],
            completedTodos: [Self.makeTodo(id: "t-new-done", title: "New Done", done: true, syncRev: 10)],
            failAllView: true
        )
        let secondResult = await TodoFallbackHydrator.refreshSnapshot(client: failAllClient, store: store)
        XCTAssertFalse(secondResult)
        let afterSecond = await store.activeTodos()
        XCTAssertEqual(Set(afterSecond.map(\.id)), Set(["t-keep-open", "t-keep-done"]))
    }

    // MARK: - D6-01: OfflineDemoClient.listTodos matches Go matchesView contract

    func testOfflineDemoClientListTodosMatchesGoMatchesViewContract() async throws {
        let client = OfflineDemoClient()
        _ = try await client.toggleTodo(id: "t1")
        _ = try await client.toggleTodo(id: "t3")
        let backlog = try await client.createTodo(raw: "Clean workbench", dueBucket: "none", listName: "Workshop")

        let allResp = try await client.listTodos(view: "all", listName: nil)
        XCTAssertTrue(allResp.todos.allSatisfy { !$0.done })
        XCTAssertEqual(Set(allResp.todos.map(\.id)), Set(["t2", "t4", backlog.id]))
        XCTAssertEqual(allResp.counts.all, 3)
        XCTAssertEqual(allResp.counts.completed, 2)

        let completedResp = try await client.listTodos(view: "completed", listName: nil)
        XCTAssertTrue(completedResp.todos.allSatisfy(\.done))
        XCTAssertEqual(Set(completedResp.todos.map(\.id)), Set(["t1", "t3"]))

        let todayResp = try await client.listTodos(view: "today", listName: nil)
        XCTAssertEqual(todayResp.todos.map(\.id), ["t2"])

        let upcomingResp = try await client.listTodos(view: "upcoming", listName: nil)
        XCTAssertEqual(Set(upcomingResp.todos.map(\.id)), Set(["t2", "t4"]))

        let listResp = try await client.listTodos(view: "list", listName: "workshop")
        XCTAssertEqual(Set(listResp.todos.map(\.id)), Set(["t2", backlog.id]))
    }

    // MARK: - Sibling D7-1: POST /api/chats title sanitization

    func testCreateChatSanitizesControlFormatAndNewlineTitles() async throws {
        defer { AuditA30MockURLProtocol.handlerBox.store(nil) }

        let multiline = ChatDetail.sanitizedCreateTitle("First line\nSecond line\tindented")
        XCTAssertEqual(multiline, "First line Second line indented")
        XCTAssertNotNil(ChatDetail.cleanTitle(multiline))

        let zwjTitle = ChatDetail.sanitizedCreateTitle(
            "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466} family\u{200D}plan"
        )
        XCTAssertFalse(zwjTitle.isEmpty)
        XCTAssertNotNil(ChatDetail.cleanTitle(zwjTitle))
        XCTAssertTrue(Self.hasValidTitleScalars(zwjTitle))

        XCTAssertEqual(ChatDetail.sanitizedCreateTitle("\u{200D}\u{200B}\n\t"), "")
        let overlong = ChatDetail.sanitizedCreateTitle(String(repeating: "a", count: 150))
        XCTAssertLessThanOrEqual(overlong.unicodeScalars.count, 60)
        XCTAssertNotNil(ChatDetail.cleanTitle(overlong))

        let explicit = "Quarterly budget review for 2026"
        XCTAssertEqual(ChatDetail.sanitizedCreateTitle(explicit), explicit)

        let captured = AuditA30CapturedTitles()
        let okChatJSON = """
        {"id":"c-new","title":"New chat","created":"2026-12-15T10:00:00Z","updated":"2026-12-15T10:00:00Z","messages":[]}
        """
        let httpClient = try makeMockHTTPClient { req in
            let body = Self.readBody(from: req)
            if let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
               let sentTitle = obj["title"] as? String {
                captured.append(sentTitle)
            }
            return Self.okJSON(req.url!, okChatJSON)
        }
        _ = try await httpClient.createChat(title: "Line 1\nLine 2 \u{1F469}\u{200D}\u{1F4BB}")
        _ = try await httpClient.createChat(title: "\u{200D}\n\t")

        let sent = captured.all()
        XCTAssertEqual(sent.count, 2)
        XCTAssertNotNil(ChatDetail.cleanTitle(sent[0]))
        XCTAssertEqual(sent[1], "")

        let demoCreated = try await OfflineDemoClient().createChat(title: "\u{200D}\n")
        XCTAssertEqual(demoCreated.title, "New chat")

        let root = iosRootURL()
        let chatVM = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"), encoding: .utf8)
        XCTAssertTrue(chatVM.contains("let title = ChatDetail.derivedTitle(from: trimmed)"))
    }

    // MARK: - Sibling D7-2: selectChat upserts absent hydrated chat into list

    func testSelectChatUpsertInsertsHydratedChatInRecencyOrderAndRejectsLocal() throws {
        let t1 = Date(timeIntervalSince1970: 1_700_000_100)
        let t2 = Date(timeIntervalSince1970: 1_700_000_200)
        let t3 = Date(timeIntervalSince1970: 1_700_000_300)
        let existing = [
            ChatMeta(id: "c-newest", title: "Newest", created: t3, updated: t3),
            ChatMeta(id: "c-oldest", title: "Oldest", created: t1, updated: t1),
        ]

        let midHit = ChatMeta(id: "c-search-hit", title: "From Search", created: t2, updated: t2)
        let inserted = ChatSelectionPolicy.upsertChatMeta(midHit, into: existing)
        XCTAssertEqual(inserted.map(\.id), ["c-newest", "c-search-hit", "c-oldest"])

        let updatedMid = ChatMeta(id: "c-search-hit", title: "Renamed Hit", created: t2, updated: t2)
        let replaced = ChatSelectionPolicy.upsertChatMeta(updatedMid, into: inserted)
        XCTAssertEqual(replaced.count, 3)
        XCTAssertEqual(replaced[1].title, "Renamed Hit")

        let localHit = ChatMeta(id: "c-search-hit", title: "Secret", created: t2, updated: t2, scope: "local")
        let evicted = ChatSelectionPolicy.upsertChatMeta(localHit, into: replaced)
        XCTAssertEqual(evicted.map(\.id), ["c-newest", "c-oldest"])

        let root = iosRootURL()
        let chatVM = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"), encoding: .utf8)
        XCTAssertTrue(chatVM.contains("ChatSelectionPolicy.upsertChatMeta(chat.meta, into: chats)"))
        XCTAssertTrue(chatVM.contains("updateChatMeta(cachedDetail)"))
    }

    // MARK: - Sibling D7-3: Locale-independent case folding on URLs and hosts

    func testNetworkingAndHostSecurityAvoidLocaleSensitiveCaseFolding() throws {
        let sampleCode = String(repeating: "a", count: 16)
        let parsed = try PairingURLParser.parse("HTTPS://LOCALHOST:8667/#token=\(sampleCode)")
        XCTAssertEqual(parsed.baseURL.scheme, "https")
        XCTAssertTrue(PairingURLParser.isPrivateLANHost("LOCALHOST"))
        XCTAssertTrue(PairingURLParser.isPrivateLANHost("STUDIO.LOCAL"))

        let root = iosRootURL()
        let networkingFiles = [
            "Sources/TonaCore/Networking/PairingURL+HostSecurity.swift",
            "Sources/TonaCore/Networking/PairingURL.swift",
            "Sources/TonaCore/Networking/BonjourEndpointBuilder.swift",
        ]
        for rel in networkingFiles {
            let source = try String(contentsOf: root.appendingPathComponent(rel), encoding: .utf8)
            XCTAssertFalse(source.contains("localizedLowercase"), "\(rel) must not use localizedLowercase")
            XCTAssertFalse(source.contains("localizedUppercase"), "\(rel) must not use localizedUppercase")
            XCTAssertFalse(source.contains("lowercased(with:"), "\(rel) must not use locale-dependent lowercased")
        }
    }
}

private final class AuditA30TodoMockClient: TonaClientProtocol, @unchecked Sendable {
    let isDemoMode = false
    let serverEndpoint = ServerEndpoint(name: "Audit", baseURL: URL(string: "http://127.0.0.1:8667")!, transport: .lan)
    private let base = OfflineDemoClient()
    private let openTodos: [TodoItem]
    private let completedTodos: [TodoItem]
    private let failAllView: Bool
    private let failCompletedView: Bool

    init(
        openTodos: [TodoItem],
        completedTodos: [TodoItem],
        failAllView: Bool = false,
        failCompletedView: Bool = false
    ) {
        self.openTodos = openTodos
        self.completedTodos = completedTodos
        self.failAllView = failAllView
        self.failCompletedView = failCompletedView
    }

    func verifySession() async throws -> Bool { true }
    func signOut() async throws {}
    func revokeAllSessions() async throws -> Int { 0 }
    func fetchDevicesInfo() async throws -> DevicesInfo { try await base.fetchDevicesInfo() }
    func listModels() async throws -> [ModelInfo] { [] }
    func useModel(id: String) async throws {}
    func listChats() async throws -> [ChatMeta] { [] }
    func createChat(title: String) async throws -> ChatDetail { try await base.createChat(title: title) }
    func getChat(id: String) async throws -> ChatDetail { try await base.getChat(id: id) }
    func deleteChat(id: String) async throws {}
    func streamMessage(chatID: String, content: String, attachments: [ChatAttachment]) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        base.streamMessage(chatID: chatID, content: content, attachments: attachments)
    }
    func listCanvasWidgets(chatID: String) async throws -> [CanvasWidget] { [] }
    func updateCalculatorWidget(_ request: CalculatorUpdateRequest) async throws -> CanvasWidget { try await base.updateCalculatorWidget(request) }
    func listTodos(view: String, listName: String?) async throws -> TodoListResponse {
        if view == "completed" {
            if failCompletedView { throw TonaAPIError(statusCode: 503, code: "unavailable", message: "Down") }
            return TodoListResponse(todos: completedTodos, counts: TodoCounts(), lists: [])
        }
        if failAllView { throw TonaAPIError(statusCode: 503, code: "unavailable", message: "Down") }
        return TodoListResponse(todos: openTodos, counts: TodoCounts(), lists: [])
    }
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

private final class AuditA30CapturedTitles: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [String] = []
    func append(_ value: String) { lock.lock(); values.append(value); lock.unlock() }
    func all() -> [String] { lock.lock(); defer { lock.unlock() }; return values }
}

private final class AuditA30HandlerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var handler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?
    func store(_ newHandler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?) { lock.lock(); handler = newHandler; lock.unlock() }
    func load() -> (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))? { lock.lock(); defer { lock.unlock() }; return handler }
}

private final class AuditA30MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = AuditA30HandlerBox()
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        guard let handler = Self.handlerBox.load() else {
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
