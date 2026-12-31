// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore
import XCTest

final class Audit1007HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1007-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testSignOutWipesLocalStoreImmediatelyEvenWhenOutgoingClientHangs() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let saved = PairedSession(
            serverName: "Home",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=secret",
            transport: .lan,
            deviceToken: "dev-tok-1007",
            deviceID: "dev-1007"
        )
        let sessionStore = InMemorySessionStore(initial: saved)
        let offlineStore = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let doc = TonaDocument(
            id: "doc-1007",
            origName: "tax-1007.pdf",
            title: "Tax 1007",
            folder: "Taxes",
            docDate: "2026-04-02",
            amount: "99.00"
        )
        try await offlineStore.seedIfEmpty(todos: [], notes: [], documents: [doc], chats: [])

        let hangingClient = Audit1007HangingSignOutClient()
        let start = ProcessInfo.processInfo.systemUptime
        let bgTask = await PairingPolicy.signOutLocallyAndRevokeInBackground(
            sessionStore: sessionStore,
            offlineStore: offlineStore,
            outgoingClient: hangingClient,
            revokeAll: false,
            revocationTimeoutNanoseconds: 500_000_000
        )
        let elapsedLocal = ProcessInfo.processInfo.systemUptime - start
        XCTAssertLessThan(elapsedLocal, 5.0, "Local sign-out must not wait on hanging network")
        XCTAssertNil(sessionStore.load(), "Session credentials must be wiped immediately")
        let cachedDoc = await offlineStore.cachedDocument(id: "doc-1007")
        XCTAssertNil(cachedDoc, "Offline workspace must be wiped immediately")

        let task = try XCTUnwrap(bgTask)
        await task.value
        let elapsedTotal = ProcessInfo.processInfo.systemUptime - start
        XCTAssertLessThan(elapsedTotal, 10.0, "Background revocation must respect bounded timeout")
        let signOutCalls = await hangingClient.signOutCalls
        XCTAssertEqual(signOutCalls, 1)

        // Verify revokeAll: true triggers revokeAllSessions() within the short timeout.
        try sessionStore.save(saved)
        let revokeStart = ProcessInfo.processInfo.systemUptime
        let revokeTask = await PairingPolicy.signOutLocallyAndRevokeInBackground(
            sessionStore: sessionStore,
            offlineStore: offlineStore,
            outgoingClient: hangingClient,
            revokeAll: true,
            revocationTimeoutNanoseconds: 500_000_000
        )
        XCTAssertNil(sessionStore.load())
        await revokeTask?.value
        XCTAssertLessThan(ProcessInfo.processInfo.systemUptime - revokeStart, 10.0)
        let revokeAllCalls = await hangingClient.revokeAllCalls
        XCTAssertEqual(revokeAllCalls, 1)
    }

    func testSSEParserCitationAndDocumentLocalizationENAndDE() throws {
        let ctxFrame = RawSSEFrame(event: "context_too_long", data: #"{"lookback_enabled":true}"#)
        let ctxEN = SSEParser.decodeLocalizedChatEvent(from: ctxFrame, language: .en)
        let ctxDE = SSEParser.decodeLocalizedChatEvent(from: ctxFrame, language: .de)
        XCTAssertEqual(ctxEN, .contextTooLong(message: "Context limit reached.", lookbackEnabled: true))
        XCTAssertEqual(ctxDE, .contextTooLong(message: "Kontextlimit erreicht.", lookbackEnabled: true))

        let errFrame = RawSSEFrame(event: "error", data: #"{"error":"internal"}"#)
        let errEN = SSEParser.decodeLocalizedChatEvent(from: errFrame, language: .en)
        let errDE = SSEParser.decodeLocalizedChatEvent(from: errFrame, language: .de)
        XCTAssertEqual(errEN, .error(code: "internal", message: "Stream failed."))
        XCTAssertEqual(errDE, .error(code: "internal", message: "Stream fehlgeschlagen."))

        let cite = Citation(kind: "document", id: "d1", title: "Invoice", page: 3)
        XCTAssertEqual(cite.localizedDisplayLabel(language: .en), "Invoice (p. 3)")
        XCTAssertEqual(cite.localizedDisplayLabel(language: .de), "Invoice (S. 3)")
        let noPageCite = Citation(kind: "note", id: "n1", title: "Home", page: nil)
        XCTAssertEqual(noPageCite.localizedDisplayLabel(language: .de), "Home")

        let pagesEN = L10n.t("docs.pagesWithExt", language: .en, args: ["n": "4", "ext": "PDF"])
        let pagesDE = L10n.t("docs.pagesWithExt", language: .de, args: ["n": "4", "ext": "PDF"])
        XCTAssertEqual(pagesEN, "4 pp \u{00B7} PDF")
        XCTAssertEqual(pagesDE, "4 S. \u{00B7} PDF")
    }

    func testSourceGuardsForSignOutOrderDocumentZoomViewerAndViews() throws {
        let root = iosRootURL()
        let authCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(authCoord.contains("PairingPolicy.signOutLocallyAndRevokeInBackground("))
        XCTAssertTrue(authCoord.contains("showOnboarding = true"))

        let httpClient = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaCore/Networking/TonaHTTPClient.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(httpClient.contains("signOutTimeoutInterval: TimeInterval = 4.0"))
        XCTAssertTrue(httpClient.contains("req.timeoutInterval = Self.signOutTimeoutInterval"))

        let zoomViewer = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Documents/DocumentZoomViewer.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(zoomViewer.contains("let requestedPage = currentPage"))
        XCTAssertTrue(zoomViewer.contains("guard !Task.isCancelled else { return }"))
        XCTAssertTrue(zoomViewer.contains("if !Task.isCancelled, requestedPage == currentPage, let decoded"))

        let chatViews = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Chat/ChatMessageViews.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(chatViews.contains("cite.localizedDisplayLabel(language: appState.language)"))

        let docDetail = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Documents/DocumentDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(docDetail.contains("appState.t(\"docs.pagesWithExt\""))
    }
}

private actor Audit1007HangingSignOutClient: TonaClientProtocol {
    nonisolated let isDemoMode: Bool = false
    nonisolated var serverEndpoint: ServerEndpoint { base.serverEndpoint }

    private let base = OfflineDemoClient()
    private(set) var signOutCalls: Int = 0
    private(set) var revokeAllCalls: Int = 0

    func verifySession() async throws -> Bool { try await base.verifySession() }

    func signOut() async throws {
        signOutCalls += 1
        try await Task.sleep(nanoseconds: 30_000_000_000)
    }

    func revokeAllSessions() async throws -> Int {
        revokeAllCalls += 1
        try await Task.sleep(nanoseconds: 30_000_000_000)
        return 1
    }

    func fetchDevicesInfo() async throws -> DevicesInfo { try await base.fetchDevicesInfo() }
    func listModels() async throws -> [ModelInfo] { try await base.listModels() }
    func useModel(id: String) async throws { try await base.useModel(id: id) }
    func listChats() async throws -> [ChatMeta] { try await base.listChats() }
    func createChat(title: String) async throws -> ChatDetail { try await base.createChat(title: title) }
    func getChat(id: String) async throws -> ChatDetail { try await base.getChat(id: id) }
    func deleteChat(id: String) async throws { try await base.deleteChat(id: id) }

    nonisolated func streamMessage(
        chatID: String,
        content: String,
        attachments: [ChatAttachment]
    ) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        base.streamMessage(chatID: chatID, content: content, attachments: attachments)
    }

    func listCanvasWidgets(chatID: String) async throws -> [CanvasWidget] {
        try await base.listCanvasWidgets(chatID: chatID)
    }

    func updateCalculatorWidget(_ request: CalculatorUpdateRequest) async throws -> CanvasWidget {
        try await base.updateCalculatorWidget(request)
    }

    func listTodos(view: String, listName: String?) async throws -> TodoListResponse {
        try await base.listTodos(view: view, listName: listName)
    }

    func createTodo(raw: String, dueBucket: String?, listName: String?) async throws -> TodoItem {
        try await base.createTodo(raw: raw, dueBucket: dueBucket, listName: listName)
    }

    func toggleTodo(id: String) async throws -> TodoItem { try await base.toggleTodo(id: id) }

    func updateTodo(id: String, request: TodoUpdateRequest) async throws -> TodoItem {
        try await base.updateTodo(id: id, request: request)
    }

    func deleteTodo(id: String) async throws { try await base.deleteTodo(id: id) }

    func listDocuments(folder: String?) async throws -> DocumentListResponse {
        try await base.listDocuments(folder: folder)
    }

    func getDocument(id: String) async throws -> TonaDocument { try await base.getDocument(id: id) }

    func uploadDocument(filename: String, data: Data) async throws -> TonaDocument {
        try await base.uploadDocument(filename: filename, data: data)
    }

    func fetchDocumentPreview(id: String) async throws -> Data? {
        try await base.fetchDocumentPreview(id: id)
    }

    func fetchDocumentPage(id: String, page: Int, maxDim: Int) async throws -> Data? {
        try await base.fetchDocumentPage(id: id, page: page, maxDim: maxDim)
    }

    func listNoteTree() async throws -> [NoteNode] { try await base.listNoteTree() }
    func getNotePage(path: String) async throws -> NotePage { try await base.getNotePage(path: path) }

    func saveNotePage(path: String, text: String, rev: String) async throws -> NotePage {
        try await base.saveNotePage(path: path, text: text, rev: rev)
    }

    func listNoteVersions(path: String) async throws -> [NoteVersion] {
        try await base.listNoteVersions(path: path)
    }

    func getNoteVersionText(path: String, versionID: String) async throws -> String {
        try await base.getNoteVersionText(path: path, versionID: versionID)
    }

    func search(query: String, limit: Int) async throws -> [SearchHit] {
        try await base.search(query: query, limit: limit)
    }

    func transcribeAudio(wavData: Data, filename: String, language: String?) async throws -> AudioTranscript {
        try await base.transcribeAudio(wavData: wavData, filename: filename, language: language)
    }
}
