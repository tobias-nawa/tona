// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class Wave4AuditTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-wave4-audit-\(UUID().uuidString)", isDirectory: true)
    }

    func testSparseDocumentSyncDeltaPreservesRichMetadata() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let richJSON = """
        {
          "id": "doc-42",
          "state": "filed",
          "orig_name": "sonnenberg-2026.pdf",
          "title": "Sonnenberg Invoice",
          "sender": "Sonnenberg Metalworks",
          "doc_type": "invoice",
          "folder": "Inbox",
          "summary": "CNC machining batch 418",
          "doc_date": "2026-03-14",
          "amount": "1420.00",
          "currency": "USD",
          "page_count": 3,
          "has_preview": true,
          "file_ext": "pdf",
          "tags": ["manufacturing", "q1"],
          "fields": [
            {"key": "invoice_no", "value": "2026-418"}
          ],
          "line_items": [
            {"line_no": 1, "service": "CNC Milling", "amount": 1420.0, "currency": "USD"}
          ]
        }
        """
        let decoder = TonaJSONCoding.makeDecoder()
        let richDoc = try decoder.decode(TonaDocument.self, from: Data(richJSON.utf8))
        try await store.seedIfEmpty(todos: [], notes: [], documents: [richDoc], chats: [])

        let sparseDeltaJSON = """
        {
          "protocol_version": 1,
          "cursor": 20,
          "epoch": "ep-1",
          "documents": [
            {
              "id": "doc-42",
              "title": "Sonnenberg Invoice #418",
              "doc_type": "receipt",
              "folder": "Archive",
              "updated_at": "2026-04-12T10:30:00Z",
              "state": "filed"
            }
          ]
        }
        """
        let delta = try decoder.decode(SyncPullResponse.self, from: Data(sparseDeltaJSON.utf8))
        try await store.applyPullDelta(delta)

        let merged = await store.cachedDocument(id: "doc-42")
        XCTAssertNotNil(merged)
        XCTAssertEqual(merged?.title, "Sonnenberg Invoice #418")
        XCTAssertEqual(merged?.docType, "receipt")
        XCTAssertEqual(merged?.folder, "Archive")
        XCTAssertEqual(merged?.updatedAt, "2026-04-12T10:30:00Z")
        XCTAssertEqual(merged?.state, "filed")
        XCTAssertEqual(merged?.origName, "sonnenberg-2026.pdf")
        XCTAssertEqual(merged?.docDate, "2026-03-14")
        XCTAssertEqual(merged?.amount, "1420.00")
        XCTAssertEqual(merged?.currency, "USD")
        XCTAssertEqual(merged?.pageCount, 3)
        XCTAssertEqual(merged?.summary, "CNC machining batch 418")
        XCTAssertEqual(merged?.lineItems?.count, 1)
        XCTAssertEqual(merged?.lineItems?.first?.service, "CNC Milling")
        XCTAssertEqual(merged?.fields?.first?.key, "invoice_no")
        XCTAssertEqual(merged?.tags, ["manufacturing", "q1"])
    }

    func testNoteSourceRefStripsLineFragment() throws {
        XCTAssertEqual(NotePage.stripLineFragment("projects/plan.md#42"), "projects/plan.md")
        XCTAssertEqual(NotePage.stripLineFragment("projects/plan.md"), "projects/plan.md")
        XCTAssertEqual(NotePage.stripLineFragment("ops/runbook.md#12#extra"), "ops/runbook.md")
        XCTAssertEqual(NotePage.stripLineFragment(""), "")

        let iosRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        for relPath in [
            "Sources/TonaApp/Views/Todos/TodoDetailView.swift",
            "Sources/TonaApp/State/NavigationRouter.swift",
            "Sources/TonaApp/State/AppState.swift",
            "Sources/TonaApp/State/WorkspaceViewModel.swift",
        ] {
            let source = try String(contentsOf: iosRoot.appendingPathComponent(relPath), encoding: .utf8)
            XCTAssertTrue(
                source.contains("NotePage.stripLineFragment("),
                "\(relPath) must strip #lineNo fragments before opening or loading a note"
            )
        }
    }

    func testOnlineDocumentHydrationFetchesLineItemsAndCachesResult() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let listSummary = TonaDocument(
            id: "doc-9",
            origName: "aws-april.pdf",
            title: "AWS April",
            folder: "Cloud",
            docDate: "2026-04-01",
            amount: "88.00"
        )
        XCTAssertNil(listSummary.lineItems)
        try await store.seedIfEmpty(todos: [], notes: [], documents: [listSummary], chats: [])

        let detailed = listSummary.withDetails(
            summary: "Monthly cloud usage",
            pageCount: 2,
            lineItems: [
                DocumentLineItem(lineNo: 1, service: "EC2", amount: 58.0, currency: "EUR"),
                DocumentLineItem(lineNo: 2, service: "S3", amount: 30.0, currency: "EUR"),
            ]
        )
        let spyClient = Wave4DocumentSpyClient(detailedDocuments: ["doc-9": detailed])

        let offlineDoc = await DocumentDetailHydrator.fetchDocument(
            id: "doc-9",
            isOnline: false,
            store: store,
            client: spyClient
        )
        XCTAssertNil(offlineDoc?.lineItems)
        let callsAfterOffline = await spyClient.getDocumentCallCount
        XCTAssertEqual(callsAfterOffline, 0)

        let onlineDoc = await DocumentDetailHydrator.fetchDocument(
            id: "doc-9",
            isOnline: true,
            store: store,
            client: spyClient
        )
        XCTAssertEqual(onlineDoc?.summary, "Monthly cloud usage")
        XCTAssertEqual(onlineDoc?.lineItems?.count, 2)
        let callsAfterFirstOnline = await spyClient.getDocumentCallCount
        XCTAssertEqual(callsAfterFirstOnline, 1)

        let cachedAfterHydrate = await store.cachedDocument(id: "doc-9")
        XCTAssertEqual(cachedAfterHydrate?.lineItems?.count, 2)

        // Second online fetch should use cached line items without another network request.
        let secondOnlineDoc = await DocumentDetailHydrator.fetchDocument(
            id: "doc-9",
            isOnline: true,
            store: store,
            client: spyClient
        )
        XCTAssertEqual(secondOnlineDoc?.lineItems?.count, 2)
        let callsAfterSecondOnline = await spyClient.getDocumentCallCount
        XCTAssertEqual(callsAfterSecondOnline, 1)

        // Subsequent list snapshot without line items must preserve hydrated line items.
        try await store.cacheRemoteSnapshot(documents: [listSummary])
        let preserved = await store.cachedDocument(id: "doc-9")
        XCTAssertEqual(preserved?.lineItems?.count, 2)
    }
}

private actor Wave4DocumentSpyClient: TonaClientProtocol {
    nonisolated let isDemoMode: Bool = false
    nonisolated var serverEndpoint: ServerEndpoint { base.serverEndpoint }

    private let base = OfflineDemoClient()
    private let detailedDocuments: [String: TonaDocument]
    private(set) var getDocumentCallCount: Int = 0

    init(detailedDocuments: [String: TonaDocument]) {
        self.detailedDocuments = detailedDocuments
    }

    func verifySession() async throws -> Bool { try await base.verifySession() }
    func signOut() async throws { try await base.signOut() }
    func revokeAllSessions() async throws -> Int { try await base.revokeAllSessions() }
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

    func getDocument(id: String) async throws -> TonaDocument {
        getDocumentCallCount += 1
        if let doc = detailedDocuments[id] {
            return doc
        }
        return try await base.getDocument(id: id)
    }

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
