// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore
import XCTest

final class Audit997HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit997-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testDocumentDetailHydratorSkipsCacheWriteWhenShouldCommitReturnsFalse() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let summary = TonaDocument(
            id: "doc-997",
            origName: "invoice-997.pdf",
            title: "Invoice 997",
            folder: "Taxes",
            docDate: "2026-04-02",
            amount: "120.00"
        )
        try await store.seedIfEmpty(todos: [], notes: [], documents: [summary], chats: [])

        let detailed = summary.withDetails(
            summary: "Detailed tax invoice",
            pageCount: 2,
            lineItems: [DocumentLineItem(lineNo: 1, service: "Filing", amount: 120.0, currency: "EUR")]
        )
        let spyClient = Audit997DocumentSpyClient(detailedDocuments: ["doc-997": detailed])

        let staleResult = await DocumentDetailHydrator.fetchDocument(
            id: "doc-997",
            isOnline: true,
            store: store,
            client: spyClient,
            shouldCommit: { false }
        )
        XCTAssertNil(staleResult, "Hydrator must drop remote document when shouldCommit returns false")
        let cachedAfterStale = await store.cachedDocument(id: "doc-997")
        XCTAssertNil(cachedAfterStale?.lineItems, "Stale document fetch must not overwrite disk cache")

        let freshResult = await DocumentDetailHydrator.fetchDocument(
            id: "doc-997",
            isOnline: true,
            store: store,
            client: spyClient
        )
        XCTAssertEqual(freshResult?.lineItems?.count, 1)
        let cachedAfterFresh = await store.cachedDocument(id: "doc-997")
        XCTAssertEqual(cachedAfterFresh?.lineItems?.count, 1)
    }

    func testLocalizedSyncAndOfflineErrorCatalogsENAndDE() {
        let payloadEN = L10n.t("error.sync.payloadTooLarge", language: .en)
        let payloadDE = L10n.t("error.sync.payloadTooLarge", language: .de)
        XCTAssertNotEqual(payloadEN, "error.sync.payloadTooLarge")
        XCTAssertNotEqual(payloadDE, "error.sync.payloadTooLarge")
        XCTAssertNotEqual(payloadEN, payloadDE)
        XCTAssertTrue(payloadEN.contains("413"))
        XCTAssertTrue(payloadDE.contains("413"))

        let missingEN = L10n.t("error.sync.uploadFileMissing", language: .en, args: ["filename": "scan.pdf"])
        let missingDE = L10n.t("error.sync.uploadFileMissing", language: .de, args: ["filename": "scan.pdf"])
        XCTAssertEqual(missingEN, "scan.pdf: local file missing")
        XCTAssertEqual(missingDE, "scan.pdf: lokale Datei fehlt")

        let noteEN = L10n.t("error.offline.noteBodyNotLoaded", language: .en, args: ["path": "Work/Plan.md"])
        let noteDE = L10n.t("error.offline.noteBodyNotLoaded", language: .de, args: ["path": "Work/Plan.md"])
        XCTAssertTrue(noteEN.contains("Work/Plan.md"))
        XCTAssertTrue(noteDE.contains("Work/Plan.md"))
        XCTAssertNotEqual(noteEN, noteDE)

        let err = OfflineWorkspaceError.noteBodyNotLoaded(path: "Work/Plan.md")
        XCTAssertTrue(err.errorDescription?.contains("Work/Plan.md") == true)
    }

    func testViewModelGenerationGuardsAndShareExtensionAuthRevokedClear() throws {
        let root = iosRootURL()
        let chatVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(chatVM.contains("let gen = selectionGeneration"))
        XCTAssertTrue(chatVM.contains("guard selectionGeneration == gen else { return }"))
        XCTAssertTrue(chatVM.contains("selectionGeneration == gen,"))

        let workspaceVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        // Internal, not private: the WorkspaceViewModel extensions in other files read it.
        XCTAssertTrue(workspaceVM.contains("var sessionGeneration: UInt64 = 0"))
        XCTAssertTrue(workspaceVM.contains("sessionGeneration &+= 1"))
        XCTAssertTrue(workspaceVM.contains("shouldCommit: { [weak self] in"))
        XCTAssertTrue(workspaceVM.contains("guard sessionGeneration == gen else { return"))

        let shareVC = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/ShareViewController.swift"),
            encoding: .utf8
        )
        let revokedStart = try XCTUnwrap(shareVC.range(of: "if summary.authRevoked {"))
        let nextBranch = try XCTUnwrap(
            shareVC.range(of: "} else if summary.queuedCount == 0", range: revokedStart.upperBound..<shareVC.endIndex)
        )
        let revokedSlice = String(shareVC[revokedStart.lowerBound..<nextBranch.lowerBound])
        XCTAssertTrue(revokedSlice.contains("session = nil"), "Auth revocation must clear ShareSheetView session")
        XCTAssertTrue(revokedSlice.contains("attachments = []"), "Auth revocation must clear staged attachments")
    }
}

private actor Audit997DocumentSpyClient: TonaClientProtocol {
    nonisolated let isDemoMode: Bool = false
    nonisolated var serverEndpoint: ServerEndpoint { base.serverEndpoint }

    private let base = OfflineDemoClient()
    private let detailedDocuments: [String: TonaDocument]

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
