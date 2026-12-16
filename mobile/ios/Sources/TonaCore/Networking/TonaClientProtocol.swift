// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public protocol TonaClientProtocol: Sendable {
    var isDemoMode: Bool { get }
    var serverEndpoint: ServerEndpoint { get }

    func verifySession() async throws -> Bool
    func signOut() async throws
    func revokeAllSessions() async throws -> Int
    func fetchDevicesInfo() async throws -> DevicesInfo

    func listModels() async throws -> [ModelInfo]
    func useModel(id: String) async throws

    func listChats() async throws -> [ChatMeta]
    func createChat(title: String) async throws -> ChatDetail
    func getChat(id: String) async throws -> ChatDetail
    func deleteChat(id: String) async throws
    func streamMessage(
        chatID: String,
        content: String,
        attachments: [ChatAttachment]
    ) -> AsyncThrowingStream<ChatStreamEvent, Error>

    func listCanvasWidgets(chatID: String) async throws -> [CanvasWidget]
    func updateCalculatorWidget(_ request: CalculatorUpdateRequest) async throws -> CanvasWidget

    func listTodos(view: String, listName: String?) async throws -> TodoListResponse
    func createTodo(raw: String, dueBucket: String?, listName: String?) async throws -> TodoItem
    func toggleTodo(id: String) async throws -> TodoItem
    func updateTodo(id: String, request: TodoUpdateRequest) async throws -> TodoItem
    func deleteTodo(id: String) async throws

    func listDocuments(folder: String?) async throws -> DocumentListResponse
    func getDocument(id: String) async throws -> TonaDocument
    func uploadDocument(filename: String, data: Data) async throws -> TonaDocument
    /// `idempotencyKey` stays the same across retries of one item so the server answers a repeat with the first document.
    func uploadDocument(filename: String, data: Data, idempotencyKey: String) async throws -> TonaDocument
    func fetchDocumentPreview(id: String) async throws -> Data?
    func fetchDocumentPage(id: String, page: Int, maxDim: Int) async throws -> Data?

    func listNoteTree() async throws -> [NoteNode]
    func getNotePage(path: String) async throws -> NotePage
    func saveNotePage(path: String, text: String, rev: String) async throws -> NotePage
    func listNoteVersions(path: String) async throws -> [NoteVersion]
    func getNoteVersionText(path: String, versionID: String) async throws -> String

    func search(query: String, limit: Int) async throws -> [SearchHit]
    func transcribeAudio(wavData: Data, filename: String, language: String?) async throws -> AudioTranscript
}

public extension TonaClientProtocol {
    func uploadDocument(filename: String, data: Data, idempotencyKey _: String) async throws -> TonaDocument {
        try await uploadDocument(filename: filename, data: data)
    }
}
