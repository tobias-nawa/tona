// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

extension TonaHTTPClient {
    public static func sanitizeMultipartFilename(_ raw: String, fallback: String = "dictation.wav") -> String {
        let stripped = raw.unicodeScalars.filter { scalar in
            let v = scalar.value
            if v < 0x20 || v == 0x7F { return false }
            if scalar == "\"" || scalar == "/" || scalar == "\\" { return false }
            return true
        }
        let cleaned = String(String.UnicodeScalarView(stripped)).trimmingCharacters(in: .whitespacesAndNewlines)
        return cleaned.isEmpty ? fallback : cleaned
    }

    public static func sanitizeLanguageCode(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= 16 else { return nil }
        let parts = trimmed.split(separator: "-", omittingEmptySubsequences: false)
        guard let primary = parts.first, (2...3).contains(primary.count),
              primary.unicodeScalars.allSatisfy({ ($0.value >= 65 && $0.value <= 90) || ($0.value >= 97 && $0.value <= 122) }) else {
            return nil
        }
        for subtag in parts.dropFirst() {
            guard (2...8).contains(subtag.count),
                  subtag.unicodeScalars.allSatisfy({
                      ($0.value >= 48 && $0.value <= 57)
                          || ($0.value >= 65 && $0.value <= 90)
                          || ($0.value >= 97 && $0.value <= 122)
                  }) else {
                return nil
            }
        }
        return trimmed
    }

    public func listCanvasWidgets(chatID: String) async throws -> [CanvasWidget] {
        struct CanvasResp: Decodable { let widgets: [CanvasWidget]? }
        let req = makeRequest(path: "/api/chats/\(escapePath(chatID))/canvas", method: "GET")
        let resp: CanvasResp = try await sendJSON(req)
        return (resp.widgets ?? []).filter { !$0.isLocalScope }
    }

    public func updateCalculatorWidget(_ request: CalculatorUpdateRequest) async throws -> CanvasWidget {
        struct Body: Encodable {
            let title: String
            let content: CanvasContent
            let rev: Int
        }
        let content = CanvasContent.calculator(
            expression: request.expression,
            result: request.result,
            history: request.history
        )
        let req = try makeJSONRequest(
            path: "/api/chats/\(escapePath(request.chatID))/canvas/\(escapePath(request.widgetID))",
            method: "PUT",
            body: Body(title: request.title, content: content, rev: request.rev)
        )
        return try await sendJSON(req)
    }

    public func listTodos(view: String, listName: String?) async throws -> TodoListResponse {
        var items = [URLQueryItem(name: "view", value: view)]
        if let listName, !listName.isEmpty {
            items.append(URLQueryItem(name: "list", value: listName))
        }
        let req = makeRequest(path: "/api/todos", method: "GET", queryItems: items)
        return try await sendJSON(req)
    }

    public func createTodo(raw: String, dueBucket: String?, listName: String?) async throws -> TodoItem {
        struct Body: Encodable {
            let raw: String
            let dueBucket: String?
            let listName: String?
            enum CodingKeys: String, CodingKey {
                case raw
                case dueBucket = "due_bucket"
                case listName = "list_name"
            }
        }
        let req = try makeJSONRequest(
            path: "/api/todos",
            method: "POST",
            body: Body(raw: raw, dueBucket: dueBucket, listName: listName)
        )
        return try await sendJSON(req)
    }

    public func toggleTodo(id: String) async throws -> TodoItem {
        let req = makeRequest(path: "/api/todos/\(escapePath(id))/toggle", method: "POST")
        return try await sendJSON(req)
    }

    public func updateTodo(id: String, request: TodoUpdateRequest) async throws -> TodoItem {
        let req = try makeJSONRequest(path: "/api/todos/\(escapePath(id))", method: "PATCH", body: request)
        return try await sendJSON(req)
    }

    public func deleteTodo(id: String) async throws {
        let req = makeRequest(path: "/api/todos/\(escapePath(id))", method: "DELETE")
        let (data, http) = try await sendRaw(req)
        try ensureSuccess(http: http, data: data)
    }

    public func listDocuments(folder: String?) async throws -> DocumentListResponse {
        var query: [URLQueryItem] = []
        if let folder, !folder.isEmpty, folder != "all" {
            query.append(URLQueryItem(name: "folder", value: folder))
        }
        let req = makeRequest(path: "/api/documents", method: "GET", queryItems: query)
        return try await sendJSON(req)
    }

    public func getDocument(id: String) async throws -> TonaDocument {
        let req = makeRequest(path: "/api/documents/\(escapePath(id))", method: "GET")
        let resp: DocumentDetailResponse = try await sendJSON(req)
        return resp.document
    }

    public func uploadDocument(filename: String, data: Data) async throws -> TonaDocument {
        try await uploadDocument(filename: filename, data: data, idempotencyKey: UUIDv7.generate())
    }

    public func uploadDocument(filename: String, data: Data, idempotencyKey: String) async throws -> TonaDocument {
        let safeName = Self.sanitizeMultipartFilename(filename, fallback: "scan.pdf")
        var req = makeRequest(
            path: "/api/documents",
            method: "POST",
            queryItems: [URLQueryItem(name: "name", value: safeName)]
        )
        req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        req.setValue(idempotencyKey, forHTTPHeaderField: "Idempotency-Key")
        // The server reads an upload for up to 5 minutes; URLSession's 60 s idle default would abort slower ones
        // and trigger a retry of work the server still finishes.
        req.timeoutInterval = Self.uploadTimeoutInterval
        req.httpBody = data
        let resp: DocumentDetailResponse = try await sendJSON(req)
        return resp.document
    }

    public func fetchDocumentPreview(id: String) async throws -> Data? {
        let req = makeRequest(path: "/api/documents/\(escapePath(id))/preview", method: "GET")
        let (data, http) = try await sendRaw(req)
        if http.statusCode == 204 || http.statusCode == 404 {
            return nil
        }
        try ensureSuccess(http: http, data: data)
        return data.isEmpty ? nil : data
    }

    public func fetchDocumentPage(id: String, page: Int, maxDim: Int) async throws -> Data? {
        let req = makeRequest(
            path: "/api/documents/\(escapePath(id))/page/\(max(1, page))",
            method: "GET",
            queryItems: [URLQueryItem(name: "max_dim", value: String(maxDim))]
        )
        let (data, http) = try await sendRaw(req)
        if http.statusCode == 204 || http.statusCode == 404 {
            return nil
        }
        try ensureSuccess(http: http, data: data)
        return data.isEmpty ? nil : data
    }

    public func listNoteTree() async throws -> [NoteNode] {
        struct TreeResp: Decodable { let tree: [NoteNode]? }
        let req = makeRequest(path: "/api/notes", method: "GET")
        let resp: TreeResp = try await sendJSON(req)
        return resp.tree ?? []
    }

    public func getNotePage(path: String) async throws -> NotePage {
        let req = makeRequest(
            path: "/api/notes/page",
            method: "GET",
            queryItems: [URLQueryItem(name: "path", value: path)]
        )
        return try await sendJSON(req)
    }

    public func saveNotePage(path: String, text: String, rev: String) async throws -> NotePage {
        struct Body: Encodable {
            let Path: String
            let Text: String
            let Rev: String
        }
        let req = try makeJSONRequest(
            path: "/api/notes/page",
            method: "PUT",
            body: Body(Path: path, Text: text, Rev: rev)
        )
        return try await sendJSON(req)
    }

    public func listNoteVersions(path: String) async throws -> [NoteVersion] {
        struct VersionsResp: Decodable { let versions: [NoteVersion]? }
        let req = makeRequest(
            path: "/api/notes/versions",
            method: "GET",
            queryItems: [URLQueryItem(name: "path", value: path)]
        )
        let resp: VersionsResp = try await sendJSON(req)
        return resp.versions ?? []
    }

    public func getNoteVersionText(path: String, versionID: String) async throws -> String {
        struct VersionTextResp: Decodable {
            let text: String
            let scope: String?
        }
        let req = makeRequest(
            path: "/api/notes/version",
            method: "GET",
            queryItems: [
                URLQueryItem(name: "path", value: path),
                URLQueryItem(name: "id", value: versionID),
            ]
        )
        let resp: VersionTextResp = try await sendJSON(req)
        if resp.scope?.lowercased() == "local" || NotePage.hasLocalFrontmatter(resp.text) {
            throw TonaAPIError(
                statusCode: 403,
                code: "local_scope",
                message: L10n.t("error.api.httpStatus", language: L10n.systemDefault(), args: ["code": "403"])
            )
        }
        return resp.text
    }

    public func search(query: String, limit: Int) async throws -> [SearchHit] {
        struct SearchResp: Decodable { let hits: [SearchHit]? }
        let req = makeRequest(
            path: "/api/search",
            method: "GET",
            queryItems: [
                URLQueryItem(name: "q", value: query),
                URLQueryItem(name: "kinds", value: "note,document,chat"),
                URLQueryItem(name: "limit", value: String(limit)),
            ]
        )
        let resp: SearchResp = try await sendJSON(req)
        return resp.hits ?? []
    }

    public func transcribeAudio(wavData: Data, filename: String, language: String?) async throws -> AudioTranscript {
        let boundary = "TonaAudio-\(UUID().uuidString)"
        let payload = buildMultipartAudio(boundary: boundary, data: wavData, filename: filename, language: language)

        var req = makeRequest(path: "/api/audio/transcriptions", method: "POST")
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        req.httpBody = payload
        let (data, http) = try await sendRaw(req)
        if http.statusCode == 404 {
            var fallback = makeRequest(path: "/api/audio/transcribe", method: "POST")
            fallback.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
            fallback.httpBody = payload
            return try await sendJSON(fallback)
        }
        try ensureSuccess(http: http, data: data)
        return try TonaJSONCoding.makeDecoder().decode(AudioTranscript.self, from: data)
    }

    internal func buildMultipartAudio(
        boundary: String,
        data: Data,
        filename: String,
        language: String?
    ) -> Data {
        var body = Data()
        func append(_ string: String) {
            if let encoded = string.data(using: .utf8) {
                body.append(encoded)
            }
        }
        let safeName = Self.sanitizeMultipartFilename(filename, fallback: "dictation.wav")
        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"file\"; filename=\"\(safeName)\"\r\n")
        append("Content-Type: audio/wav\r\n\r\n")
        body.append(data)
        append("\r\n")
        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"response_format\"\r\n\r\n")
        append("verbose_json\r\n")
        if let safeLang = Self.sanitizeLanguageCode(language) {
            append("--\(boundary)\r\n")
            append("Content-Disposition: form-data; name=\"language\"\r\n\r\n")
            append("\(safeLang)\r\n")
        }
        append("--\(boundary)--\r\n")
        return body
    }
}
