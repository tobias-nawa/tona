// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public actor OfflineDemoClient: TonaClientProtocol {
    public nonisolated let isDemoMode: Bool = true
    public nonisolated let serverEndpoint: ServerEndpoint

    private var models: [ModelInfo]
    private var chats: [ChatDetail]
    private var widgetsByChat: [String: [CanvasWidget]]
    private var todos: [TodoItem]
    private var documents: [TonaDocument]
    private var notePages: [String: NotePage]
    private var noteVersions: [String: [(NoteVersion, String)]]
    private var noteOrder: [String]

    public init() {
        self.serverEndpoint = ServerEndpoint(
            id: "offline-demo",
            name: "Demo Workspace",
            baseURL: URL(string: "http://192.168.1.50:8667")!,
            transport: .demo
        )
        self.models = OfflineDemoSeed.makeModels()
        self.chats = OfflineDemoSeed.makeChats()
        self.widgetsByChat = OfflineDemoSeed.makeCanvasWidgets()
        self.todos = OfflineDemoSeed.makeTodos()
        self.documents = OfflineDemoSeed.makeDocuments()

        var pages: [String: NotePage] = [:]
        var versions: [String: [(NoteVersion, String)]] = [:]
        var order: [String] = []
        for (page, hist) in OfflineDemoSeed.makeNotes() {
            pages[page.path] = page
            versions[page.path] = hist
            order.append(page.path)
        }
        self.notePages = pages
        self.noteVersions = versions
        self.noteOrder = order
    }

    public func verifySession() async throws -> Bool { true }
    public func signOut() async throws {}
    public func revokeAllSessions() async throws -> Int { 1 }

    public func fetchDevicesInfo() async throws -> DevicesInfo {
        DevicesInfo(
            lanEnabled: false,
            https: false,
            baseURL: serverEndpoint.baseURL.absoluteString,
            activeSessions: 1,
            apiVersion: APICompatibility.clientAPIVersion,
            minClientAPI: 1,
            capabilities: ["sync_v1", "device_tokens_v1", "backup_v1"],
            version: "demo"
        )
    }

    public func listModels() async throws -> [ModelInfo] { models }

    public func useModel(id: String) async throws {
        models = models.map { item in
            ModelInfo(id: item.id, name: item.name, state: item.id == id ? "loaded" : "installed")
        }
    }

    public func listChats() async throws -> [ChatMeta] {
        chats.map(\.meta).sorted { $0.updated > $1.updated }
    }

    public func createChat(title: String) async throws -> ChatDetail {
        let cleanTitle = ChatDetail.sanitizedCreateTitle(title)
        let chat = ChatDetail(
            id: "c-\(UUID().uuidString.prefix(8))",
            title: cleanTitle.isEmpty ? "New chat" : cleanTitle
        )
        chats.insert(chat, at: 0)
        return chat
    }

    public func getChat(id: String) async throws -> ChatDetail {
        guard let chat = chats.first(where: { $0.id == id }) else {
            throw TonaAPIError(statusCode: 404, code: "not_found", message: "Chat not found.")
        }
        return chat
    }

    public func deleteChat(id: String) async throws {
        chats.removeAll { $0.id == id }
        widgetsByChat.removeValue(forKey: id)
    }

    public nonisolated func streamMessage(
        chatID: String,
        content: String,
        attachments: [ChatAttachment]
    ) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            Task {
                await self.executeDemoStream(
                    chatID: chatID,
                    content: content,
                    attachments: attachments,
                    continuation: continuation
                )
            }
        }
    }

    private func executeDemoStream(
        chatID: String,
        content: String,
        attachments: [ChatAttachment],
        continuation: AsyncThrowingStream<ChatStreamEvent, Error>.Continuation
    ) async {
        guard let idx = chats.firstIndex(where: { $0.id == chatID }) else {
            continuation.yield(.error(code: "not_found", message: "Chat not found."))
            continuation.finish()
            return
        }
        let userMsg = ChatMessage(role: "user", content: content, attachments: attachments.isEmpty ? nil : attachments)
        chats[idx].messages.append(userMsg)
        if chats[idx].title == "New chat" {
            let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
            chats[idx].title = trimmed.count > 34 ? String(trimmed.prefix(33)) + "\u{2026}" : trimmed
        }
        chats[idx].updated = Date()
        continuation.yield(.start(chats[idx].meta))

        let replyText = "Checked your local demo archive: Sonnenberg Metalworks (#2026-418) totals **\u{20AC}1,420.00** due Apr 14, and Helios-9 Manual (p. 4) specifies **24 Nm** cross-pattern torque for all M8 bolts."
        let chunks = replyText.split(separator: " ").map { String($0) + " " }
        for chunk in chunks {
            continuation.yield(.delta(text: chunk, reasoning: ""))
        }
        let assistantMsg = ChatMessage(
            role: "assistant",
            content: replyText,
            citations: [
                Citation(kind: "document", id: "doc-sonnenberg", title: "Sonnenberg Metalworks", page: 1),
                Citation(kind: "document", id: "doc-helios", title: "Helios-9 Manual", page: 4),
            ]
        )
        chats[idx].messages.append(assistantMsg)
        chats[idx].updated = Date()
        continuation.yield(.done(assistantMsg))
        continuation.finish()
    }

    public func listCanvasWidgets(chatID: String) async throws -> [CanvasWidget] {
        (widgetsByChat[chatID] ?? []).filter { !$0.isLocalScope }
    }

    public func updateCalculatorWidget(_ request: CalculatorUpdateRequest) async throws -> CanvasWidget {
        var widgets = widgetsByChat[request.chatID] ?? []
        guard let idx = widgets.firstIndex(where: { $0.id == request.widgetID }) else {
            throw TonaAPIError(statusCode: 404, code: "not_found", message: "Widget not found.")
        }
        widgets[idx].title = request.title
        widgets[idx].content.expression = request.expression
        widgets[idx].content.result = request.result
        widgets[idx].content.history = request.history
        widgets[idx].rev = request.rev + 1
        widgetsByChat[request.chatID] = widgets
        return widgets[idx]
    }

    public func listTodos(view: String, listName: String?) async throws -> TodoListResponse {
        let normalizedView = view.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let targetList = listName?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let filtered = todos.filter { Self.matchesTodoView($0, view: normalizedView, targetList: targetList) }
        let openTodos = todos.filter { !$0.done }
        let openToday = openTodos.filter(\.isDueTodayOrOverdue).count
        let openUpcoming = openTodos.filter { $0.dueBucket != "none" }.count
        let completed = todos.filter(\.done).count
        var listCounts: [String: Int] = [:]
        for todo in todos {
            let name = todo.listName ?? "General"
            listCounts[name, default: 0] += todo.done ? 0 : 1
        }
        let entries = listCounts.keys.sorted().map { TodoListEntry(name: $0, count: listCounts[$0] ?? 0) }
        return TodoListResponse(
            todos: filtered,
            counts: TodoCounts(today: openToday, upcoming: openUpcoming, all: openTodos.count, completed: completed),
            lists: entries
        )
    }

    private static func matchesTodoView(_ todo: TodoItem, view: String, targetList: String) -> Bool {
        if view == "completed" {
            return todo.done
        }
        if todo.done {
            return false
        }
        switch view {
        case "", "today":
            return todo.isDueTodayOrOverdue
        case "upcoming":
            return todo.dueBucket != "none"
        case "list":
            return (todo.listName ?? "").lowercased() == targetList.lowercased()
        default:
            if !targetList.isEmpty {
                return (todo.listName ?? "").lowercased() == targetList.lowercased()
            }
            return true
        }
    }

    public func createTodo(raw: String, dueBucket: String?, listName: String?) async throws -> TodoItem {
        let bucket = dueBucket ?? "today"
        let item = TodoItem(
            id: "t-\(UUID().uuidString.prefix(8))",
            title: raw.trimmingCharacters(in: .whitespacesAndNewlines),
            dueBucket: bucket,
            dueLabel: bucket == "today" ? "Today" : "Apr 22",
            listName: listName ?? "Workshop"
        )
        todos.insert(item, at: 0)
        return item
    }

    public func toggleTodo(id: String) async throws -> TodoItem {
        guard let idx = todos.firstIndex(where: { $0.id == id }) else {
            throw TonaAPIError(statusCode: 404, code: "not_found", message: "Todo not found.")
        }
        todos[idx].done.toggle()
        return todos[idx]
    }

    public func updateTodo(id: String, request: TodoUpdateRequest) async throws -> TodoItem {
        guard let idx = todos.firstIndex(where: { $0.id == id }) else {
            throw TonaAPIError(statusCode: 404, code: "not_found", message: "Todo not found.")
        }
        if let title = request.title { todos[idx].title = title }
        if let due = request.dueDate {
            todos[idx].dueDate = due
            todos[idx].dueLabel = due
        }
        if let bucket = request.dueBucket { todos[idx].dueBucket = bucket }
        if let list = request.listName { todos[idx].listName = list }
        if let done = request.done { todos[idx].done = done }
        if let subtasks = request.subtasks { todos[idx].subtasks = subtasks }
        return todos[idx]
    }

    public func deleteTodo(id: String) async throws {
        todos.removeAll { $0.id == id }
    }

    public func listDocuments(folder: String?) async throws -> DocumentListResponse {
        let allFolders = Array(Set(documents.map(\.folder))).sorted()
        let filtered: [TonaDocument]
        if let folder, !folder.isEmpty, folder != "all" {
            filtered = documents.filter { $0.folder == folder }
        } else {
            filtered = documents
        }
        return DocumentListResponse(documents: filtered, folders: allFolders)
    }

    public func getDocument(id: String) async throws -> TonaDocument {
        guard let doc = documents.first(where: { $0.id == id }) else {
            throw TonaAPIError(statusCode: 404, code: "not_found", message: "Document not found.")
        }
        return doc
    }

    public func uploadDocument(filename: String, data: Data) async throws -> TonaDocument {
        let cleanName = filename.isEmpty ? "2026-04-scanned-receipt.pdf" : filename
        let doc = TonaDocument(
            id: "doc-scan-\(UUID().uuidString.prefix(6))",
            origName: cleanName,
            title: "AWS Europe SARL - Receipt #0411",
            folder: "Cloud / AWS",
            docDate: "Today",
            amount: "\u{20AC}42.80"
        ).withDetails(
            summary: "Scanned document auto-filed into Cloud / AWS (\(data.count) bytes). S3 backup storage and Route 53 queries including 19% VAT.",
            pageCount: 1,
            lineItems: [
                DocumentLineItem(lineNo: 1, service: "S3 Backup Storage", amount: 31.40, displayAmount: "\u{20AC}31.40"),
                DocumentLineItem(lineNo: 2, service: "Route 53 Queries", amount: 4.57, displayAmount: "\u{20AC}4.57"),
                DocumentLineItem(lineNo: 3, service: "VAT (19%)", amount: 6.83, displayAmount: "\u{20AC}6.83"),
            ]
        )
        documents.insert(doc, at: 0)
        return doc
    }

    public func fetchDocumentPreview(id: String) async throws -> Data? { nil }
    public func fetchDocumentPage(id: String, page: Int, maxDim: Int) async throws -> Data? { nil }

    public func listNoteTree() async throws -> [NoteNode] {
        noteOrder.compactMap { path in
            guard let page = notePages[path] else { return nil }
            let preview = page.text
                .components(separatedBy: .newlines)
                .dropFirst()
                .joined(separator: " ")
                .trimmingCharacters(in: .whitespaces)
            let updated = noteVersions[path]?.last?.0.displayLabel ?? "Today"
            return NoteNode(path: page.path, name: page.name, snippet: preview, updatedLabel: updated)
        }
    }

    public func getNotePage(path: String) async throws -> NotePage {
        guard let page = notePages[path] else {
            throw TonaAPIError(statusCode: 404, code: "not_found", message: "Note not found.")
        }
        return page
    }

    public func saveNotePage(path: String, text: String, rev: String) async throws -> NotePage {
        guard var page = notePages[path] else {
            throw TonaAPIError(statusCode: 404, code: "not_found", message: "Note not found.")
        }
        let nextRev = String((Int(page.rev) ?? 1) + 1)
        page.text = text
        page.rev = nextRev
        notePages[path] = page
        let ver = NoteVersion(id: "v\(nextRev)", time: Date(), size: Int64(text.count), label: "v\(nextRev) \u{00B7} Just now")
        noteVersions[path, default: []].append((ver, text))
        return page
    }

    public func listNoteVersions(path: String) async throws -> [NoteVersion] {
        noteVersions[path]?.map(\.0) ?? []
    }

    public func getNoteVersionText(path: String, versionID: String) async throws -> String {
        guard let entry = noteVersions[path]?.first(where: { $0.0.id == versionID }) else {
            throw TonaAPIError(statusCode: 404, code: "not_found", message: "Version not found.")
        }
        return entry.1
    }

    public func search(query: String, limit: Int) async throws -> [SearchHit] {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !needle.isEmpty else { return [] }
        var hits: [SearchHit] = []
        for path in noteOrder {
            guard let page = notePages[path] else { continue }
            if page.name.lowercased().contains(needle) || page.text.lowercased().contains(needle) {
                hits.append(SearchHit(kind: "note", src: page.path, title: page.name, snippet: String(page.text.prefix(120))))
            }
        }
        for doc in documents {
            let haystack = "\(doc.title) \(doc.folder) \(doc.summary ?? "")".lowercased()
            if haystack.contains(needle) {
                hits.append(SearchHit(kind: "document", src: doc.id, title: doc.displayTitle, snippet: "\(doc.folder) \u{00B7} \(doc.displayAmount)"))
            }
        }
        for chat in chats {
            let matchesTitle = chat.title.lowercased().contains(needle)
            let matchesBody = chat.messages.contains { $0.content.lowercased().contains(needle) }
            if matchesTitle || matchesBody {
                hits.append(SearchHit(kind: "chat", src: chat.id, title: chat.title, snippet: "\(chat.messages.count) messages"))
            }
        }
        for todo in todos where !todo.isDeleted && !todo.isLocalScope {
            let matchesTitle = todo.title.lowercased().contains(needle)
            let matchesList = (todo.listName ?? "").lowercased().contains(needle)
            let matchesStep = todo.subtasks.contains { $0.text.lowercased().contains(needle) }
            if matchesTitle || matchesList || matchesStep {
                let parts = [todo.listName ?? "", todo.effectiveDueText].filter { !$0.isEmpty }
                hits.append(SearchHit(kind: "todo", src: todo.id, title: todo.title, snippet: parts.joined(separator: " \u{00B7} ")))
            }
        }
        return Array(hits.prefix(max(1, limit * 4)))
    }

    public func transcribeAudio(wavData: Data, filename: String, language: String?) async throws -> AudioTranscript {
        let lang: AppLanguage = (language == "de") ? .de : .en
        let text = TonaStrings.text("voice.sample", language: lang)
        return AudioTranscript(text: text, language: lang.rawValue, duration: max(1.0, Double(wavData.count) / 32_000.0))
    }
}
