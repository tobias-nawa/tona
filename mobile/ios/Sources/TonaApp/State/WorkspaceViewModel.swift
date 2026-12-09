// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore

@MainActor
public final class WorkspaceViewModel: ObservableObject {
    @Published public var todoFilter: TodoFilterView = .today
    @Published public var todos: [TodoItem] = []
    @Published public var todoCounts: TodoCounts = TodoCounts()
    @Published public var todoLists: [TodoListEntry] = []

    @Published public var documents: [TonaDocument] = []
    @Published public var documentFolders: [String] = []
    @Published public var selectedFolder: String = "all"

    @Published public var notePages: [NoteNode] = []
    @Published public var searchQuery: String = ""
    @Published public var searchHits: [SearchHit] = []
    @Published public var errorMessage: String?

    private var client: TonaClientProtocol

    public init(client: TonaClientProtocol) {
        self.client = client
    }

    public func replaceClient(_ newClient: TonaClientProtocol) {
        self.client = newClient
        self.todos = []
        self.documents = []
        self.notePages = []
        self.searchHits = []
    }

    public func loadAll() async {
        await loadTodos()
        await loadDocuments()
        await loadNotes()
    }

    public func loadTodos() async {
        do {
            let resp = try await client.listTodos(view: todoFilter.rawValue, listName: nil)
            todos = resp.todos
            todoCounts = resp.counts
            todoLists = resp.lists
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func addTodo(raw: String) async {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let bucket = todoFilter == .upcoming ? "week" : "today"
        do {
            _ = try await client.createTodo(raw: trimmed, dueBucket: bucket, listName: nil)
            await loadTodos()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func toggleTodo(_ item: TodoItem) async {
        do {
            let updated = try await client.toggleTodo(id: item.id)
            if let idx = todos.firstIndex(where: { $0.id == updated.id }) {
                todos[idx] = updated
            }
            await loadTodos()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func updateTodo(id: String, request: TodoUpdateRequest) async -> TodoItem? {
        do {
            let updated = try await client.updateTodo(id: id, request: request)
            if let idx = todos.firstIndex(where: { $0.id == updated.id }) {
                todos[idx] = updated
            }
            await loadTodos()
            return updated
        } catch {
            errorMessage = error.localizedDescription
            return nil
        }
    }

    public func loadDocuments() async {
        do {
            let folderArg = selectedFolder == "all" ? nil : selectedFolder
            let resp = try await client.listDocuments(folder: folderArg)
            documents = resp.documents
            documentFolders = resp.folders
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func uploadScannedDocument(filename: String, pdfData: Data) async -> TonaDocument? {
        do {
            let doc = try await client.uploadDocument(filename: filename, data: pdfData)
            selectedFolder = doc.folder.isEmpty ? "all" : doc.folder
            await loadDocuments()
            return doc
        } catch {
            errorMessage = error.localizedDescription
            return nil
        }
    }

    public func fetchDocument(id: String) async -> TonaDocument? {
        if let cached = documents.first(where: { $0.id == id }) {
            return cached
        }
        return try? await client.getDocument(id: id)
    }

    public func fetchPreviewData(documentID: String) async -> Data? {
        try? await client.fetchDocumentPreview(id: documentID)
    }

    public func fetchPageData(documentID: String, page: Int) async -> Data? {
        try? await client.fetchDocumentPage(id: documentID, page: page, maxDim: 1600)
    }

    public func loadNotes() async {
        do {
            let tree = try await client.listNoteTree()
            notePages = tree.flatMap { $0.flattenedPages() }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func fetchNotePage(path: String) async -> NotePage? {
        try? await client.getNotePage(path: path)
    }

    public func saveNotePage(path: String, text: String, rev: String) async -> NotePage? {
        try? await client.saveNotePage(path: path, text: text, rev: rev)
    }

    public func fetchNoteVersions(path: String) async -> [NoteVersion] {
        (try? await client.listNoteVersions(path: path)) ?? []
    }

    public func fetchNoteVersionText(path: String, versionID: String) async -> String? {
        try? await client.getNoteVersionText(path: path, versionID: versionID)
    }

    public func performSearch(_ query: String) async {
        searchQuery = query
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            searchHits = []
            return
        }
        do {
            searchHits = try await client.search(query: trimmed, limit: 6)
        } catch {
            searchHits = []
        }
    }
}
