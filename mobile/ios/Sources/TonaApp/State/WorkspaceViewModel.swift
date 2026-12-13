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
    @Published public var pendingUploads: [PendingUpload] = []

    @Published public var notePages: [NoteNode] = []
    @Published public var searchQuery: String = ""
    @Published public var searchHits: [SearchHit] = []
    @Published public var errorMessage: String?

    private static let supportedSearchKinds: Set<String> = ["note", "document", "chat"]

    private var client: TonaClientProtocol
    private let offlineStore: OfflineWorkspaceStore
    private let syncEngine: SyncEngine
    private var searchTask: Task<Void, Never>?

    public init(
        client: TonaClientProtocol,
        offlineStore: OfflineWorkspaceStore,
        syncEngine: SyncEngine
    ) {
        self.client = client
        self.offlineStore = offlineStore
        self.syncEngine = syncEngine
    }

    public func replaceClient(_ newClient: TonaClientProtocol) {
        searchTask?.cancel()
        searchTask = nil
        self.client = newClient
        self.todos = []
        self.todoCounts = TodoCounts()
        self.todoLists = []
        self.documents = []
        self.documentFolders = []
        self.selectedFolder = "all"
        self.pendingUploads = []
        self.notePages = []
        self.searchQuery = ""
        self.searchHits = []
        self.errorMessage = nil
    }

    public func loadAll(isOnline: Bool, isDemoMode: Bool) async {
        await loadTodos(isOnline: isOnline, isDemoMode: isDemoMode)
        await loadDocuments(isOnline: isOnline, isDemoMode: isDemoMode)
        await loadNotes(isOnline: isOnline, isDemoMode: isDemoMode)
    }

    public func loadTodos(isOnline: Bool = false, isDemoMode: Bool = false) async {
        if isOnline && !isDemoMode {
            if let resp = try? await client.listTodos(view: "all", listName: nil) {
                try? await offlineStore.cacheRemoteSnapshot(todos: resp.todos)
            }
        }
        let cached = await offlineStore.todoListResponse(view: todoFilter.rawValue, listName: nil)
        todos = cached.todos
        todoCounts = cached.counts
        todoLists = cached.lists
    }

    public func addTodo(raw: String) async {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let bucket = todoFilter == .upcoming ? "week" : "today"
        do {
            _ = try await syncEngine.createTodo(title: trimmed, dueBucket: bucket, listName: nil)
            await loadTodos()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func toggleTodo(_ item: TodoItem) async {
        do {
            _ = try await syncEngine.toggleTodo(id: item.id)
            await loadTodos()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func updateTodo(id: String, request: TodoUpdateRequest) async -> TodoItem? {
        do {
            let updated = try await syncEngine.updateTodo(id: id, request: request)
            await loadTodos()
            return updated
        } catch {
            errorMessage = error.localizedDescription
            return nil
        }
    }

    public func deleteTodo(id: String) async {
        do {
            try await syncEngine.deleteTodo(id: id)
            await loadTodos()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func reorderTodo(id: String, beforeID: String?, afterID: String?) async {
        do {
            _ = try await syncEngine.reorderTodo(id: id, beforeID: beforeID, afterID: afterID)
            await loadTodos()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func moveTodo(in list: [TodoItem], fromIndex: Int, toIndex: Int) async {
        guard fromIndex >= 0, fromIndex < list.count, toIndex >= 0, toIndex < list.count, fromIndex != toIndex else {
            return
        }
        let moving = list[fromIndex]
        var remaining = list
        remaining.remove(at: fromIndex)
        let insertionIndex = min(toIndex, remaining.count)
        let beforeID = insertionIndex > 0 ? remaining[insertionIndex - 1].id : nil
        let afterID = insertionIndex < remaining.count ? remaining[insertionIndex].id : nil
        await reorderTodo(id: moving.id, beforeID: beforeID, afterID: afterID)
    }

    public func loadDocuments(isOnline: Bool = false, isDemoMode: Bool = false) async {
        if isOnline && !isDemoMode {
            if let resp = try? await client.listDocuments(folder: nil) {
                try? await offlineStore.cacheRemoteSnapshot(documents: resp.documents)
            }
        }
        let folderArg = selectedFolder == "all" ? nil : selectedFolder
        let cached = await offlineStore.cachedDocuments(folder: folderArg)
        documents = cached.documents
        documentFolders = cached.folders
        pendingUploads = await offlineStore.pendingUploads()
    }

    public func uploadScannedDocument(
        filename: String,
        pdfData: Data,
        mimeType: String = "application/pdf",
        isOnline: Bool,
        isDemoMode: Bool
    ) async -> (document: TonaDocument?, queued: Bool) {
        if isDemoMode && isOnline {
            if let doc = try? await client.uploadDocument(filename: filename, data: pdfData) {
                try? await offlineStore.cacheRemoteSnapshot(documents: [doc] + documents)
                selectedFolder = doc.folder.isEmpty ? "all" : doc.folder
                await loadDocuments()
                return (doc, false)
            }
        }
        do {
            let outcome = try await syncEngine.queueDocumentUpload(
                filename: filename,
                mimeType: mimeType,
                data: pdfData
            )
            if let doc = outcome.uploadedDocument {
                selectedFolder = doc.folder.isEmpty ? "all" : doc.folder
                await loadDocuments()
                return (doc, false)
            }
            await loadDocuments()
            return (nil, true)
        } catch {
            errorMessage = error.localizedDescription
            return (nil, false)
        }
    }

    public func fetchDocument(id: String, isOnline: Bool = false) async -> TonaDocument? {
        if let local = documents.first(where: { $0.id == id }), !isOnline || local.lineItems != nil {
            return local
        }
        let fetched = await DocumentDetailHydrator.fetchDocument(
            id: id,
            isOnline: isOnline,
            store: offlineStore,
            client: client
        )
        if let fetched {
            if let idx = documents.firstIndex(where: { $0.id == fetched.id }) {
                documents[idx] = fetched
            } else {
                documents.insert(fetched, at: 0)
            }
        }
        return fetched ?? documents.first(where: { $0.id == id })
    }

    public func fetchPreviewData(documentID: String, isOnline: Bool) async -> Data? {
        guard isOnline else { return nil }
        return try? await client.fetchDocumentPreview(id: documentID)
    }

    public func fetchPageData(documentID: String, page: Int, isOnline: Bool) async -> Data? {
        guard isOnline else { return nil }
        return try? await client.fetchDocumentPage(id: documentID, page: page, maxDim: 1600)
    }

    public func loadNotes(isOnline: Bool = false, isDemoMode: Bool = false) async {
        if isOnline && !isDemoMode {
            if let tree = try? await client.listNoteTree() {
                let nodes = tree.flatMap { $0.flattenedPages() }
                let cachedNotes = nodes.map { node in
                    CachedNote(
                        path: node.path,
                        name: node.name,
                        text: "",
                        rev: "",
                        updatedLabel: node.updatedLabel,
                        snippet: node.snippet
                    )
                }
                try? await offlineStore.cacheRemoteSnapshot(notes: cachedNotes)
            }
        }
        notePages = await offlineStore.cachedNoteNodes()
    }

    public func noteNeedsRemoteFetch(path: String) async -> Bool {
        await offlineStore.noteNeedsRemoteFetch(path: path)
    }

    public func fetchNotePage(path: String, isOnline: Bool, forceRemote: Bool = false) async -> NotePage? {
        let cleanPath = NotePage.stripLineFragment(path)
        let hasPendingSave = await offlineStore.pendingNotePaths().contains(cleanPath)
        let needsFetch: Bool
        if forceRemote {
            needsFetch = true
        } else {
            needsFetch = await offlineStore.noteNeedsRemoteFetch(path: cleanPath)
        }
        if let cached = await offlineStore.cachedNotePage(path: cleanPath),
           hasPendingSave || !needsFetch || !isOnline {
            return cached
        }
        guard isOnline else { return await offlineStore.cachedNotePage(path: cleanPath) }
        if let remote = try? await client.getNotePage(path: cleanPath) {
            try? await offlineStore.cacheNotePage(remote)
            return await offlineStore.cachedNotePage(path: cleanPath) ?? remote
        }
        return await offlineStore.cachedNotePage(path: cleanPath)
    }

    public func saveNotePage(
        path: String,
        name: String,
        text: String,
        rev: String,
        syncRev: Int64? = nil
    ) async -> NotePage? {
        do {
            let saved = try await syncEngine.saveNote(
                path: path,
                name: name,
                text: text,
                baseRev: rev,
                syncRev: syncRev
            )
            await loadNotes()
            return saved
        } catch {
            errorMessage = error.localizedDescription
            return nil
        }
    }

    public func fetchNoteVersions(path: String, isOnline: Bool) async -> [NoteVersion] {
        guard isOnline else { return [] }
        return (try? await client.listNoteVersions(path: path)) ?? []
    }

    public func fetchNoteVersionText(path: String, versionID: String, isOnline: Bool) async -> String? {
        guard isOnline else { return nil }
        return try? await client.getNoteVersionText(path: path, versionID: versionID)
    }

    public func cancelSearch() {
        searchTask?.cancel()
        searchTask = nil
    }

    public func scheduleSearch(
        _ query: String,
        isOnline: Bool,
        debounceNanoseconds: UInt64 = 200_000_000
    ) {
        searchTask?.cancel()
        searchQuery = query
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            searchTask = nil
            searchHits = []
            return
        }
        searchTask = Task { [weak self] in
            if debounceNanoseconds > 0 {
                try? await Task.sleep(nanoseconds: debounceNanoseconds)
            }
            guard let self, !Task.isCancelled else { return }
            await self.performSearch(query, isOnline: isOnline)
        }
    }

    public func performSearch(_ query: String, isOnline: Bool) async {
        searchQuery = query
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            searchHits = []
            return
        }
        if isOnline, let remoteHits = try? await client.search(query: trimmed, limit: 6) {
            guard !Task.isCancelled, searchQuery == query else { return }
            let filteredHits = remoteHits.filter { Self.supportedSearchKinds.contains($0.kind) }
            if !filteredHits.isEmpty {
                searchHits = filteredHits
                return
            }
        }
        guard !Task.isCancelled, searchQuery == query else { return }
        let offlineHits = await offlineStore.searchOffline(query: trimmed, limit: 6)
        guard !Task.isCancelled, searchQuery == query else { return }
        searchHits = offlineHits
    }
}
