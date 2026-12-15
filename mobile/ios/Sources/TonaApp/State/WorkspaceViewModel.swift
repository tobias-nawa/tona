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
    internal let syncEngine: SyncEngine
    private let isSessionActive: @MainActor () -> Bool
    private var searchTask: Task<Void, Never>?
    private var sessionGeneration: UInt64 = 0

    public var currentSessionGeneration: UInt64 { sessionGeneration }

    public init(
        client: TonaClientProtocol,
        offlineStore: OfflineWorkspaceStore,
        syncEngine: SyncEngine,
        isSessionActive: @MainActor @escaping () -> Bool = { true }
    ) {
        self.client = client
        self.offlineStore = offlineStore
        self.syncEngine = syncEngine
        self.isSessionActive = isSessionActive
    }

    public func invalidateSession() {
        searchTask?.cancel()
        searchTask = nil
        sessionGeneration &+= 1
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

    public func replaceClient(_ newClient: TonaClientProtocol) {
        self.client = newClient
        invalidateSession()
    }

    public func canMutate(expectedSessionGeneration: UInt64? = nil) -> Bool {
        guard isSessionActive() else { return false }
        if let expected = expectedSessionGeneration, expected != sessionGeneration {
            return false
        }
        return true
    }

    private func isCurrentSession(_ generation: UInt64) -> Bool {
        sessionGeneration == generation
    }

    public func loadAll(isOnline: Bool, isDemoMode: Bool) async {
        let gen = sessionGeneration
        await loadTodos(isOnline: isOnline, isDemoMode: isDemoMode)
        guard sessionGeneration == gen else { return }
        await loadDocuments(isOnline: isOnline, isDemoMode: isDemoMode)
        guard sessionGeneration == gen else { return }
        await loadNotes(isOnline: isOnline, isDemoMode: isDemoMode)
    }

    public func loadTodos(isOnline: Bool = false, isDemoMode: Bool = false) async {
        let gen = sessionGeneration
        let storeGen = await offlineStore.storeGeneration
        guard sessionGeneration == gen else { return }
        if isOnline && !isDemoMode {
            _ = await TodoFallbackHydrator.refreshSnapshot(
                client: client,
                store: offlineStore,
                expectedStoreGeneration: storeGen,
                shouldCommit: { [weak self] in
                    await self?.isCurrentSession(gen) ?? false
                }
            )
            guard sessionGeneration == gen else { return }
        }
        guard sessionGeneration == gen else { return }
        let cached = await offlineStore.todoListResponse(view: todoFilter.rawValue, listName: nil)
        guard sessionGeneration == gen else { return }
        todos = cached.todos
        todoCounts = cached.counts
        todoLists = cached.lists
    }

    public func loadDocuments(isOnline: Bool = false, isDemoMode: Bool = false) async {
        let gen = sessionGeneration
        let storeGen = await offlineStore.storeGeneration
        let syncGen = await offlineStore.syncMutationGeneration
        guard sessionGeneration == gen else { return }
        if isOnline && !isDemoMode {
            if let resp = try? await client.listDocuments(folder: nil) {
                guard sessionGeneration == gen else { return }
                let sharedDocs = resp.sharedDocuments
                try? await offlineStore.cacheRemoteSnapshot(
                    documents: sharedDocs,
                    expectedStoreGeneration: storeGen,
                    expectedSyncMutationGeneration: syncGen
                )
                guard sessionGeneration == gen else { return }
            }
        }
        guard sessionGeneration == gen else { return }
        let folderArg = selectedFolder == "all" ? nil : selectedFolder
        let cached = await offlineStore.cachedDocuments(folder: folderArg)
        let uploads = await offlineStore.pendingUploads()
        guard sessionGeneration == gen else { return }
        documents = cached.documents
        documentFolders = cached.folders
        pendingUploads = uploads
        await pruneUnavailableSearchHits()
    }

    public func uploadScannedDocument(
        filename: String,
        pdfData: Data,
        mimeType: String = "application/pdf",
        isOnline: Bool,
        isDemoMode: Bool,
        expectedSessionGeneration: UInt64? = nil
    ) async -> (document: TonaDocument?, queued: Bool) {
        guard canMutate(expectedSessionGeneration: expectedSessionGeneration) else { return (nil, false) }
        let gen = sessionGeneration
        let storeGen = await offlineStore.storeGeneration
        guard sessionGeneration == gen else { return (nil, false) }
        if isDemoMode && isOnline {
            if let doc = try? await client.uploadDocument(filename: filename, data: pdfData) {
                guard sessionGeneration == gen else { return (nil, false) }
                try? await offlineStore.cacheDocument(doc, expectedStoreGeneration: storeGen)
                guard sessionGeneration == gen else { return (nil, false) }
                selectedFolder = doc.folder.isEmpty ? "all" : doc.folder
                await loadDocuments()
                return (doc, false)
            }
        }
        guard sessionGeneration == gen else { return (nil, false) }
        do {
            let outcome = try await syncEngine.queueDocumentUpload(filename: filename, mimeType: mimeType, data: pdfData)
            guard sessionGeneration == gen else { return (nil, false) }
            if let doc = outcome.uploadedDocument {
                selectedFolder = doc.folder.isEmpty ? "all" : doc.folder
                await loadDocuments()
                return (doc, false)
            }
            let disposition = await offlineStore.uploadDisposition(id: outcome.upload.id)
            guard sessionGeneration == gen else { return (nil, false) }
            await loadDocuments()
            if case let .rejected(reason) = disposition {
                errorMessage = reason
                return (nil, false)
            }
            return (nil, true)
        } catch {
            guard sessionGeneration == gen else { return (nil, false) }
            errorMessage = error.localizedDescription
            return (nil, false)
        }
    }

    public func fetchDocument(id: String, isOnline: Bool = false, forceRemote: Bool = false) async -> TonaDocument? {
        if !forceRemote,
           let local = documents.first(where: { $0.id == id && !$0.isLocalScope }),
           !isOnline || local.lineItems != nil {
            return local
        }
        let gen = sessionGeneration
        let storeGen = await offlineStore.storeGeneration
        guard sessionGeneration == gen else { return nil }
        let fetched: TonaDocument?
        if isOnline && forceRemote {
            fetched = await DocumentDetailHydrator.refreshDocument(
                id: id,
                store: offlineStore,
                client: client,
                expectedStoreGeneration: storeGen,
                shouldCommit: { [weak self] in
                    await self?.isCurrentSession(gen) ?? false
                }
            )
        } else {
            fetched = await DocumentDetailHydrator.fetchDocument(
                id: id,
                isOnline: isOnline,
                store: offlineStore,
                client: client,
                expectedStoreGeneration: storeGen,
                shouldCommit: { [weak self] in
                    await self?.isCurrentSession(gen) ?? false
                }
            )
        }
        guard sessionGeneration == gen else { return nil }
        if let fetched, !fetched.isLocalScope {
            if let idx = documents.firstIndex(where: { $0.id == fetched.id }) {
                documents[idx] = fetched
            } else {
                documents.insert(fetched, at: 0)
            }
            return fetched
        }
        documents.removeAll { $0.id == id }
        removeSearchHit(kind: "document", src: id)
        return nil
    }

    public func fetchPreviewData(documentID: String, isOnline: Bool) async -> Data? {
        guard isOnline else { return nil }
        let gen = sessionGeneration
        let syncGen = await offlineStore.syncMutationGeneration
        guard sessionGeneration == gen else { return nil }
        let data = try? await client.fetchDocumentPreview(id: documentID)
        return await validatedDocumentBinary(data, id: documentID, gen: gen, syncGen: syncGen)
    }

    public func fetchPageData(documentID: String, page: Int, isOnline: Bool) async -> Data? {
        guard isOnline else { return nil }
        let gen = sessionGeneration
        let syncGen = await offlineStore.syncMutationGeneration
        guard sessionGeneration == gen else { return nil }
        let data = try? await client.fetchDocumentPage(id: documentID, page: page, maxDim: 1600)
        return await validatedDocumentBinary(data, id: documentID, gen: gen, syncGen: syncGen)
    }

    private func validatedDocumentBinary(_ data: Data?, id: String, gen: UInt64, syncGen: UInt64) async -> Data? {
        guard sessionGeneration == gen else { return nil }
        if await offlineStore.syncMutationGeneration != syncGen {
            guard await offlineStore.cachedDocument(id: id) != nil, sessionGeneration == gen else { return nil }
        }
        return data
    }

    public func loadNotes(isOnline: Bool = false, isDemoMode: Bool = false) async {
        let gen = sessionGeneration
        let storeGen = await offlineStore.storeGeneration
        let syncGen = await offlineStore.syncMutationGeneration
        guard sessionGeneration == gen else { return }
        if isOnline && !isDemoMode {
            if let tree = try? await client.listNoteTree() {
                guard sessionGeneration == gen else { return }
                let nodes = tree.flatMap { $0.flattenedPages() }
                let cachedNotes = nodes.map {
                    CachedNote(path: $0.path, name: $0.name, text: "", rev: "", updatedLabel: $0.updatedLabel, snippet: $0.snippet)
                }
                try? await offlineStore.cacheRemoteSnapshot(
                    notes: cachedNotes,
                    expectedStoreGeneration: storeGen,
                    expectedSyncMutationGeneration: syncGen
                )
                guard sessionGeneration == gen else { return }
            }
        }
        guard sessionGeneration == gen else { return }
        let loadedPages = await offlineStore.cachedNoteNodes()
        guard sessionGeneration == gen else { return }
        notePages = loadedPages
        await pruneUnavailableSearchHits()
    }

    public func noteNeedsRemoteFetch(path: String) async -> Bool {
        await offlineStore.noteNeedsRemoteFetch(path: path)
    }

    public func fetchNotePage(path: String, isOnline: Bool, forceRemote: Bool = false) async -> NotePage? {
        let gen = sessionGeneration
        let storeGen = await offlineStore.storeGeneration
        guard sessionGeneration == gen else { return nil }
        let cleanPath = NotePage.stripLineFragment(path)
        let hasPendingSave = await offlineStore.pendingNotePaths().contains(cleanPath)
        guard sessionGeneration == gen else { return nil }
        let needsFetch = forceRemote ? true : await offlineStore.noteNeedsRemoteFetch(path: cleanPath)
        let cached = await offlineStore.cachedNotePage(path: cleanPath)
        guard sessionGeneration == gen else { return nil }
        if let cached, hasPendingSave || !needsFetch || !isOnline {
            return cached
        }
        guard isOnline else { return cached }
        return await fetchRemoteNotePage(cleanPath: cleanPath, gen: gen, storeGen: storeGen)
    }

    private func fetchRemoteNotePage(cleanPath: String, gen: UInt64, storeGen: UInt64) async -> NotePage? {
        let syncGen = await offlineStore.syncMutationGeneration
        guard sessionGeneration == gen else { return nil }
        do {
            let remote = try await client.getNotePage(path: cleanPath)
            guard sessionGeneration == gen else { return nil }
            let committed = (try? await offlineStore.cacheNotePage(
                remote, expectedStoreGeneration: storeGen, expectedSyncMutationGeneration: syncGen
            )) ?? false
            guard sessionGeneration == gen else { return nil }
            if remote.isLocalScope {
                removeNoteFromState(cleanPath)
                return nil
            }
            if committed {
                return await offlineStore.cachedNotePage(path: cleanPath) ?? remote
            }
            let current = await offlineStore.cachedNotePage(path: cleanPath)
            guard sessionGeneration == gen else { return nil }
            if current == nil { removeNoteFromState(cleanPath) }
            return current
        } catch let apiError as TonaAPIError where apiError.statusCode == 403 || apiError.statusCode == 404 {
            guard sessionGeneration == gen else { return nil }
            try? await offlineStore.evictNote(path: cleanPath, expectedStoreGeneration: storeGen)
            guard sessionGeneration == gen else { return nil }
            removeNoteFromState(cleanPath)
            return nil
        } catch {
            guard sessionGeneration == gen else { return nil }
            return await offlineStore.cachedNotePage(path: cleanPath)
        }
    }

    private func removeNoteFromState(_ cleanPath: String) {
        notePages.removeAll { $0.path == cleanPath }
        removeSearchHit(kind: "note", src: cleanPath)
    }

    public func saveNotePage(
        path: String,
        name: String,
        text: String,
        rev: String,
        syncRev: Int64? = nil,
        expectedSessionGeneration: UInt64? = nil
    ) async -> NotePage? {
        guard canMutate(expectedSessionGeneration: expectedSessionGeneration) else { return nil }
        let gen = sessionGeneration
        let storeGen = await offlineStore.storeGeneration
        guard sessionGeneration == gen, isSessionActive() else { return nil }
        do {
            let saved = try await syncEngine.saveNoteIfCurrent(
                path: path, name: name, text: text, baseRev: rev, syncRev: syncRev, expectedStoreGeneration: storeGen
            )
            guard sessionGeneration == gen else { return nil }
            await loadNotes()
            return saved
        } catch {
            guard sessionGeneration == gen else { return nil }
            errorMessage = error.localizedDescription
            return nil
        }
    }

    public func fetchNoteVersions(path: String, isOnline: Bool) async -> [NoteVersion] {
        guard isOnline else { return [] }
        let gen = sessionGeneration
        let storeGen = await offlineStore.storeGeneration
        let syncGen = await offlineStore.syncMutationGeneration
        guard sessionGeneration == gen else { return [] }
        let cleanPath = NotePage.stripLineFragment(path)
        do {
            let versions = try await client.listNoteVersions(path: cleanPath)
            guard sessionGeneration == gen else { return [] }
            if await offlineStore.syncMutationGeneration != syncGen {
                guard await offlineStore.cachedNote(path: cleanPath) != nil else { return [] }
                guard sessionGeneration == gen else { return [] }
            }
            return versions
        } catch let apiError as TonaAPIError where apiError.statusCode == 403 || apiError.statusCode == 404 {
            guard sessionGeneration == gen else { return [] }
            await evictUnavailableNote(path: cleanPath, storeGeneration: storeGen, sessionGeneration: gen)
            return []
        } catch {
            return []
        }
    }

    public func fetchNoteVersionText(path: String, versionID: String, isOnline: Bool) async -> String? {
        guard isOnline else { return nil }
        let gen = sessionGeneration
        let storeGen = await offlineStore.storeGeneration
        let syncGen = await offlineStore.syncMutationGeneration
        guard sessionGeneration == gen else { return nil }
        let cleanPath = NotePage.stripLineFragment(path)
        do {
            let text = try await client.getNoteVersionText(path: cleanPath, versionID: versionID)
            guard sessionGeneration == gen else { return nil }
            if NotePage.hasLocalFrontmatter(text) {
                await evictUnavailableNote(path: cleanPath, storeGeneration: storeGen, sessionGeneration: gen)
                return nil
            }
            if await offlineStore.syncMutationGeneration != syncGen {
                guard await offlineStore.cachedNote(path: cleanPath) != nil else { return nil }
                guard sessionGeneration == gen else { return nil }
            }
            return text
        } catch let apiError as TonaAPIError where apiError.statusCode == 403 || apiError.statusCode == 404 {
            guard sessionGeneration == gen else { return nil }
            await evictUnavailableNote(path: cleanPath, storeGeneration: storeGen, sessionGeneration: gen)
            return nil
        } catch {
            return nil
        }
    }

    private func evictUnavailableNote(path cleanPath: String, storeGeneration: UInt64, sessionGeneration gen: UInt64) async {
        try? await offlineStore.evictNote(path: cleanPath, expectedStoreGeneration: storeGeneration)
        guard sessionGeneration == gen else { return }
        notePages.removeAll { $0.path == cleanPath }
        removeSearchHit(kind: "note", src: cleanPath)
    }

    public func removeSearchHit(kind: String, src: String) {
        searchHits.removeAll { $0.matches(kind: kind, src: src) }
    }

    public func pruneUnavailableSearchHits() async {
        guard !searchHits.isEmpty else { return }
        let gen = sessionGeneration
        let current = searchHits
        let filtered = await offlineStore.filterAvailableSearchHits(current)
        guard sessionGeneration == gen, searchHits == current else { return }
        searchHits = filtered
    }

    public func cancelSearch() { searchTask?.cancel(); searchTask = nil }

    public func scheduleSearch(_ query: String, isOnline: Bool, debounceNanoseconds: UInt64 = 200_000_000) {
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
        let gen = sessionGeneration
        searchQuery = query
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            searchHits = []
            return
        }
        if isOnline {
            let syncGen = await offlineStore.syncMutationGeneration
            guard !Task.isCancelled, sessionGeneration == gen, searchQuery == query else { return }
            do {
                let remoteHits = try await client.search(query: trimmed, limit: 6)
                guard !Task.isCancelled, sessionGeneration == gen, searchQuery == query else { return }
                var filteredHits = remoteHits.filter { Self.supportedSearchKinds.contains($0.kind) }
                    .filter { !$0.isLocalScope }
                if await offlineStore.syncMutationGeneration != syncGen {
                    filteredHits = await offlineStore.filterAvailableSearchHits(filteredHits)
                    guard !Task.isCancelled, sessionGeneration == gen, searchQuery == query else { return }
                }
                searchHits = filteredHits
                return
            } catch is CancellationError {
                return
            } catch let urlError as URLError where urlError.code == .cancelled {
                return
            } catch {
                guard !Task.isCancelled, sessionGeneration == gen, searchQuery == query else { return }
                // Fall back to offline search only when the remote request fails.
            }
        }
        guard !Task.isCancelled, sessionGeneration == gen, searchQuery == query else { return }
        let offlineHits = await offlineStore.searchOffline(query: trimmed, limit: 6)
        guard !Task.isCancelled, sessionGeneration == gen, searchQuery == query else { return }
        searchHits = offlineHits
    }
}
