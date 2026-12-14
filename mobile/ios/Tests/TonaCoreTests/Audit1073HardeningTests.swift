// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1073HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1073-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1073MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1073MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    func testPrivacyManifestsDeclareRequiredReasonAPIs() throws {
        let root = iosRootURL()
        let manifests = [
            "Sources/TonaApp/PrivacyInfo.xcprivacy",
            "Sources/TonaShareExtension/PrivacyInfo.xcprivacy",
        ]
        for rel in manifests {
            let data = try Data(contentsOf: root.appendingPathComponent(rel))
            let raw = try PropertyListSerialization.propertyList(from: data, format: nil)
            let plist = try XCTUnwrap(raw as? [String: Any], "Invalid plist dictionary in \(rel)")
            let apiTypes = try XCTUnwrap(
                plist["NSPrivacyAccessedAPITypes"] as? [[String: Any]],
                "Missing NSPrivacyAccessedAPITypes in \(rel)"
            )
            let reasonsByType = Dictionary(
                uniqueKeysWithValues: apiTypes.compactMap { entry -> (String, Set<String>)? in
                    guard let kind = entry["NSPrivacyAccessedAPIType"] as? String,
                          let reasons = entry["NSPrivacyAccessedAPITypeReasons"] as? [String] else {
                        return nil
                    }
                    return (kind, Set(reasons))
                }
            )
            let userDefaultsReasons = reasonsByType["NSPrivacyAccessedAPICategoryUserDefaults"] ?? []
            XCTAssertTrue(userDefaultsReasons.contains("CA92.1"), "\(rel) must declare CA92.1")
            XCTAssertTrue(userDefaultsReasons.contains("1C8F.1"), "\(rel) must declare 1C8F.1")
            let timestampReasons = reasonsByType["NSPrivacyAccessedAPICategoryFileTimestamp"] ?? []
            XCTAssertTrue(timestampReasons.contains("C617.1"), "\(rel) must declare C617.1")
        }
    }

    func testShareExtensionFaceIDUsageDescriptionAndLocalization() throws {
        let root = iosRootURL()
        let appData = try Data(contentsOf: root.appendingPathComponent("Sources/TonaApp/Info.plist"))
        let shareData = try Data(contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/Info.plist"))
        let appPlist = try XCTUnwrap(PropertyListSerialization.propertyList(from: appData, format: nil) as? [String: Any])
        let sharePlist = try XCTUnwrap(PropertyListSerialization.propertyList(from: shareData, format: nil) as? [String: Any])
        let appDesc = try XCTUnwrap(appPlist["NSFaceIDUsageDescription"] as? String)
        let shareDesc = try XCTUnwrap(sharePlist["NSFaceIDUsageDescription"] as? String)
        XCTAssertFalse(shareDesc.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        XCTAssertEqual(shareDesc, appDesc)

        for locale in ["en.lproj", "de.lproj"] {
            let stringsURL = root.appendingPathComponent("Sources/TonaShareExtension/Resources/\(locale)/InfoPlist.strings")
            let content = try String(contentsOf: stringsURL, encoding: .utf8)
            XCTAssertTrue(content.contains("\"NSFaceIDUsageDescription\" = \""), "Missing key in \(locale)")
        }
    }

    func testCacheRemoteSnapshotEvictsDeletedAndLocalNotesAndTodos() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.seedIfEmpty(
            todos: [
                TodoItem(id: "t-keep", title: "Keep shared"),
                TodoItem(id: "t-deleted", title: "Deleted on server"),
                TodoItem(id: "t-local", title: "Switched to local"),
            ],
            notes: [
                CachedNote(path: "notes/keep.md", name: "Keep", text: "Full cached body", rev: "5", syncRev: 5),
                CachedNote(path: "notes/deleted.md", name: "Deleted", text: "Gone", rev: "2", syncRev: 2),
                CachedNote(path: "notes/local.md", name: "Local", text: "Private", rev: "3", syncRev: 3),
            ],
            documents: [],
            chats: []
        )
        let (pendingTodo, _) = try await store.createTodoOffline(title: "Pending offline task")
        _ = try await store.saveNoteOffline(
            path: "notes/pending.md",
            name: "Pending",
            text: "Local unsynced draft",
            baseRev: "0",
            syncRev: 0
        )

        try await store.cacheRemoteSnapshot(
            todos: [
                TodoItem(id: "t-keep", title: "Keep shared"),
                TodoItem(id: "t-local", title: "Switched to local", scope: "local"),
            ],
            notes: [
                CachedNote(path: "notes/keep.md", name: "Keep", text: "", rev: "", snippet: "Full cached"),
                CachedNote(path: "notes/local.md", name: "Local", text: "", rev: "", scope: "local"),
            ]
        )

        let activeTodos = await store.activeTodos()
        let todoIDs = Set(activeTodos.map(\.id))
        XCTAssertEqual(todoIDs, Set(["t-keep", pendingTodo.id]))
        let keepNote = await store.cachedNote(path: "notes/keep.md")
        let pendingNote = await store.cachedNote(path: "notes/pending.md")
        let deletedNote = await store.cachedNote(path: "notes/deleted.md")
        let localNote = await store.cachedNote(path: "notes/local.md")
        XCTAssertEqual(keepNote?.text, "Full cached body")
        XCTAssertNotNil(pendingNote)
        XCTAssertNil(deletedNote)
        XCTAssertNil(localNote)

        // Empty authoritative snapshot must evict all non-pending items while preserving outbox items.
        try await store.cacheRemoteSnapshot(todos: [], notes: [])
        let remainingTodos = await store.activeTodos()
        let remainingTodoIDs = Set(remainingTodos.map(\.id))
        XCTAssertEqual(remainingTodoIDs, Set([pendingTodo.id]))
        let remainingNotes = await store.cachedNoteNodes()
        let remainingNotePaths = Set(remainingNotes.map(\.path))
        XCTAssertEqual(remainingNotePaths, Set(["notes/pending.md"]))
    }

    func testOfflineStoreFiltersLocalScopeAndDeletedOnReadsAndSearch() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let sharedDoc = TonaDocument(id: "doc-ok", origName: "ok.pdf", title: "Needle Shared", folder: "Shared", docDate: "2026-04-01", amount: "10.00")
        let localDoc = TonaDocument(id: "doc-local", origName: "l.pdf", title: "Needle Secret", folder: "PrivateOnly", docDate: "2026-04-01", amount: "20.00", scope: "local")
        let deletedDoc = TonaDocument(id: "doc-del", origName: "d.pdf", title: "Needle Deleted", folder: "TrashOnly", docDate: "2026-04-01", amount: "30.00", deleted: true)

        let sharedMsg = ChatMessage(
            id: "m-ok",
            role: "assistant",
            content: "Public summary",
            attachments: [
                ChatAttachment(name: "pub.pdf", kind: "document", mime: "application/pdf", scope: "shared"),
                ChatAttachment(name: "priv.pdf", kind: "document", mime: "application/pdf", scope: "local"),
            ],
            citations: [
                Citation(kind: "document", id: "doc-ok", title: "Pub", scope: "shared"),
                Citation(kind: "document", id: "doc-local", title: "Priv", scope: "local"),
            ]
        )
        let localMsg = ChatMessage(id: "m-priv", role: "user", content: "Needle hidden chat body", scope: "local")
        let sharedChat = ChatMeta(id: "chat-ok", title: "General thread", scope: "shared")
        let localChat = ChatMeta(id: "chat-local", title: "Needle private thread", scope: "local")
        let deletedChat = ChatMeta(id: "chat-del", title: "Needle deleted thread", deleted: true)

        let seededState = OfflineWorkspaceState(
            notes: [
                "n/ok.md": CachedNote(path: "n/ok.md", name: "Needle Note", text: "Shared text", rev: "1"),
                "n/local.md": CachedNote(path: "n/local.md", name: "Needle Secret Note", text: "Private text", rev: "1", scope: "local"),
            ],
            documents: [sharedDoc, localDoc, deletedDoc],
            chats: [sharedChat, localChat, deletedChat],
            chatDetails: [
                "chat-ok": ChatDetail(id: "chat-ok", title: "General thread", messages: [sharedMsg, localMsg]),
                "chat-local": ChatDetail(id: "chat-local", title: "Needle private thread", messages: [sharedMsg], scope: "local"),
                "chat-del": ChatDetail(id: "chat-del", title: "Needle deleted thread", messages: [sharedMsg]),
            ]
        )
        let encoded = try TonaJSONCoding.makeEncoder().encode(seededState)
        try encoded.write(to: dir.appendingPathComponent("workspace-state.json"))

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let docResp = await store.cachedDocuments(folder: nil)
        XCTAssertEqual(docResp.documents.map(\.id), ["doc-ok"])
        XCTAssertEqual(docResp.folders, ["Shared"])

        let localChatDetail = await store.cachedChatDetail(id: "chat-local")
        let deletedChatDetail = await store.cachedChatDetail(id: "chat-del")
        let okChatDetail = await store.cachedChatDetail(id: "chat-ok")
        XCTAssertNil(localChatDetail)
        XCTAssertNil(deletedChatDetail)
        let detail = try XCTUnwrap(okChatDetail)
        XCTAssertEqual(detail.messages.map(\.id), ["m-ok"])
        XCTAssertEqual(detail.messages.first?.attachments?.map(\.name), ["pub.pdf"])
        XCTAssertEqual(detail.messages.first?.citations?.map(\.id), ["doc-ok"])

        let hits = await store.searchOffline(query: "Needle", limit: 10)
        let hitKeys = Set(hits.map { "\($0.kind):\($0.src)" })
        XCTAssertEqual(hitKeys, Set(["note:n/ok.md", "document:doc-ok"]))
    }

    func testRefreshDocumentVerifiesEvenWhenLineItemsCached() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(serverName: "Home", baseURL: baseURL, cookieHeader: "tona_app_8667=ok", transport: .lan)
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let cachedLocal = TonaDocument(
            id: "doc-local",
            origName: "secret.pdf",
            title: "Secret",
            folder: "Tax",
            docDate: "2026-04-01",
            amount: "12.00"
        ).withDetails(
            summary: "Old summary",
            pageCount: 1,
            lineItems: [DocumentLineItem(lineNo: 1, service: "Item", amount: 12.0)]
        )
        let cachedGone = TonaDocument(
            id: "doc-gone",
            origName: "gone.pdf",
            title: "Gone",
            folder: "Tax",
            docDate: "2026-04-01",
            amount: "5.00"
        ).withDetails(
            summary: "Deleted",
            pageCount: 1,
            lineItems: [DocumentLineItem(lineNo: 1, service: "Old", amount: 5.0)]
        )
        try await store.seedIfEmpty(todos: [], notes: [], documents: [cachedLocal, cachedGone], chats: [])

        Audit1073MockURLProtocol.handlerBox.set { request in
            let url = request.url ?? baseURL
            if url.path.hasSuffix("/doc-local") {
                let body = #"{"document":{"id":"doc-local","orig_name":"secret.pdf","title":"Secret","folder":"Tax","scope":"local"}}"#
                return (HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!, Data(body.utf8))
            }
            return (HTTPURLResponse(url: url, statusCode: 404, httpVersion: nil, headerFields: nil)!, Data(#"{"error":"not found"}"#.utf8))
        }
        let client = TonaHTTPClient(pairedSession: session, urlSession: makeMockSession())

        let localResult = await DocumentDetailHydrator.refreshDocument(id: "doc-local", store: store, client: client)
        let localCachedAfter = await store.cachedDocument(id: "doc-local")
        XCTAssertNil(localResult)
        XCTAssertNil(localCachedAfter)

        let goneResult = await DocumentDetailHydrator.refreshDocument(id: "doc-gone", store: store, client: client)
        let goneCachedAfter = await store.cachedDocument(id: "doc-gone")
        XCTAssertNil(goneResult)
        XCTAssertNil(goneCachedAfter)
    }

    func testStreamSanitizerShareRemainingItemsAndCacheDocument() async throws {
        let localMsg = ChatMessage(id: "m1", role: "assistant", content: "Hidden", scope: "local")
        XCTAssertNil(ChatSelectionPolicy.sanitizedStreamMessage(localMsg))

        let mixedMsg = ChatMessage(
            id: "m2",
            role: "assistant",
            content: "Visible",
            attachments: [
                ChatAttachment(name: "keep.pdf", kind: "document", mime: "application/pdf", scope: "shared"),
                ChatAttachment(name: "drop.pdf", kind: "document", mime: "application/pdf", scope: "local"),
            ],
            citations: [
                Citation(kind: "document", id: "d1", title: "Keep", scope: "shared"),
                Citation(kind: "document", id: "d2", title: "Drop", scope: "local"),
            ]
        )
        let sanitized = try XCTUnwrap(ChatSelectionPolicy.sanitizedStreamMessage(mixedMsg))
        XCTAssertEqual(sanitized.attachments?.map(\.name), ["keep.pdf"])
        XCTAssertEqual(sanitized.citations?.map(\.id), ["d1"])

        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let fileA = dir.appendingPathComponent("ok.pdf")
        let fileB = dir.appendingPathComponent("bad.bin")
        try Data("ok".utf8).write(to: fileA)
        try Data("bad".utf8).write(to: fileB)
        let batch = [
            ShareUploadBatchItem(fileURL: fileA, filename: "ok.pdf", mimeType: "application/pdf"),
            ShareUploadBatchItem(fileURL: fileB, filename: "bad.bin", mimeType: "application/octet-stream"),
        ]
        let summary = await ShareUploadPolicy.processBatch(
            items: batch,
            unauthorizedMessage: "Revoked",
            baseDirectory: dir
        ) { item in
            if item.filename == "bad.bin" {
                throw TonaAPIError(statusCode: 415, code: "unsupported_media_type", message: "Unsupported")
            }
            return TonaDocument(id: "d-up", origName: item.filename, title: "OK", folder: "Inbox", docDate: "2026-04-01", amount: "1.00")
        }
        XCTAssertEqual(summary.uploadedCount, 1)
        XCTAssertEqual(summary.lastError, "Unsupported")
        XCTAssertTrue(ShareUploadPolicy.remainingItems(batch, fileURL: \.fileURL).isEmpty)

        // Demo-mode single-document cache must not wipe other folders.
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.seedIfEmpty(
            todos: [],
            notes: [],
            documents: [
                TonaDocument(id: "d-tax", origName: "t.pdf", title: "Tax", folder: "Tax", docDate: "2026-04-01", amount: "10.00"),
                TonaDocument(id: "d-med", origName: "m.pdf", title: "Med", folder: "Medical", docDate: "2026-04-01", amount: "20.00"),
            ],
            chats: []
        )
        let storeGen = await store.storeGeneration
        let scanned = TonaDocument(id: "d-scan", origName: "scan.pdf", title: "Scan", folder: "Tax", docDate: "2026-04-02", amount: "30.00")
        try await store.cacheDocument(scanned, expectedStoreGeneration: storeGen)
        let allDocs = await store.cachedDocuments(folder: nil)
        XCTAssertEqual(Set(allDocs.documents.map(\.id)), Set(["d-tax", "d-med", "d-scan"]))
        XCTAssertEqual(allDocs.folders, ["Medical", "Tax"])
    }

    func testTonaAppAndShareExtensionWiringInvariants() throws {
        let root = iosRootURL()

        let todosView = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Todos/TodosView.swift"), encoding: .utf8)
        let notesSearch = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NotesSearchView.swift"), encoding: .utf8)
        XCTAssertTrue(todosView.contains("await appState.syncNow()"))
        XCTAssertTrue(notesSearch.contains("await appState.syncNow()"))

        let noteDetail = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NoteDetailView.swift"), encoding: .utf8)
        XCTAssertFalse(noteDetail.contains("async let fetchedVersions"))
        let fetchPageIdx = try XCTUnwrap(noteDetail.range(of: "let loadedPage = await workspaceVM.fetchNotePage("))
        let versionsIdx = try XCTUnwrap(noteDetail.range(of: "await refreshVersions(isOnline: online", range: fetchPageIdx.upperBound..<noteDetail.endIndex))
        XCTAssertLessThan(fetchPageIdx.lowerBound, versionsIdx.lowerBound)
        XCTAssertTrue(noteDetail.contains("clearUnavailableNote()"))

        let docDetail = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Documents/DocumentDetailView.swift"), encoding: .utf8)
        XCTAssertTrue(docDetail.contains("forceRemote: true"))
        XCTAssertTrue(docDetail.contains("guard !Task.isCancelled, !isUnavailable else { return }"))
        XCTAssertTrue(docDetail.contains("guard !isUnavailable else { return }"))

        let chatVM = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"), encoding: .utf8)
        XCTAssertTrue(chatVM.contains("if meta.isLocalScope"))
        XCTAssertTrue(chatVM.contains("ChatSelectionPolicy.sanitizedStreamMessage(message)"))

        let attachSheet = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Chat/AttachSheetView.swift"), encoding: .utf8)
        XCTAssertTrue(attachSheet.contains("@State private var photoLoadTask: Task<Void, Never>?"))
        XCTAssertTrue(attachSheet.contains(".onDisappear"))
        XCTAssertTrue(attachSheet.contains(".onChange(of: appState.showOnboarding)"))
        XCTAssertTrue(attachSheet.contains("guard !Task.isCancelled, !appState.showOnboarding else { return }"))

        let chatView = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Chat/ChatView.swift"), encoding: .utf8)
        XCTAssertTrue(chatView.contains("expectedSessionGeneration: UInt64\n    )"))
        XCTAssertFalse(chatView.contains("expectedSessionGeneration: UInt64? = nil"))

        let rootShell = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/RootShellView.swift"), encoding: .utf8)
        XCTAssertTrue(rootShell.contains(".task(id: scenePhase)"))
        XCTAssertTrue(rootShell.contains("guard scenePhase == .active && appState.lockManager.isLocked else { return }"))

        let lockMgr = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Services/BiometricLockManager.swift"), encoding: .utf8)
        XCTAssertTrue(lockMgr.contains("var isAuthenticating: Bool = false"))
        XCTAssertTrue(lockMgr.contains("guard isLocked, !isAuthenticating else { return false }"))

        let shareVC = try String(contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/ShareViewController.swift"), encoding: .utf8)
        XCTAssertTrue(shareVC.contains("ShareUploadPolicy.remainingItems(attachments"))
        XCTAssertTrue(shareVC.contains("hasAttemptedUpload && attachments.isEmpty"))

        let workspaceVM = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"), encoding: .utf8)
        XCTAssertTrue(workspaceVM.contains("offlineStore.cacheDocument(doc, expectedStoreGeneration: storeGen)"))

        let onboarding = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Onboarding/OnboardingView.swift"), encoding: .utf8)
        let tryDemoRange = try XCTUnwrap(onboarding.range(of: "onboarding.tryDemo"))
        let tryDemoIdRange = try XCTUnwrap(onboarding.range(of: "onboarding.tryDemoButton", range: tryDemoRange.upperBound..<onboarding.endIndex))
        XCTAssertTrue(onboarding[tryDemoRange.lowerBound..<tryDemoIdRange.upperBound].contains(".disabled(appState.isPairing)"))

        let appState = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"), encoding: .utf8)
        XCTAssertTrue(appState.contains("private var sessionTransitionToken: UInt64 = 0"))
        XCTAssertTrue(appState.contains("guard sessionTransitionToken == token else { return }"))
        XCTAssertTrue(appState.contains("guard !isPairing else { return }"))

        let authCoord = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"), encoding: .utf8)
        XCTAssertTrue(authCoord.contains("shouldCommit: (@MainActor () -> Bool)? = nil"))
    }
}

private final class Audit1073HandlerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var handler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?

    func set(_ newHandler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?) {
        lock.lock()
        handler = newHandler
        lock.unlock()
    }

    func get() -> (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))? {
        lock.lock()
        defer { lock.unlock() }
        return handler
    }
}

private final class Audit1073MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1073HandlerBox()

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let handler = Self.handlerBox.get() else {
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
