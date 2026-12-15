// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1064HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1064-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1064MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1064MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    func testSessionStoreCompareAndSwapProtectsServerBSession() throws {
        let urlA = try XCTUnwrap(URL(string: "http://192.168.1.10:8667"))
        let urlB = try XCTUnwrap(URL(string: "http://192.168.1.20:8667"))
        let sessionA = PairedSession(
            serverName: "Server A",
            baseURL: urlA,
            cookieHeader: "tona_app_8667=cookie-a",
            transport: .lan,
            deviceToken: "tok-a",
            deviceID: "dev-a"
        )
        let sessionB = PairedSession(
            serverName: "Server B",
            baseURL: urlB,
            cookieHeader: "tona_app_8667=cookie-b",
            transport: .lan,
            deviceToken: "tok-b",
            deviceID: "dev-b"
        )
        let store = InMemorySessionStore(initial: sessionB)

        let overwritten = try store.saveIfMatching(
            sessionA.updatingCredentials(cookieHeader: "tona_app_8667=rotated-a", deviceToken: "tok-a2", deviceID: "dev-a"),
            expectedBaseURL: urlA.absoluteString,
            expectedDeviceID: "dev-a"
        )
        XCTAssertFalse(overwritten)
        XCTAssertEqual(store.load()?.serverName, "Server B")
        XCTAssertEqual(store.load()?.deviceToken, "tok-b")

        let clearedWrong = try store.clearIfMatching(baseURL: urlA.absoluteString, deviceID: "dev-a")
        XCTAssertFalse(clearedWrong)
        XCTAssertEqual(store.load()?.serverName, "Server B")

        let updatedB = sessionB.updatingCredentials(cookieHeader: "tona_app_8667=cookie-b2", deviceToken: "tok-b2", deviceID: "dev-b")
        let savedB = try store.saveIfMatching(updatedB, expectedBaseURL: urlB.absoluteString, expectedDeviceID: "dev-b")
        XCTAssertTrue(savedB)
        XCTAssertEqual(store.load()?.deviceToken, "tok-b2")

        let clearedB = try store.clearIfMatching(baseURL: urlB.absoluteString, deviceID: "dev-b")
        XCTAssertTrue(clearedB)
        XCTAssertNil(store.load())
    }

    func testStaleAndDetachedHTTPClientCannotOverwriteOrWipeServerB() async throws {
        let urlA = try XCTUnwrap(URL(string: "http://192.168.1.10:8667"))
        let urlB = try XCTUnwrap(URL(string: "http://192.168.1.20:8667"))
        let sessionA = PairedSession(
            serverName: "Server A",
            baseURL: urlA,
            cookieHeader: "tona_app_8667=old-a",
            transport: .lan,
            deviceToken: "tok-a",
            deviceID: "dev-a"
        )
        let sessionB = PairedSession(
            serverName: "Server B",
            baseURL: urlB,
            cookieHeader: "tona_app_8667=live-b",
            transport: .lan,
            deviceToken: "tok-b",
            deviceID: "dev-b"
        )
        let store = InMemorySessionStore(initial: sessionB)
        let revokedCounter = Audit1064Counter()

        // 1. Stale Server A refresh must not overwrite Server B in sessionStore.
        Audit1064MockURLProtocol.handlerBox.set { request in
            let url = request.url ?? urlA
            if url.path == "/api/auth" {
                let body = #"{"ok":true,"device_id":"dev-a","device_token":"tok-a-rotated"}"#
                let resp = HTTPURLResponse(
                    url: url,
                    statusCode: 200,
                    httpVersion: nil,
                    headerFields: ["Set-Cookie": "tona_app_8667=fresh-a; Path=/"]
                )!
                return (resp, Data(body.utf8))
            }
            let resp = HTTPURLResponse(
                url: url,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"signed_out","message":"Session expired."}"#.utf8))
        }
        let staleRefreshClient = TonaHTTPClient(
            pairedSession: sessionA,
            urlSession: makeMockSession(),
            sessionStore: store,
            onAuthRevoked: { await revokedCounter.increment() }
        )
        _ = try? await staleRefreshClient.listModels()
        XCTAssertEqual(store.load()?.serverName, "Server B")
        XCTAssertEqual(store.load()?.deviceToken, "tok-b")

        // 2. Stale Server A 401 revocation must not clear Server B or fire onAuthRevoked.
        Audit1064MockURLProtocol.handlerBox.set { request in
            let resp = HTTPURLResponse(
                url: request.url ?? urlA,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"bad_token","message":"Revoked."}"#.utf8))
        }
        let staleRevokeClient = TonaHTTPClient(
            pairedSession: sessionA,
            urlSession: makeMockSession(),
            sessionStore: store,
            onAuthRevoked: { await revokedCounter.increment() }
        )
        _ = try? await staleRevokeClient.listModels()
        let revokesAfterStale = await revokedCounter.value()
        XCTAssertEqual(revokesAfterStale, 0)
        XCTAssertEqual(store.load()?.serverName, "Server B")

        // 3. Detached client refuses requests and never touches sessionStore even for its own session.
        let storeA = InMemorySessionStore(initial: sessionA)
        let detachedClient = TonaHTTPClient(
            pairedSession: sessionA,
            urlSession: makeMockSession(),
            sessionStore: storeA,
            onAuthRevoked: { await revokedCounter.increment() }
        )
        detachedClient.detach()
        XCTAssertTrue(detachedClient.isDetached)
        do {
            _ = try await detachedClient.listModels()
            XCTFail("Expected CancellationError on detached client")
        } catch is CancellationError {
            // Expected
        }
        XCTAssertEqual(storeA.load()?.deviceToken, "tok-a")
        let revokesAfterDetach = await revokedCounter.value()
        XCTAssertEqual(revokesAfterDetach, 0)
    }

    func testShareUploadPolicyRevocationRespectsExpectedSessionCAS() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let urlA = try XCTUnwrap(URL(string: "http://192.168.1.10:8667"))
        let urlB = try XCTUnwrap(URL(string: "http://192.168.1.20:8667"))
        let sessionA = PairedSession(serverName: "Server A", baseURL: urlA, cookieHeader: "c=a", transport: .lan, deviceToken: "ta", deviceID: "da")
        let sessionB = PairedSession(serverName: "Server B", baseURL: urlB, cookieHeader: "c=b", transport: .lan, deviceToken: "tb", deviceID: "db")

        let offlineStore = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await offlineStore.seedIfEmpty(
            todos: [TodoItem(id: "t-b", title: "Server B Task")],
            notes: [],
            documents: [],
            chats: []
        )
        let sessionStore = InMemorySessionStore(initial: sessionB)
        let fileURL = dir.appendingPathComponent("share-a.pdf")
        try Data("pdf".utf8).write(to: fileURL)

        let summary = await ShareUploadPolicy.processBatch(
            items: [ShareUploadBatchItem(fileURL: fileURL, filename: "share-a.pdf", mimeType: "application/pdf")],
            unauthorizedMessage: "Revoked",
            baseDirectory: dir,
            offlineStore: offlineStore,
            sessionStore: sessionStore,
            expectedSession: sessionA
        ) { _ in
            throw TonaAPIError(statusCode: 401, code: "bad_token", message: "Revoked")
        }

        XCTAssertTrue(summary.authRevoked)
        XCTAssertEqual(sessionStore.load()?.serverName, "Server B")
        let remainingTodos = await offlineStore.activeTodos()
        XCTAssertEqual(remainingTodos.map(\.id), ["t-b"], "Stale Server A share revocation must not wipe Server B store")
    }

    func testOfflineStoreAndSyncEngineRejectStaleStoreGeneration() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.seedIfEmpty(
            todos: [TodoItem(id: "t-a", title: "Server A")],
            notes: [],
            documents: [],
            chats: []
        )
        let genA = await store.storeGeneration

        // Simulate server switch resetting store before stale Server A writes arrive.
        try await store.reset()
        try await store.seedIfEmpty(
            todos: [TodoItem(id: "t-b", title: "Server B")],
            notes: [],
            documents: [],
            chats: []
        )

        let staleDelta = SyncPullResponse(
            cursor: 99,
            epoch: "epoch-a",
            todos: [TodoItem(id: "t-a-late", title: "Late Server A")]
        )
        try await store.applyPullDelta(staleDelta, expectedStoreGeneration: genA)
        try await store.cacheRemoteSnapshot(
            todos: [TodoItem(id: "t-a-snap", title: "Late Snapshot")],
            expectedStoreGeneration: genA
        )
        try await store.cacheChatDetail(
            ChatDetail(id: "c-a", title: "Late Server A Chat"),
            expectedStoreGeneration: genA
        )
        try await store.cacheNotePage(
            NotePage(path: "a.md", name: "A", text: "Late A", rev: "1"),
            expectedStoreGeneration: genA
        )

        let todos = await store.activeTodos()
        let chats = await store.cachedChats()
        let notes = await store.cachedNoteNodes()
        let cursor = await store.syncCursor()
        XCTAssertEqual(todos.map(\.id), ["t-b"])
        XCTAssertTrue(chats.isEmpty)
        XCTAssertTrue(notes.isEmpty)
        XCTAssertEqual(cursor, 0)
    }

    func testLocalScopePrivacyBoundaryAcrossDocumentsNotesTodosAndChats() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(serverName: "Home", baseURL: baseURL, cookieHeader: "tona_app_8667=ok", transport: .lan)
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let existingDoc = TonaDocument(id: "doc-local", origName: "secret.pdf", title: "Secret", folder: "Private", docDate: "2026-04-01", amount: "1 pp")
        let existingNote = CachedNote(path: "Private/Diary.md", name: "Diary", text: "Old secret", rev: "1", bodyLoaded: true)
        let existingTodo = TodoItem(id: "todo-local", title: "Private task")
        let existingChat = ChatMeta(id: "chat-local", title: "Private chat")
        try await store.seedIfEmpty(
            todos: [existingTodo],
            notes: [existingNote],
            documents: [existingDoc],
            chats: [existingChat]
        )

        // 1. DocumentDetailHydrator must evict and return nil (never ?? remote) for scope=local.
        Audit1064MockURLProtocol.handlerBox.set { request in
            let body = #"{"document":{"id":"doc-local","orig_name":"secret.pdf","title":"Secret","folder":"Private","scope":"local"}}"#
            let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (resp, Data(body.utf8))
        }
        let client = TonaHTTPClient(pairedSession: session, urlSession: makeMockSession())
        let hydrated = await DocumentDetailHydrator.fetchDocument(id: "doc-local", isOnline: true, store: store, client: client)
        XCTAssertNil(hydrated, "Local-scope document must return nil instead of falling back to remote")
        let docAfter = await store.cachedDocument(id: "doc-local")
        XCTAssertNil(docAfter)

        // 2. NotePage decodes scope=local and cacheNotePage evicts cached copy.
        let decoder = TonaJSONCoding.makeDecoder()
        let notePageJSON = Data(#"{"path":"Private/Diary.md","name":"Diary","text":"Secret","rev":"2","scope":"local"}"#.utf8)
        let decodedPage = try decoder.decode(NotePage.self, from: notePageJSON)
        XCTAssertTrue(decodedPage.isLocalScope)
        try await store.cacheNotePage(decodedPage)
        let noteAfter = await store.cachedNotePage(path: "Private/Diary.md")
        XCTAssertNil(noteAfter)

        // 3. Todos and Chats with scope=local are evicted on sync pull and filtered on chat detail.
        let deltaJSON = Data(#"""
        {
          "protocol_version": 1,
          "cursor": 10,
          "epoch": "ep-1",
          "todos": [
            {"id": "todo-local", "title": "Private", "scope": "local"},
            {"id": "todo-shared", "title": "Shared", "scope": "shared"}
          ],
          "notes": [
            {"path": "Private/Note2.md", "name": "Note2", "rev": "1", "scope": "local"}
          ],
          "documents": [
            {"id": "doc-2", "title": "Shared Doc", "orig_name": "ok.pdf", "scope": "shared"}
          ],
          "chats": [
            {"id": "chat-local", "title": "Private chat", "scope": "local"},
            {"id": "chat-shared", "title": "Shared chat", "scope": "shared"}
          ]
        }
        """#.utf8)
        let delta = try decoder.decode(SyncPullResponse.self, from: deltaJSON)
        try await store.applyPullDelta(delta)
        let activeTodos = await store.activeTodos()
        let cachedChats = await store.cachedChats()
        let cachedNotes = await store.cachedNoteNodes()
        XCTAssertEqual(activeTodos.map(\.id), ["todo-shared"])
        XCTAssertEqual(cachedChats.map(\.id), ["chat-shared"])
        XCTAssertTrue(cachedNotes.isEmpty)

        // 4. ChatDetail filters local-scope messages, attachments, and citations.
        let chatDetailJSON = Data(#"""
        {
          "id": "chat-shared",
          "title": "Shared chat",
          "created": "2026-11-01T10:00:00Z",
          "updated": "2026-11-01T10:00:00Z",
          "messages": [
            {"id": "m1", "role": "user", "content": "Private prompt", "scope": "local"},
            {
              "id": "m2",
              "role": "assistant",
              "content": "Public answer",
              "attachments": [
                {"name": "secret.pdf", "kind": "document", "mime": "application/pdf", "scope": "local"},
                {"name": "public.pdf", "kind": "document", "mime": "application/pdf", "scope": "shared"}
              ],
              "citations": [
                {"kind": "document", "id": "doc-local", "title": "Secret", "scope": "local"},
                {"kind": "document", "id": "doc-2", "title": "Public", "scope": "shared"}
              ]
            }
          ]
        }
        """#.utf8)
        let rawDetail = try decoder.decode(ChatDetail.self, from: chatDetailJSON)
        try await store.cacheChatDetail(rawDetail)
        let cachedDetail = await store.cachedChatDetail(id: "chat-shared")
        XCTAssertEqual(cachedDetail?.messages.map(\.id), ["m2"])
        XCTAssertEqual(cachedDetail?.messages.first?.attachments?.map(\.name), ["public.pdf"])
        XCTAssertEqual(cachedDetail?.messages.first?.citations?.map(\.id), ["doc-2"])
    }

    func testAppStateAuthCoordinatorAndShareExtensionHardeningInvariants() throws {
        let root = iosRootURL()
        let authCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"),
            encoding: .utf8
        )
        let verifyRange = try XCTUnwrap(authCoord.range(of: "PairingPolicy.verifyPairing("))
        let beforeCommitRange = try XCTUnwrap(authCoord.range(of: "await beforeCommit()"))
        let resetRange = try XCTUnwrap(authCoord.range(of: "offlineStore.reset()"))
        let saveRange = try XCTUnwrap(authCoord.range(of: "try sessionStore.save(session)"))
        XCTAssertLessThan(verifyRange.lowerBound, beforeCommitRange.lowerBound)
        XCTAssertLessThan(beforeCommitRange.lowerBound, resetRange.lowerBound)
        XCTAssertLessThan(resetRange.lowerBound, saveRange.lowerBound)

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appState.contains("beforeCommit:"))
        XCTAssertTrue(appState.contains("outgoingHTTP.detach(invalidateSession: false)"))
        XCTAssertTrue(appState.contains("chatVM.invalidateSession()"))

        let workspaceVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(workspaceVM.contains("documents.removeAll { $0.id == id }"))
        XCTAssertTrue(workspaceVM.contains("if remote.isLocalScope"))
        XCTAssertTrue(workspaceVM.contains("notePages.removeAll { $0.path == cleanPath }"))

        let shareVC = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/ShareViewController.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(shareVC.contains("expectedSession: session"))
    }
}

private actor Audit1064Counter {
    private var count: Int = 0
    func increment() { count += 1 }
    func value() -> Int { count }
}

private final class Audit1064HandlerBox: @unchecked Sendable {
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

private final class Audit1064MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1064HandlerBox()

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
