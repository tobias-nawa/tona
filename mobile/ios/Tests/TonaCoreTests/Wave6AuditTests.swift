// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Wave6AuditTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-wave6-audit-\(UUID().uuidString)", isDirectory: true)
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Wave6MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    override func tearDown() {
        Wave6MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    func testStreamMessageYieldsStartDeltaAndDoneOverURLProtocol() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(
            serverName: "Studio Mac",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=stream-cookie",
            transport: .lan
        )
        let client = TonaHTTPClient(pairedSession: session, urlSession: makeMockSession())

        let ssePayload = [
            "event: start",
            #"data: {"id":"chat-live","title":"Live Stream","created":"2026-12-12T00:00:00Z","updated":"2026-12-12T00:00:00Z"}"#,
            "",
            "event: delta\r",
            #"data: {"text":"Hello ","reasoning":"plan"}"# + "\r",
            "\r",
            "event: delta",
            #"data: {"text":"world","reasoning":""}"#,
            "",
            "event: done",
            #"data: {"id":"msg-1","role":"assistant","content":"Hello world","time":"2026-12-12T00:00:01Z"}"#,
            "",
            "",
        ].joined(separator: "\n")

        Wave6MockURLProtocol.handlerBox.set { request in
            XCTAssertEqual(request.url?.path, "/api/chats/chat-live/messages")
            XCTAssertEqual(request.value(forHTTPHeaderField: "Accept"), "text/event-stream")
            let response = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: 200,
                httpVersion: nil,
                headerFields: ["Content-Type": "text/event-stream"]
            )!
            return (response, Data(ssePayload.utf8))
        }

        var received: [ChatStreamEvent] = []
        for try await event in client.streamMessage(chatID: "chat-live", content: "hi", attachments: []) {
            received.append(event)
        }

        XCTAssertEqual(received.count, 4)
        if case let .start(meta) = received[0] {
            XCTAssertEqual(meta.id, "chat-live")
            XCTAssertEqual(meta.title, "Live Stream")
        } else {
            XCTFail("Expected start event, got \(received[0])")
        }
        XCTAssertEqual(received[1], .delta(text: "Hello ", reasoning: "plan"))
        XCTAssertEqual(received[2], .delta(text: "world", reasoning: ""))
        if case let .done(msg) = received[3] {
            XCTAssertEqual(msg.id, "msg-1")
            XCTAssertEqual(msg.role, "assistant")
            XCTAssertEqual(msg.content, "Hello world")
        } else {
            XCTFail("Expected done event, got \(received[3])")
        }
    }

    func testStreamMessageFlushesTrailingSSEFrameAtEOFWithoutBytesLines() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(
            serverName: "Studio Mac",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=stream-cookie",
            transport: .lan
        )
        let client = TonaHTTPClient(pairedSession: session, urlSession: makeMockSession())
        let tailOnly = "event: delta\ndata: {\"text\":\"tail\",\"reasoning\":\"\"}"

        Wave6MockURLProtocol.handlerBox.set { request in
            let response = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: 200,
                httpVersion: nil,
                headerFields: ["Content-Type": "text/event-stream"]
            )!
            return (response, Data(tailOnly.utf8))
        }
        var tailEvents: [ChatStreamEvent] = []
        for try await event in client.streamMessage(chatID: "chat-live", content: "tail", attachments: []) {
            tailEvents.append(event)
        }
        XCTAssertEqual(tailEvents, [.delta(text: "tail", reasoning: "")])

        // Guard against regressions back to AsyncBytes.lines (which drops blank lines on Darwin).
        let iosRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let sseSource = try String(
            contentsOf: iosRoot.appendingPathComponent("Sources/TonaCore/Networking/TonaHTTPClient+SSE.swift"),
            encoding: .utf8
        )
        XCTAssertFalse(sseSource.contains("bytes.lines"))
        XCTAssertTrue(sseSource.contains("for try await byte in bytes"))
    }

    func testRepeatedOfflineNoteSavesCoalescePreservingOriginalBaseRev() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.seedIfEmpty(
            todos: [],
            notes: [
                CachedNote(
                    path: "ops/plan.md",
                    name: "Plan",
                    text: "Server v7",
                    rev: "hash-v7",
                    syncRev: 7,
                    contentRev: "hash-v7"
                ),
            ],
            documents: [],
            chats: []
        )

        let (_, todoOp) = try await store.createTodoOffline(title: "Keep order")
        let t1 = "2026-12-12T01:00:00.000000000Z"
        let t2 = "2026-12-12T01:05:00.000000000Z"

        let (_, op1) = try await store.saveNoteOffline(
            path: "ops/plan.md",
            name: "Plan",
            text: "Offline draft 1",
            baseRev: "hash-v7",
            syncRev: 7,
            timestamp: t1
        )
        let (page2, op2) = try await store.saveNoteOffline(
            path: "ops/plan.md",
            name: "Plan",
            text: "Offline draft 2",
            baseRev: "changed-rev",
            syncRev: 99,
            timestamp: t2
        )

        let outboxAfterExisting = await store.outbox()
        XCTAssertEqual(outboxAfterExisting.map(\.opID), [todoOp.opID, op2.opID])
        XCTAssertNotEqual(op2.opID, op1.opID)
        XCTAssertEqual(op2.baseRev, 7)
        XCTAssertEqual(op2.payload.contentRev, "hash-v7")
        XCTAssertEqual(op2.payload.rev, "hash-v7")
        XCTAssertEqual(op2.payload.text, "Offline draft 2")
        XCTAssertEqual(op2.clientTS, t2)
        XCTAssertEqual(page2.text, "Offline draft 2")
        XCTAssertEqual(page2.syncRev, 7)

        // Newly created offline note (baseRev 0, empty contentRev) also coalesces into one op.
        let (_, newOp1) = try await store.saveNoteOffline(
            path: "ops/new.md",
            name: "New",
            text: "First offline draft",
            baseRev: "",
            syncRev: nil,
            timestamp: t1
        )
        let (_, newOp2) = try await store.saveNoteOffline(
            path: "ops/new.md",
            name: "New",
            text: "Second offline draft",
            baseRev: "",
            syncRev: nil,
            timestamp: t2
        )
        let finalOutbox = await store.outbox()
        let newNoteOps = finalOutbox.filter { $0.kind == .noteSave && $0.entityID == "ops/new.md" }
        XCTAssertEqual(newNoteOps.count, 1)
        XCTAssertNotEqual(newOp2.opID, newOp1.opID)
        XCTAssertEqual(newOp2.baseRev, 0)
        XCTAssertNil(newOp2.payload.contentRev)
        XCTAssertEqual(newOp2.payload.text, "Second offline draft")
    }

    func testOfflineDemoAndRevocationClearPersistedSessionAndWorkspace() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let paired = PairedSession(
            serverName: "Studio Mac",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=prod-cookie",
            transport: .lan,
            deviceToken: "prod-device-token",
            deviceID: "dev-prod",
            deviceName: "Work iPhone"
        )
        let sessionStore = InMemorySessionStore(initial: paired)
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        _ = try await store.createTodoOffline(title: "Private paired task")
        _ = try await store.queueUpload(filename: "private-tax.pdf", data: Data("PDF".utf8))
        try await store.applyPullDelta(SyncPullResponse(cursor: 42, epoch: "ep-prod"))

        await PairingPolicy.clearSessionAndWorkspace(sessionStore: sessionStore, offlineStore: store)

        XCTAssertNil(sessionStore.load())
        let outboxAfterReset = await store.outbox()
        let uploadsAfterReset = await store.pendingUploads()
        let cursorAfterReset = await store.syncCursor()
        let epochAfterReset = await store.syncEpoch()
        let todosAfterReset = await store.activeTodos()
        XCTAssertTrue(outboxAfterReset.isEmpty)
        XCTAssertTrue(uploadsAfterReset.isEmpty)
        XCTAssertEqual(cursorAfterReset, 0)
        XCTAssertNil(epochAfterReset)
        XCTAssertTrue(todosAfterReset.isEmpty)

        // Demo seeding after reset populates demo data cleanly without leaking paired state.
        let demoNotes = OfflineDemoSeed.makeNotes().map { page, _ in
            CachedNote(path: page.path, name: page.name, text: page.text, rev: page.rev)
        }
        try await store.seedIfEmpty(
            todos: OfflineDemoSeed.makeTodos(),
            notes: demoNotes,
            documents: OfflineDemoSeed.makeDocuments(),
            chats: OfflineDemoSeed.makeChats().map(\.meta)
        )
        let seededTodos = await store.activeTodos()
        XCTAssertFalse(seededTodos.isEmpty)
        XCTAssertFalse(seededTodos.contains { $0.title == "Private paired task" })
    }

    func testRevokedDeviceRefreshClearsPersistedSessionWhileTransient5xxKeepsIt() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let paired = PairedSession(
            serverName: "Studio Mac",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=prod-cookie",
            transport: .lan,
            deviceToken: "prod-device-token",
            deviceID: "dev-prod",
            deviceName: "Work iPhone"
        )
        let liveStore = InMemorySessionStore(initial: paired)
        let client = TonaHTTPClient(pairedSession: paired, urlSession: makeMockSession(), sessionStore: liveStore)

        Wave6MockURLProtocol.handlerBox.set { request in
            let path = request.url?.path ?? ""
            let isAuth = path == "/api/auth"
            let code = isAuth ? 503 : 401
            let body = isAuth ? #"{"error":"unavailable"}"# : #"{"error":"signed_out","message":"Sign in again."}"#
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: code,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(body.utf8))
        }
        _ = try? await client.listModels()
        XCTAssertEqual(liveStore.load()?.deviceToken, "prod-device-token")

        Wave6MockURLProtocol.handlerBox.set { request in
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"bad_token","message":"Revoked."}"#.utf8))
        }
        _ = try? await client.listModels()
        XCTAssertNil(liveStore.load())
        XCTAssertNil(client.currentSession.deviceToken)
        XCTAssertEqual(client.currentSession.cookieHeader, "")

        // Verify AppState and AuthCoordinator wire clearSessionAndWorkspace on demo entry and revocation.
        let iosRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let authSource = try String(
            contentsOf: iosRoot.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"),
            encoding: .utf8
        )
        let appStateSource = try String(
            contentsOf: iosRoot.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(authSource.contains("PairingPolicy.clearSessionAndWorkspace("))
        XCTAssertTrue(appStateSource.contains("await auth.enterOfflineDemo(offlineStore: offlineStore)"))
        XCTAssertTrue(appStateSource.contains("offlineStore: offlineStore"))
    }

    func testDocumentDetailViewGuardsHydratedDocumentAndResetsOnIDChange() throws {
        let iosRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let detailSource = try String(
            contentsOf: iosRoot.appendingPathComponent("Sources/TonaApp/Views/Documents/DocumentDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(detailSource.contains("hydrated.id == document.id"))
        XCTAssertTrue(detailSource.contains("hydratedDocument = nil"))
        XCTAssertTrue(detailSource.contains("previewImage = nil"))
    }
}

private final class Wave6SSEHandlerBox: @unchecked Sendable {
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

private final class Wave6MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Wave6SSEHandlerBox()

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
