// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1270HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1270-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1270MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1270MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    // MARK: - 1. Deep-link pairing alert confirmation race

    func testDeepLinkPairingConfirmSurvivesSynchronousAlertDismissalRace() async throws {
        let token = String(repeating: "a4", count: 8)
        let rawURL = "tona://pair?url=http%3A%2F%2F192.168.1.50%3A8667%2F%23token%3D\(token)"
        let staged = try PairingPolicy.stageDeepLink(rawURL, isLocked: false, existingSession: nil)

        // Simulate SwiftUI alert dismissal: isPresented.set(false) clears the slot synchronously
        // BEFORE the confirm button's async Task executes with the captured request.
        var slot = PendingPairingSlot()
        slot.stage(staged)
        XCTAssertEqual(slot.pending, staged)
        slot.cancel()
        XCTAssertNil(slot.pending)

        let confirmed = try XCTUnwrap(slot.confirm(captured: staged))
        XCTAssertEqual(confirmed, staged)

        let pairHits = Audit1270Counter()
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        Audit1270MockURLProtocol.handlerBox.set { request in
            if request.url?.path == "/api/pair/exchange" {
                pairHits.increment()
                return (
                    HTTPURLResponse(
                        url: request.url ?? baseURL, statusCode: 200, httpVersion: nil,
                        headerFields: ["Content-Type": "application/json"]
                    )!,
                    Data(#"{"ok":true,"device_id":"dev-1270","device_token":"tona_dev_1270"}"#.utf8)
                )
            }
            return (HTTPURLResponse(url: request.url ?? baseURL, statusCode: 404, httpVersion: nil, headerFields: nil)!, Data())
        }

        let paired = try await PairingPolicy.verifyPairing(rawURL: confirmed.rawURL, urlSession: makeMockSession())
        XCTAssertEqual(pairHits.value(), 1)
        XCTAssertEqual(paired.deviceID, "dev-1270")
        XCTAssertEqual(paired.deviceToken, "tona_dev_1270")

        // Confirming an earlier captured request must not clobber a newer staged request.
        let newerRaw = "http://192.168.1.60:8667/#token=\(String(repeating: "b5", count: 8))"
        let newer = try PairingPolicy.stageDeepLink(newerRaw, isLocked: false, existingSession: paired)
        slot.stage(newer)
        XCTAssertEqual(slot.confirm(captured: staged), staged)
        XCTAssertEqual(slot.pending, newer)

        // Cancelling without passing a captured request yields nil on zero-arg confirm.
        slot.cancel()
        XCTAssertNil(slot.confirm())
    }

    func testDeepLinkPairingAlertAndCoordinatorWiringInvariants() throws {
        let root = iosRootURL()
        let rootShell = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/RootShellView.swift"),
            encoding: .utf8
        )
        let alertStart = try XCTUnwrap(rootShell.range(of: "presenting: appState.pendingPairingRequest"))
        let msgStart = try XCTUnwrap(rootShell.range(of: "} message: { request in", range: alertStart.upperBound..<rootShell.endIndex))
        let alertActions = String(rootShell[alertStart.lowerBound..<msgStart.lowerBound])
        XCTAssertTrue(alertActions.contains(") { request in"))
        XCTAssertFalse(alertActions.contains(") { _ in"))
        XCTAssertTrue(alertActions.contains("Task { await appState.confirmPendingPairing(request) }"))

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appState.contains("public func confirmPendingPairing() async"))
        XCTAssertTrue(appState.contains("public func confirmPendingPairing(_ request: PendingPairingRequest) async"))
        XCTAssertTrue(appState.contains("auth.confirmPendingPairingRequest(request)"))

        let authCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(authCoord.contains("public func confirmPendingPairingRequest(_ captured: PendingPairingRequest? = nil)"))
        XCTAssertTrue(authCoord.contains("PendingPairingSlot("))
    }

    // MARK: - 2. Evicting open chat and document views on background delta sync

    func testBackgroundSyncDeltaEvictsActiveChatOnlyWhenRemovedAndNotStreaming() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let keepChat = ChatDetail(id: "chat-keep", title: "Shared Chat")
        let localChat = ChatDetail(id: "chat-local", title: "Moved Local")
        let deletedChat = ChatDetail(id: "chat-del", title: "Deleted Chat")
        let widget = CanvasWidget(id: "w-1", type: "text", title: "Note", content: CanvasContent(text: "hi"))
        try await store.seedIfEmpty(
            todos: [], notes: [], documents: [],
            chats: [keepChat.meta, localChat.meta, deletedChat.meta],
            chatDetails: [keepChat, localChat, deletedChat],
            widgets: ["chat-local": [widget], "chat-del": [widget]]
        )

        let delta = SyncPullResponse(
            cursor: 10,
            chats: [
                ChatMeta(id: "chat-local", title: "Moved Local", scope: "local"),
                ChatMeta(id: "chat-del", title: "Deleted Chat", deleted: true),
            ]
        )
        try await store.applyPullDelta(delta)

        let cachedChats = await store.cachedChats()
        XCTAssertEqual(cachedChats.map(\.id), ["chat-keep"])
        let localDetail = await store.cachedChatDetail(id: "chat-local")
        let delDetail = await store.cachedChatDetail(id: "chat-del")
        let keepDetail = await store.cachedChatDetail(id: "chat-keep")
        XCTAssertNil(localDetail)
        XCTAssertNil(delDetail)
        XCTAssertNotNil(keepDetail)

        XCTAssertTrue(ChatSelectionPolicy.shouldEvictActiveChatAfterSync(
            activeChatID: "chat-local", cachedChats: cachedChats, hasCachedDetail: localDetail != nil, isStreaming: false
        ))
        XCTAssertTrue(ChatSelectionPolicy.shouldEvictActiveChatAfterSync(
            activeChatID: "chat-del", cachedChats: cachedChats, hasCachedDetail: delDetail != nil, isStreaming: false
        ))
        XCTAssertFalse(ChatSelectionPolicy.shouldEvictActiveChatAfterSync(
            activeChatID: "chat-local", cachedChats: cachedChats, hasCachedDetail: false, isStreaming: true
        ))
        XCTAssertFalse(ChatSelectionPolicy.shouldEvictActiveChatAfterSync(
            activeChatID: "chat-keep", cachedChats: cachedChats, hasCachedDetail: keepDetail != nil, isStreaming: false
        ))
        XCTAssertFalse(ChatSelectionPolicy.shouldEvictActiveChatAfterSync(
            activeChatID: "chat-local", cachedChats: cachedChats, hasCachedDetail: true, isStreaming: false
        ))
        XCTAssertFalse(ChatSelectionPolicy.shouldEvictActiveChatAfterSync(
            activeChatID: nil, cachedChats: cachedChats, hasCachedDetail: false, isStreaming: false
        ))
    }

    func testBackgroundSyncEvictionPrunesDocumentsAndStaleSearchHits() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let keepDoc = TonaDocument(id: "doc-keep", origName: "a.pdf", title: "Keep", folder: "Taxes", docDate: "2026-01-02", amount: "10")
        let localDoc = TonaDocument(id: "doc-local", origName: "b.pdf", title: "Private", folder: "Taxes", docDate: "2026-01-03", amount: "20")
        let delDoc = TonaDocument(id: "doc-del", origName: "c.pdf", title: "Gone", folder: "Taxes", docDate: "2026-01-04", amount: "30")
        let keepNote = CachedNote(path: "notes/keep.md", name: "Keep", text: "ok")
        let localNote = CachedNote(path: "notes/local.md", name: "Local", text: "secret")
        let delNote = CachedNote(path: "notes/del.md", name: "Del", text: "old")
        let keepChat = ChatMeta(id: "chat-keep", title: "Shared")
        let localChat = ChatMeta(id: "chat-local", title: "Secret")

        try await store.seedIfEmpty(
            todos: [],
            notes: [keepNote, localNote, delNote],
            documents: [keepDoc, localDoc, delDoc],
            chats: [keepChat, localChat]
        )

        let delta = SyncPullResponse(
            cursor: 25,
            notes: [
                CachedNote(path: "notes/local.md", name: "Local", text: "", scope: "local"),
                CachedNote(path: "notes/del.md", name: "Del", text: "", deletedAt: Date()),
            ],
            documents: [
                TonaDocument(id: "doc-local", origName: "b.pdf", title: "Private", folder: "Taxes", docDate: "2026-01-03", amount: "20", scope: "local"),
                TonaDocument(id: "doc-del", origName: "c.pdf", title: "Gone", folder: "Taxes", docDate: "2026-01-04", amount: "30", deleted: true),
            ],
            chats: [
                ChatMeta(id: "chat-local", title: "Secret", scope: "local"),
            ]
        )
        try await store.applyPullDelta(delta)

        let cachedKeepDoc = await store.cachedDocument(id: "doc-keep")
        let cachedLocalDoc = await store.cachedDocument(id: "doc-local")
        let cachedDelDoc = await store.cachedDocument(id: "doc-del")
        XCTAssertNotNil(cachedKeepDoc)
        XCTAssertNil(cachedLocalDoc)
        XCTAssertNil(cachedDelDoc)

        let hits = [
            SearchHit(kind: "note", src: "notes/keep.md#L12", title: "Keep"),
            SearchHit(kind: "note", src: "notes/local.md#L4", title: "Local"),
            SearchHit(kind: "note", src: "notes/del.md", title: "Del"),
            SearchHit(kind: "document", src: "doc-keep", title: "Keep Doc"),
            SearchHit(kind: "document", src: "doc-local", title: "Local Doc"),
            SearchHit(kind: "document", src: "doc-del", title: "Deleted Doc"),
            SearchHit(kind: "chat", src: "chat-keep", title: "Keep Chat"),
            SearchHit(kind: "chat", src: "chat-local", title: "Local Chat"),
        ]
        let remaining = await store.filterAvailableSearchHits(hits)
        XCTAssertEqual(remaining.map(\.src), ["notes/keep.md#L12", "doc-keep", "chat-keep"])

        XCTAssertTrue(hits[0].matches(kind: "note", src: "notes/keep.md"))
        XCTAssertFalse(hits[0].matches(kind: "document", src: "notes/keep.md"))
        XCTAssertTrue(hits[3].matches(kind: "document", src: "doc-keep"))
        XCTAssertFalse(hits[3].matches(kind: "chat", src: "doc-keep"))
    }

    func testChatDocumentAndSearchHitEvictionWiringInvariants() throws {
        let root = iosRootURL()

        let chatVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"),
            encoding: .utf8
        )
        let reloadStart = try XCTUnwrap(chatVM.range(of: "public func reloadCachedChatList() async"))
        let applyModelsStart = try XCTUnwrap(chatVM.range(of: "private func applyModels(", range: reloadStart.upperBound..<chatVM.endIndex))
        let reloadSlice = String(chatVM[reloadStart.lowerBound..<applyModelsStart.lowerBound])
        XCTAssertTrue(reloadSlice.contains("offlineStore.cachedChatDetail(id: activeID)"))
        XCTAssertTrue(reloadSlice.contains("ChatSelectionPolicy.shouldEvictActiveChatAfterSync("))
        XCTAssertTrue(reloadSlice.contains("clearEvictedActiveChat()"))
        XCTAssertTrue(reloadSlice.contains("onChatEvicted?(activeID)"))
        XCTAssertTrue(chatVM.contains("isCanvasOpen = false"))

        let docDetail = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Documents/DocumentDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(docDetail.contains(".onChange(of: appState.syncSnapshot.lastSyncDate)"))
        XCTAssertTrue(docDetail.contains("await appState.offlineStore.cachedDocument(id: requestedID)"))
        XCTAssertTrue(docDetail.contains("guard !appState.isDemoMode, !appState.isUITesting, !isUnavailable else { return }"))
        XCTAssertTrue(docDetail.contains("evictUnavailableDocument()"))
        XCTAssertTrue(docDetail.contains("showZoomViewer = false"))
        XCTAssertTrue(docDetail.contains("dismiss()"))

        let workspaceVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        _ = workspaceVM
        let workspaceSearch = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel+Search.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(workspaceSearch.contains("public func removeSearchHit(kind: String, src: String)"))
        XCTAssertTrue(workspaceSearch.contains("public func pruneUnavailableSearchHits() async"))
        XCTAssertTrue(workspaceSearch.contains("offlineStore.filterAvailableSearchHits("))

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appState.contains("chatVM.setOnChatEvicted"))
    }

    // MARK: - 3. SSE Content-Type validation against captive portals

    func testSSEStreamRejectsNonEventStreamContentTypeOnHTTP200() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let validHeaders = ["text/event-stream", "text/event-stream; charset=utf-8", "TEXT/EVENT-STREAM; charset=UTF-8"]
        for header in validHeaders {
            let resp = HTTPURLResponse(url: baseURL, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": header])!
            XCTAssertTrue(TonaAPIError.isEventStreamContentType(in: resp), "Expected valid SSE Content-Type for \(header)")
        }

        let invalidHeaders: [String?] = [nil, "text/html", "text/html; charset=utf-8", "application/json", "text/plain", "text/event-stream-evil"]
        for header in invalidHeaders {
            let fields: [String: String]? = header.map { ["Content-Type": $0] }
            let resp = HTTPURLResponse(url: baseURL, statusCode: 200, httpVersion: nil, headerFields: fields)!
            XCTAssertFalse(TonaAPIError.isEventStreamContentType(in: resp), "Expected invalid SSE Content-Type for \(String(describing: header))")
        }

        let session = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=ok", transport: .lan
        )
        let client = TonaHTTPClient(pairedSession: session, urlSession: makeMockSession())

        // Captive portal HTTP 200 text/html must fail loudly instead of returning an empty reply.
        for badHeaders in [["Content-Type": "text/html; charset=utf-8"], [:] as [String: String]] {
            Audit1270MockURLProtocol.handlerBox.set { request in
                (
                    HTTPURLResponse(url: request.url ?? baseURL, statusCode: 200, httpVersion: nil, headerFields: badHeaders)!,
                    Data("<html><body>Sign in to Wi-Fi</body></html>".utf8)
                )
            }
            do {
                for try await _ in client.streamMessage(chatID: "chat-portal", content: "hi", attachments: []) {
                    XCTFail("Expected non-SSE HTTP 200 response to throw")
                }
                XCTFail("Expected non-SSE HTTP 200 response to throw")
            } catch let apiError as TonaAPIError {
                XCTAssertEqual(apiError.statusCode, 200)
                XCTAssertEqual(apiError.code, "invalid_stream")
            }
        }

        // Valid text/event-stream; charset=utf-8 streams events normally.
        Audit1270MockURLProtocol.handlerBox.set { request in
            (
                HTTPURLResponse(
                    url: request.url ?? baseURL, statusCode: 200, httpVersion: nil,
                    headerFields: ["Content-Type": "text/event-stream; charset=utf-8"]
                )!,
                Data("event: delta\ndata: {\"text\":\"hello\",\"reasoning\":\"\"}\n\n".utf8)
            )
        }
        var received: [ChatStreamEvent] = []
        for try await event in client.streamMessage(chatID: "chat-ok", content: "hi", attachments: []) {
            received.append(event)
        }
        XCTAssertEqual(received, [.delta(text: "hello", reasoning: "")])

        let sseSource = try String(
            contentsOf: iosRootURL().appendingPathComponent("Sources/TonaCore/Networking/TonaHTTPClient+SSE.swift"),
            encoding: .utf8
        )
        XCTAssertGreaterThanOrEqual(
            sseSource.components(separatedBy: "Self.ensureEventStreamContentType(http: http)").count - 1,
            2
        )
    }
}

private final class Audit1270Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count: Int = 0
    func increment() { lock.lock(); count += 1; lock.unlock() }
    func value() -> Int { lock.lock(); defer { lock.unlock() }; return count }
}

private final class Audit1270HandlerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var handler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?
    func set(_ newHandler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?) {
        lock.lock(); handler = newHandler; lock.unlock()
    }
    func get() -> (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))? {
        lock.lock(); defer { lock.unlock() }; return handler
    }
}

private final class Audit1270MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1270HandlerBox()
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
