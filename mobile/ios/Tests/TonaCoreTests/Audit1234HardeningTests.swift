// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1234HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1234-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1234MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1234MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    // MARK: - 1. SSE 401 retry auth header replacement

    func testSSE401RetryStripsStaleCookieWhenRefreshedSessionIsTokenOnly() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let initialSession = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=stale-cookie",
            transport: .lan, deviceToken: "tona_dev_v1", deviceID: "dev-1234"
        )
        let tokenOnlySession = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "",
            transport: .lan, deviceToken: "tona_dev_v2", deviceID: "dev-1234"
        )
        let client = TonaHTTPClient(
            pairedSession: initialSession, urlSession: makeMockSession(),
            sessionStore: InMemorySessionStore(initial: tokenOnlySession)
        )

        let attempts = Audit1234Counter()
        let capturedHeaders = Audit1234HeaderLog()
        Audit1234MockURLProtocol.handlerBox.set { request in
            let attempt = attempts.incrementAndGet()
            capturedHeaders.append(
                authorization: request.value(forHTTPHeaderField: "Authorization"),
                cookie: request.value(forHTTPHeaderField: "Cookie")
            )
            if attempt == 1 {
                return (
                    HTTPURLResponse(
                        url: request.url ?? baseURL, statusCode: 401, httpVersion: nil,
                        headerFields: ["Content-Type": "application/json"]
                    )!,
                    Data(#"{"error":"signed_out"}"#.utf8)
                )
            }
            let payload = "event: delta\ndata: {\"text\":\"token-retry-ok\",\"reasoning\":\"\"}\n\n"
            return (
                HTTPURLResponse(
                    url: request.url ?? baseURL, statusCode: 200, httpVersion: nil,
                    headerFields: ["Content-Type": "text/event-stream"]
                )!,
                Data(payload.utf8)
            )
        }

        var events: [ChatStreamEvent] = []
        for try await event in client.streamMessage(chatID: "chat-sse-a", content: "hi", attachments: []) {
            events.append(event)
        }

        XCTAssertEqual(events, [.delta(text: "token-retry-ok", reasoning: "")])
        let headers = capturedHeaders.snapshot()
        XCTAssertEqual(headers.count, 2)
        XCTAssertEqual(headers[0].authorization, "Bearer tona_dev_v1")
        XCTAssertEqual(headers[0].cookie, "tona_app_8667=stale-cookie")
        XCTAssertEqual(headers[1].authorization, "Bearer tona_dev_v2")
        XCTAssertNil(headers[1].cookie, "Token-only refreshed session must strip stale Cookie header on SSE retry")
    }

    func testSSE401RetryStripsStaleAuthorizationWhenRefreshedSessionIsCookieOnly() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let initialSession = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=stale-cookie",
            transport: .lan, deviceToken: "tona_dev_v1", deviceID: "dev-1234"
        )
        let cookieOnlySession = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=fresh-cookie",
            transport: .lan, deviceToken: nil, deviceID: "dev-1234"
        )
        let client = TonaHTTPClient(
            pairedSession: initialSession, urlSession: makeMockSession(),
            sessionStore: InMemorySessionStore(initial: cookieOnlySession)
        )

        let attempts = Audit1234Counter()
        let capturedHeaders = Audit1234HeaderLog()
        Audit1234MockURLProtocol.handlerBox.set { request in
            let attempt = attempts.incrementAndGet()
            capturedHeaders.append(
                authorization: request.value(forHTTPHeaderField: "Authorization"),
                cookie: request.value(forHTTPHeaderField: "Cookie")
            )
            if attempt == 1 {
                return (
                    HTTPURLResponse(
                        url: request.url ?? baseURL, statusCode: 401, httpVersion: nil,
                        headerFields: ["Content-Type": "application/json"]
                    )!,
                    Data(#"{"error":"signed_out"}"#.utf8)
                )
            }
            let payload = "event: delta\ndata: {\"text\":\"cookie-retry-ok\",\"reasoning\":\"\"}\n\n"
            return (
                HTTPURLResponse(
                    url: request.url ?? baseURL, statusCode: 200, httpVersion: nil,
                    headerFields: ["Content-Type": "text/event-stream"]
                )!,
                Data(payload.utf8)
            )
        }

        var events: [ChatStreamEvent] = []
        for try await event in client.streamMessage(chatID: "chat-sse-b", content: "hi", attachments: []) {
            events.append(event)
        }

        XCTAssertEqual(events, [.delta(text: "cookie-retry-ok", reasoning: "")])
        let headers = capturedHeaders.snapshot()
        XCTAssertEqual(headers.count, 2)
        XCTAssertEqual(headers[0].authorization, "Bearer tona_dev_v1")
        XCTAssertEqual(headers[0].cookie, "tona_app_8667=stale-cookie")
        XCTAssertNil(headers[1].authorization, "Cookie-only refreshed session must strip stale Authorization header on SSE retry")
        XCTAssertEqual(headers[1].cookie, "tona_app_8667=fresh-cookie")

        var directReq = URLRequest(url: baseURL)
        directReq.setValue("Bearer old-token", forHTTPHeaderField: "Authorization")
        directReq.setValue("tona_app_8667=old-cookie", forHTTPHeaderField: "Cookie")
        client.replaceAuthHeaders(on: &directReq, with: cookieOnlySession)
        XCTAssertNil(directReq.value(forHTTPHeaderField: "Authorization"))
        XCTAssertEqual(directReq.value(forHTTPHeaderField: "Cookie"), "tona_app_8667=fresh-cookie")

        let sseSource = try String(
            contentsOf: iosRootURL().appendingPathComponent("Sources/TonaCore/Networking/TonaHTTPClient+SSE.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(sseSource.contains("replaceAuthHeaders(on: &retried, with: refreshed)"))
        XCTAssertFalse(sseSource.contains("applyAuthHeaders(to: &retried, session: refreshed)"))
    }

    // MARK: - 2. Bounded SSE error byte collection

    func testCollectErrorBytesStopsImmediatelyAtLimitWithoutDrainingTrailingBytes() async throws {
        // Zero and negative limits must return immediately without pulling any bytes.
        let zeroCounter = Audit1234Counter()
        let zeroStream = Audit1234CountingByteStream(totalBytes: 128, failAtIndex: 0, counter: zeroCounter)
        let zeroData = try await TonaHTTPClient.collectBoundedBytes(from: zeroStream, limit: 0)
        XCTAssertTrue(zeroData.isEmpty)
        XCTAssertEqual(zeroCounter.value(), 0)

        let negCounter = Audit1234Counter()
        let negStream = Audit1234CountingByteStream(totalBytes: 128, failAtIndex: 0, counter: negCounter)
        let negData = try await TonaHTTPClient.collectBoundedBytes(from: negStream, limit: -1)
        XCTAssertTrue(negData.isEmpty)
        XCTAssertEqual(negCounter.value(), 0)

        // Positive limit must break on the limit-th byte without requesting byte limit + 1.
        let cappedCounter = Audit1234Counter()
        let cappedStream = Audit1234CountingByteStream(totalBytes: 100_000, failAtIndex: 16, counter: cappedCounter)
        let cappedData = try await TonaHTTPClient.collectBoundedBytes(from: cappedStream, limit: 16)
        XCTAssertEqual(cappedData.count, 16)
        XCTAssertEqual(String(decoding: cappedData, as: UTF8.self), "ABCDEFGHIJKLMNOP")
        XCTAssertEqual(cappedCounter.value(), 16)

        // Shorter stream completes normally below limit.
        let shortCounter = Audit1234Counter()
        let shortStream = Audit1234CountingByteStream(totalBytes: 5, failAtIndex: nil, counter: shortCounter)
        let shortData = try await TonaHTTPClient.collectBoundedBytes(from: shortStream, limit: 65_536)
        XCTAssertEqual(String(decoding: shortData, as: UTF8.self), "ABCDE")
        XCTAssertEqual(shortCounter.value(), 5)

        #if canImport(Darwin)
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=ok", transport: .lan
        )
        let client = TonaHTTPClient(pairedSession: session, urlSession: makeMockSession())
        var oversizedBody = Data(repeating: 0x41, count: 65_536)
        oversizedBody.append(Data(repeating: 0x42, count: 4096))
        let payload = oversizedBody
        Audit1234MockURLProtocol.handlerBox.set { request in
            (
                HTTPURLResponse(
                    url: request.url ?? baseURL, statusCode: 500, httpVersion: nil,
                    headerFields: ["Content-Type": "text/plain"]
                )!,
                payload
            )
        }
        do {
            for try await _ in client.streamMessage(chatID: "chat-err", content: "hi", attachments: []) {
                XCTFail("Expected HTTP 500 stream to throw")
            }
            XCTFail("Expected HTTP 500 stream to throw")
        } catch let apiError as TonaAPIError {
            XCTAssertEqual(apiError.statusCode, 500)
            XCTAssertEqual(apiError.message.count, 65_536)
            XCTAssertFalse(apiError.message.contains("B"))
        }
        #endif
    }

    // MARK: - 3. Switch Server Keychain save failure rollback

    func testFailedKeychainSaveAfterBeforeCommitRollsBackDetachedClient() async throws {
        XCTAssertTrue(PairingPolicy.shouldRollbackFailedPairingCommit(didRunBeforeCommit: true, isCurrentTransition: true))
        XCTAssertFalse(PairingPolicy.shouldRollbackFailedPairingCommit(didRunBeforeCommit: false, isCurrentTransition: true))
        XCTAssertFalse(PairingPolicy.shouldRollbackFailedPairingCommit(didRunBeforeCommit: true, isCurrentTransition: false))
        XCTAssertFalse(PairingPolicy.shouldRollbackFailedPairingCommit(didRunBeforeCommit: false, isCurrentTransition: false))

        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let oldBaseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let newBaseURL = try XCTUnwrap(URL(string: "http://192.168.1.60:8667"))
        let oldSession = PairedSession(
            serverName: "Old Host", baseURL: oldBaseURL, cookieHeader: "tona_app_8667=old",
            transport: .lan, deviceToken: "tona_dev_old", deviceID: "dev-old"
        )
        let failingStore = Audit1234FailingSaveSessionStore(initial: oldSession)
        let offlineStore = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await offlineStore.seedIfEmpty(
            todos: [TodoItem(id: "t-old", title: "Old server task")], notes: [], documents: [], chats: []
        )
        var activeClient: TonaClientProtocol = TonaHTTPClient(
            pairedSession: oldSession, urlSession: makeMockSession(), sessionStore: failingStore
        )

        Audit1234MockURLProtocol.handlerBox.set { request in
            (
                HTTPURLResponse(
                    url: request.url ?? newBaseURL, statusCode: 200, httpVersion: nil,
                    headerFields: [
                        "Content-Type": "application/json",
                        "Set-Cookie": "tona_app_8667=new; Path=/; HttpOnly",
                    ]
                )!,
                Data(#"{"ok":true,"device_id":"dev-new","device_token":"tona_dev_new"}"#.utf8)
            )
        }

        let token = String(repeating: "b2", count: 8)
        let verifiedSession = try await PairingPolicy.verifyPairing(
            rawURL: "http://192.168.1.60:8667/#token=\(token)", urlSession: makeMockSession()
        )
        let outgoingHTTP = try XCTUnwrap(activeClient as? TonaHTTPClient)
        var didRunBeforeCommit = false
        do {
            didRunBeforeCommit = true
            outgoingHTTP.detach()
            if PairingPolicy.shouldResetOfflineStore(
                wasDemoMode: false, previousBaseURL: oldSession.baseURL, newBaseURL: verifiedSession.baseURL
            ) {
                try? await offlineStore.reset()
            }
            try failingStore.save(verifiedSession)
            XCTFail("Expected failingStore.save to throw")
        } catch {
            if PairingPolicy.shouldRollbackFailedPairingCommit(
                didRunBeforeCommit: didRunBeforeCommit, isCurrentTransition: true
            ) {
                activeClient = OfflineDemoClient()
            }
        }

        XCTAssertTrue(outgoingHTTP.isDetached)
        XCTAssertTrue(activeClient is OfflineDemoClient, "Rollback must replace detached TonaHTTPClient with active demo client")
        XCTAssertEqual(failingStore.load()?.deviceID, "dev-old", "Failed Keychain write must leave prior stored session untouched")
        let remainingTodos = await offlineStore.activeTodos()
        XCTAssertTrue(remainingTodos.isEmpty)
    }

    func testSwitchServerRollbackWiringInvariants() throws {
        let root = iosRootURL()
        let authCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(authCoord.contains("var didRunBeforeCommit = false"))
        XCTAssertTrue(authCoord.contains("didRunBeforeCommit = true"))
        XCTAssertTrue(authCoord.contains("PairingPolicy.shouldRollbackFailedPairingCommit("))
        XCTAssertTrue(authCoord.contains("replaceClient(with: OfflineDemoClient(), isDemo: true)"))

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appState.contains("private var detachedPairingToken: UInt64?"))
        XCTAssertTrue(appState.contains("self.detachedPairingToken = token"))
        XCTAssertTrue(appState.contains("PairingPolicy.shouldRollbackFailedPairingCommit("))
        XCTAssertTrue(appState.contains("await rollbackFailedPairingCommit(token: token)"))
        let rollbackStart = try XCTUnwrap(appState.range(of: "private func rollbackFailedPairingCommit(token: UInt64) async"))
        let switchStart = try XCTUnwrap(
            appState.range(of: "private func switchClient(", range: rollbackStart.upperBound..<appState.endIndex)
        )
        let rollbackSlice = String(appState[rollbackStart.lowerBound..<switchStart.lowerBound])
        XCTAssertTrue(rollbackSlice.contains("guard sessionTransitionToken == token else { return }"))
        XCTAssertTrue(rollbackSlice.contains("await sync.resetForUnauthenticatedSession()"))
        XCTAssertTrue(rollbackSlice.contains("switchClient(to: OfflineDemoClient(), isDemo: true)"))
        XCTAssertTrue(rollbackSlice.contains("auth.showOnboarding = true"))

        let syncCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/SyncCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(syncCoord.contains("public func resetForUnauthenticatedSession() async"))
    }
}

private final class Audit1234Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count: Int = 0
    func increment() { lock.lock(); count += 1; lock.unlock() }
    func incrementAndGet() -> Int { lock.lock(); defer { lock.unlock() }; count += 1; return count }
    func value() -> Int { lock.lock(); defer { lock.unlock() }; return count }
}

private struct Audit1234CapturedHeader: Sendable {
    let authorization: String?
    let cookie: String?
}

private final class Audit1234HeaderLog: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [Audit1234CapturedHeader] = []
    func append(authorization: String?, cookie: String?) {
        lock.lock()
        entries.append(Audit1234CapturedHeader(authorization: authorization, cookie: cookie))
        lock.unlock()
    }
    func snapshot() -> [Audit1234CapturedHeader] { lock.lock(); defer { lock.unlock() }; return entries }
}

private struct Audit1234CountingByteStream: AsyncSequence, Sendable {
    typealias Element = UInt8
    let totalBytes: Int
    let failAtIndex: Int?
    let counter: Audit1234Counter

    struct AsyncIterator: AsyncIteratorProtocol {
        let totalBytes: Int
        let failAtIndex: Int?
        let counter: Audit1234Counter
        var index: Int = 0

        mutating func next() async throws -> UInt8? {
            guard index < totalBytes else { return nil }
            if let failAtIndex, index >= failAtIndex {
                throw URLError(.dataLengthExceedsMaximum)
            }
            let byte = UInt8(65 + (index % 26))
            index += 1
            counter.increment()
            return byte
        }
    }

    func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(totalBytes: totalBytes, failAtIndex: failAtIndex, counter: counter)
    }
}

private final class Audit1234FailingSaveSessionStore: SessionStoreProtocol, @unchecked Sendable {
    private let lock = NSLock()
    private var stored: PairedSession?
    init(initial: PairedSession? = nil) { self.stored = initial }
    func save(_ session: PairedSession) throws { throw URLError(.cannotWriteToFile) }
    func load() -> PairedSession? { lock.lock(); defer { lock.unlock() }; return stored }
    func clear() throws { lock.lock(); defer { lock.unlock() }; stored = nil }
}

private final class Audit1234HandlerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var handler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?
    func set(_ newHandler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?) {
        lock.lock(); handler = newHandler; lock.unlock()
    }
    func get() -> (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))? {
        lock.lock(); defer { lock.unlock() }; return handler
    }
}

private final class Audit1234MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1234HandlerBox()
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
