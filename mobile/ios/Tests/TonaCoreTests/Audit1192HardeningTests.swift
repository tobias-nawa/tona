// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1192HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1192-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1192MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1192MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    // MARK: - 1. App Switcher & Background Privacy Curtain

    func testPrivacyCurtainPolicyAndViewInvariants() throws {
        XCTAssertTrue(
            AppLockPolicy.shouldShowPrivacyCurtain(
                scenePhaseIsActive: false, hasActivePairedSession: true, requireBiometrics: true, isUITesting: false
            )
        )
        XCTAssertFalse(
            AppLockPolicy.shouldShowPrivacyCurtain(
                scenePhaseIsActive: true, hasActivePairedSession: true, requireBiometrics: true, isUITesting: false
            )
        )
        XCTAssertFalse(
            AppLockPolicy.shouldShowPrivacyCurtain(
                scenePhaseIsActive: false, hasActivePairedSession: false, requireBiometrics: true, isUITesting: false
            )
        )
        XCTAssertFalse(
            AppLockPolicy.shouldShowPrivacyCurtain(
                scenePhaseIsActive: false, hasActivePairedSession: true, requireBiometrics: false, isUITesting: false
            )
        )
        XCTAssertFalse(
            AppLockPolicy.shouldShowPrivacyCurtain(
                scenePhaseIsActive: false, hasActivePairedSession: true, requireBiometrics: true, isUITesting: true
            )
        )

        let root = iosRootURL()
        let rootShell = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/RootShellView.swift"), encoding: .utf8)
        XCTAssertTrue(rootShell.contains("AppLockPolicy.shouldShowPrivacyCurtain("))
        XCTAssertTrue(rootShell.contains("TonaPrivacyCurtainView()"))
        XCTAssertTrue(rootShell.contains("func tonaPrivacyCurtain()"))
        XCTAssertTrue(rootShell.contains("scenePhase == .active && !appState.lockManager.isLocked"))

        let docDetail = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Documents/DocumentDetailView.swift"), encoding: .utf8)
        XCTAssertTrue(docDetail.contains(".tonaPrivacyCurtain()"))

        let chatView = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Chat/ChatView.swift"), encoding: .utf8)
        XCTAssertGreaterThanOrEqual(chatView.components(separatedBy: ".tonaPrivacyCurtain()").count - 1, 4)

        let shareVC = try String(contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/ShareViewController.swift"), encoding: .utf8)
        XCTAssertTrue(shareVC.contains("NSExtensionHostWillResignActive"))
        XCTAssertTrue(shareVC.contains("NSExtensionHostDidBecomeActive"))
        XCTAssertTrue(shareVC.contains("NSExtensionHostDidEnterBackground"))
        XCTAssertTrue(shareVC.contains("AppLockPolicy.shouldShowPrivacyCurtain("))
        XCTAssertTrue(shareVC.contains("privacyCurtainView"))
    }

    // MARK: - 2. Confirmed Revoke All Sessions

    func testRevokeAllPreservesLocalSessionOnFailureAndTimeoutAndWipesOnConfirmation() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let saved = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=secret",
            transport: .lan, deviceToken: "dev-tok-1192", deviceID: "dev-1192"
        )
        let sessionStore = InMemorySessionStore(initial: saved)
        let offlineStore = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await offlineStore.seedIfEmpty(
            todos: [TodoItem(id: "t-1192", title: "Keep on failed revoke")], notes: [], documents: [], chats: []
        )

        // Offline / HTTP error must preserve Keychain and offlineStore.
        let failingClient = Audit1192RevokeClient(mode: .fail(URLError(.notConnectedToInternet)))
        let failOutcome = await PairingPolicy.revokeAllSessionsWithConfirmation(
            sessionStore: sessionStore, offlineStore: offlineStore,
            outgoingClient: failingClient, timeoutNanoseconds: 500_000_000
        )
        if case .failed = failOutcome {} else { XCTFail("Expected failure outcome, got \(failOutcome)") }
        XCTAssertEqual(sessionStore.load()?.deviceToken, "dev-tok-1192")
        let todosAfterFail = await offlineStore.activeTodos()
        XCTAssertEqual(todosAfterFail.map(\.id), ["t-1192"])

        // Hanging host must time out cleanly and preserve Keychain and offlineStore.
        let hangingClient = Audit1192RevokeClient(mode: .hang)
        let timeoutStart = ProcessInfo.processInfo.systemUptime
        let timeoutOutcome = await PairingPolicy.revokeAllSessionsWithConfirmation(
            sessionStore: sessionStore, offlineStore: offlineStore,
            outgoingClient: hangingClient, timeoutNanoseconds: 500_000_000
        )
        XCTAssertLessThan(ProcessInfo.processInfo.systemUptime - timeoutStart, 10.0)
        if case .failed = timeoutOutcome {} else { XCTFail("Expected timeout failure, got \(timeoutOutcome)") }
        XCTAssertEqual(sessionStore.load()?.deviceToken, "dev-tok-1192")
        let todosAfterTimeout = await offlineStore.activeTodos()
        XCTAssertEqual(todosAfterTimeout.map(\.id), ["t-1192"])

        // Confirmed 2xx response clears Keychain and offlineStore.
        let okClient = Audit1192RevokeClient(mode: .succeed(4))
        let okOutcome = await PairingPolicy.revokeAllSessionsWithConfirmation(
            sessionStore: sessionStore, offlineStore: offlineStore,
            outgoingClient: okClient, timeoutNanoseconds: 500_000_000
        )
        XCTAssertEqual(okOutcome, .revoked(4))
        XCTAssertNil(sessionStore.load())
        let todosAfterConfirm = await offlineStore.activeTodos()
        XCTAssertTrue(todosAfterConfirm.isEmpty)
    }

    func testRevokeAllAppStateSettingsAndLocalizationInvariants() throws {
        let root = iosRootURL()
        let appState = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"), encoding: .utf8)
        let signOutStart = try XCTUnwrap(appState.range(of: "public func signOut(revokeAll: Bool) async"))
        let signOutEnd = try XCTUnwrap(appState.range(of: "public func setManualOffline(", range: signOutStart.upperBound..<appState.endIndex))
        let signOutSlice = String(appState[signOutStart.lowerBound..<signOutEnd.lowerBound])
        let confirmPos = try XCTUnwrap(signOutSlice.range(of: "auth.confirmRevokeAllSessions(outgoingClient: auth.client)"))
        let transitionPos = try XCTUnwrap(signOutSlice.range(of: "let token = beginSessionTransition()"))
        XCTAssertLessThan(confirmPos.lowerBound, transitionPos.lowerBound)
        XCTAssertTrue(signOutSlice.contains("settings.revokeAllFailed"))

        let settings = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Settings/SettingsView.swift"), encoding: .utf8)
        XCTAssertTrue(settings.contains("appState.isRevokingAll"))
        XCTAssertTrue(settings.contains("appState.revokeAllError"))

        let enMsg = L10n.t("settings.revokeAllFailed", language: .en)
        let deMsg = L10n.t("settings.revokeAllFailed", language: .de)
        XCTAssertFalse(enMsg.isEmpty)
        XCTAssertFalse(deMsg.isEmpty)
        XCTAssertNotEqual(enMsg, "settings.revokeAllFailed")
        XCTAssertNotEqual(deMsg, "settings.revokeAllFailed")
        XCTAssertNotEqual(enMsg, deMsg)
    }

    // MARK: - 3. Strict Pairing & Session Verification (Captive Portal Rejection)

    func testPairRejectsCaptivePortalHTMLAndForeignJSONAndPreservesExistingSession() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let existing = PairedSession(
            serverName: "Existing Host", baseURL: baseURL, cookieHeader: "tona_app_8667=keep",
            transport: .lan, deviceToken: "tona_dev_keep", deviceID: "dev-keep"
        )
        let store = InMemorySessionStore(initial: existing)
        let token = String(repeating: "a1", count: 8)
        let rawURL = "http://192.168.1.50:8667/#token=\(token)"

        let badResponses: [(Int, [String: String]?, Data)] = [
            (200, ["Content-Type": "text/html; charset=utf-8"], Data("<html><body>Airport Wi-Fi Login</body></html>".utf8)),
            (200, ["Content-Type": "text/plain"], Data("OK".utf8)),
            (200, ["Content-Type": "application/json"], Data(#"{"status":"healthy"}"#.utf8)),
            (204, nil, Data()),
        ]
        for (status, headers, body) in badResponses {
            Audit1192MockURLProtocol.handlerBox.set { request in
                (HTTPURLResponse(url: request.url ?? baseURL, statusCode: status, httpVersion: nil, headerFields: headers)!, body)
            }
            do {
                _ = try await PairingPolicy.pairVerified(rawURL: rawURL, sessionStore: store, urlSession: makeMockSession())
                XCTFail("Expected pairing to reject non-Tona HTTP \(status) response")
            } catch let err as PairingURLError {
                XCTAssertEqual(err, .unverifiedSession)
            }
            XCTAssertEqual(store.load()?.deviceToken, "tona_dev_keep")
        }

        // Valid JSON pair response with device_token succeeds even without Set-Cookie.
        Audit1192MockURLProtocol.handlerBox.set { request in
            let body = #"{"ok":true,"device_id":"dev-new","device_token":"tona_dev_fresh"}"#
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL, statusCode: 200, httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(body.utf8))
        }
        let paired = try await PairingPolicy.pairVerified(rawURL: rawURL, sessionStore: store, urlSession: makeMockSession())
        XCTAssertEqual(paired.deviceToken, "tona_dev_fresh")
        XCTAssertEqual(store.load()?.deviceToken, "tona_dev_fresh")
    }

    func testVerifySessionAndTokenlessPairingRejectCaptivePortal200HTML() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(
            serverName: "Studio", baseURL: baseURL, cookieHeader: "tona_app_8667=valid",
            transport: .lan, deviceToken: "tona_dev_1", deviceID: "dev-1"
        )
        let store = InMemorySessionStore(initial: session)
        let client = TonaHTTPClient(pairedSession: session, urlSession: makeMockSession(), sessionStore: store)

        let invalidPayloads: [(Int, [String: String]?, Data)] = [
            (200, ["Content-Type": "text/html"], Data("<html>Captive Portal</html>".utf8)),
            (200, ["Content-Type": "text/plain"], Data("hello".utf8)),
            (200, nil, Data()),
            (200, ["Content-Type": "application/json"], Data("[1,2,3]".utf8)),
            (204, ["Content-Type": "text/html"], Data()),
        ]
        for (status, headers, body) in invalidPayloads {
            Audit1192MockURLProtocol.handlerBox.set { request in
                (HTTPURLResponse(url: request.url ?? baseURL, statusCode: status, httpVersion: nil, headerFields: headers)!, body)
            }
            do {
                _ = try await client.verifySession()
                XCTFail("Expected verifySession to reject invalid HTTP \(status) payload")
            } catch let err as PairingURLError {
                XCTAssertEqual(err, .unverifiedSession)
            }
            XCTAssertEqual(store.load()?.deviceToken, "tona_dev_1")

            do {
                _ = try await PairingPolicy.verifyPairing(rawURL: baseURL.absoluteString, urlSession: makeMockSession())
                XCTFail("Expected tokenless verifyPairing to reject invalid HTTP \(status) payload")
            } catch let err as PairingURLError {
                XCTAssertEqual(err, .unverifiedSession)
            }
        }

        // Tokenless pairing rejects foreign 204 connectivity-check endpoints lacking Tona JSON endpoints.
        Audit1192MockURLProtocol.handlerBox.set { request in
            if request.url?.path == "/api/session" {
                return (HTTPURLResponse(url: request.url ?? baseURL, statusCode: 204, httpVersion: nil, headerFields: nil)!, Data())
            }
            return (
                HTTPURLResponse(url: request.url ?? baseURL, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/html"])!,
                Data("<html>Not Tona</html>".utf8)
            )
        }
        do {
            _ = try await PairingPolicy.verifyPairing(rawURL: baseURL.absoluteString, urlSession: makeMockSession())
            XCTFail("Expected tokenless verifyPairing to reject foreign 204 endpoint")
        } catch let err as PairingURLError {
            XCTAssertEqual(err, .unverifiedSession)
        }

        // Genuine 204 No Content from Tona /api/session verifies an existing session cleanly.
        let existingOK = try await client.verifySession()
        XCTAssertTrue(existingOK)
    }

    // MARK: - 4. Cross-Platform Sibling Hardening

    func testCrossProcessDeviceTokenRotationReloadsKeychainAndNeverSelfRevokes() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let staleSession = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=cookie-v1",
            transport: .lan, deviceToken: "tona_dev_v1", deviceID: "dev-shared"
        )
        let rotatedSession = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=cookie-v2",
            transport: .lan, deviceToken: "tona_dev_v2", deviceID: "dev-shared"
        )

        // Case A: Keychain already rotated by ShareExtension before TonaApp's 401 refresh runs.
        let storeA = InMemorySessionStore(initial: rotatedSession)
        let revokedA = Audit1192SyncCounter()
        let authHitsA = Audit1192SyncCounter()
        let clientA = TonaHTTPClient(
            pairedSession: staleSession, urlSession: makeMockSession(),
            sessionStore: storeA, onAuthRevoked: { revokedA.increment() }
        )
        Audit1192MockURLProtocol.handlerBox.set { request in
            if request.url?.path == "/api/auth" {
                authHitsA.increment()
                return (HTTPURLResponse(url: request.url ?? baseURL, statusCode: 401, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(#"{"error":"bad_token"}"#.utf8))
            }
            if request.value(forHTTPHeaderField: "Authorization") == "Bearer tona_dev_v2" {
                return (HTTPURLResponse(url: request.url ?? baseURL, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(#"{"models":[]}"#.utf8))
            }
            return (HTTPURLResponse(url: request.url ?? baseURL, statusCode: 401, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(#"{"error":"signed_out"}"#.utf8))
        }
        let modelsA = try await clientA.listModels()
        XCTAssertTrue(modelsA.isEmpty)
        XCTAssertEqual(revokedA.value(), 0)
        XCTAssertEqual(authHitsA.value(), 0)
        XCTAssertEqual(storeA.load()?.deviceToken, "tona_dev_v2")
        XCTAssertEqual(clientA.currentSession.deviceToken, "tona_dev_v2")

        // Case B: ShareExtension rotates Keychain concurrently while TonaApp's /api/auth is in flight.
        let storeB = InMemorySessionStore(initial: staleSession)
        let revokedB = Audit1192SyncCounter()
        let clientB = TonaHTTPClient(
            pairedSession: staleSession, urlSession: makeMockSession(),
            sessionStore: storeB, onAuthRevoked: { revokedB.increment() }
        )
        Audit1192MockURLProtocol.handlerBox.set { request in
            if request.url?.path == "/api/auth" {
                try? storeB.save(rotatedSession)
                return (HTTPURLResponse(url: request.url ?? baseURL, statusCode: 401, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(#"{"error":"bad_token"}"#.utf8))
            }
            if request.value(forHTTPHeaderField: "Authorization") == "Bearer tona_dev_v2" {
                return (HTTPURLResponse(url: request.url ?? baseURL, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(#"{"models":[]}"#.utf8))
            }
            return (HTTPURLResponse(url: request.url ?? baseURL, statusCode: 401, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(#"{"error":"signed_out"}"#.utf8))
        }
        let modelsB = try await clientB.listModels()
        XCTAssertTrue(modelsB.isEmpty)
        XCTAssertEqual(revokedB.value(), 0)
        XCTAssertEqual(storeB.load()?.deviceToken, "tona_dev_v2")
        XCTAssertEqual(clientB.currentSession.deviceToken, "tona_dev_v2")
    }

    func testShareExtensionManualOfflineAndCanvasEmptyRefreshDoNotResurrect() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let suiteName = "tona.audit1192.\(UUID().uuidString)"
        let shared = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        let standard = try XCTUnwrap(UserDefaults(suiteName: "\(suiteName).std"))
        defer {
            shared.removePersistentDomain(forName: suiteName)
            standard.removePersistentDomain(forName: "\(suiteName).std")
        }
        XCTAssertFalse(ShareUploadPolicy.isManualOfflineForExtension(shared: shared, standard: standard))
        ShareUploadPolicy.saveManualOffline(true, standard: standard, shared: shared)
        XCTAssertTrue(ShareUploadPolicy.isManualOfflineForExtension(shared: shared, standard: standard))
        ShareUploadPolicy.saveManualOffline(false, standard: standard, shared: shared)
        XCTAssertFalse(ShareUploadPolicy.isManualOfflineForExtension(shared: shared, standard: standard))

        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(serverName: "Home", baseURL: baseURL, cookieHeader: "c=1", transport: .lan, deviceToken: "t1", deviceID: "d1")
        let fileURL = dir.appendingPathComponent("offline-share.pdf")
        try Data("%PDF-1.7".utf8).write(to: fileURL)

        let summary = ShareUploadPolicy.enqueueBatchOffline(
            items: [ShareUploadBatchItem(fileURL: fileURL, filename: "offline-share.pdf", mimeType: "application/pdf")],
            unauthorizedMessage: "Revoked",
            baseDirectory: dir,
            sessionStore: InMemorySessionStore(initial: session),
            expectedSession: session
        )
        XCTAssertFalse(summary.authRevoked)
        XCTAssertEqual(summary.uploadedCount, 0)
        XCTAssertEqual(summary.queuedCount, 1)

        // Verify wiring in SyncCoordinator and ShareViewController.
        let root = iosRootURL()
        let syncCoord = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/SyncCoordinator.swift"), encoding: .utf8)
        XCTAssertTrue(syncCoord.contains("ShareUploadPolicy.saveManualOffline("))
        let shareVC = try String(contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/ShareViewController.swift"), encoding: .utf8)
        XCTAssertTrue(shareVC.contains("ShareUploadPolicy.isManualOfflineForExtension()"))
        XCTAssertTrue(shareVC.contains("ShareUploadPolicy.enqueueBatchOffline("))

        // Empty or all-local server Canvas widget refresh overwrites previously cached widgets without resurrection.
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let chat = ChatDetail(id: "chat-canvas", title: "Canvas Chat")
        let oldWidget = CanvasWidget(id: "w-old", type: "text", title: "Old", content: CanvasContent(text: "stale"))
        let localWidget = CanvasWidget(id: "w-loc", type: "text", title: "Local", content: CanvasContent(text: "secret", local: true))
        try await store.cacheChatDetail(chat, widgets: [oldWidget])
        let beforeClear = await store.cachedCanvasWidgets(chatID: "chat-canvas")
        XCTAssertEqual(beforeClear.map(\.id), ["w-old"])

        try await store.cacheChatDetail(chat, widgets: [])
        let afterEmpty = await store.cachedCanvasWidgets(chatID: "chat-canvas")
        XCTAssertTrue(afterEmpty.isEmpty)

        try await store.cacheChatDetail(chat, widgets: [oldWidget])
        try await store.cacheChatDetail(chat, widgets: [localWidget])
        let afterLocalOnly = await store.cachedCanvasWidgets(chatID: "chat-canvas")
        XCTAssertTrue(afterLocalOnly.isEmpty)
    }
}

private final class Audit1192SyncCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var count: Int = 0
    func increment() { lock.lock(); count += 1; lock.unlock() }
    func value() -> Int { lock.lock(); defer { lock.unlock() }; return count }
}

private enum Audit1192RevokeMode: Sendable { case succeed(Int); case fail(URLError); case hang }

private actor Audit1192RevokeClient: TonaClientProtocol {
    nonisolated let isDemoMode: Bool = false
    nonisolated var serverEndpoint: ServerEndpoint { base.serverEndpoint }
    private let base = OfflineDemoClient()
    private let mode: Audit1192RevokeMode

    init(mode: Audit1192RevokeMode) { self.mode = mode }

    func verifySession() async throws -> Bool { try await base.verifySession() }
    func signOut() async throws { try await base.signOut() }
    func revokeAllSessions() async throws -> Int {
        switch mode {
        case let .succeed(count): return count
        case let .fail(error): throw error
        case .hang: try await Task.sleep(nanoseconds: 30_000_000_000); return 1
        }
    }
    func fetchDevicesInfo() async throws -> DevicesInfo { try await base.fetchDevicesInfo() }
    func listModels() async throws -> [ModelInfo] { try await base.listModels() }
    func useModel(id: String) async throws { try await base.useModel(id: id) }
    func listChats() async throws -> [ChatMeta] { try await base.listChats() }
    func createChat(title: String) async throws -> ChatDetail { try await base.createChat(title: title) }
    func getChat(id: String) async throws -> ChatDetail { try await base.getChat(id: id) }
    func deleteChat(id: String) async throws { try await base.deleteChat(id: id) }
    nonisolated func streamMessage(chatID: String, content: String, attachments: [ChatAttachment]) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        base.streamMessage(chatID: chatID, content: content, attachments: attachments)
    }
    func listCanvasWidgets(chatID: String) async throws -> [CanvasWidget] { try await base.listCanvasWidgets(chatID: chatID) }
    func updateCalculatorWidget(_ request: CalculatorUpdateRequest) async throws -> CanvasWidget { try await base.updateCalculatorWidget(request) }
    func listTodos(view: String, listName: String?) async throws -> TodoListResponse { try await base.listTodos(view: view, listName: listName) }
    func createTodo(raw: String, dueBucket: String?, listName: String?) async throws -> TodoItem { try await base.createTodo(raw: raw, dueBucket: dueBucket, listName: listName) }
    func toggleTodo(id: String) async throws -> TodoItem { try await base.toggleTodo(id: id) }
    func updateTodo(id: String, request: TodoUpdateRequest) async throws -> TodoItem { try await base.updateTodo(id: id, request: request) }
    func deleteTodo(id: String) async throws { try await base.deleteTodo(id: id) }
    func listDocuments(folder: String?) async throws -> DocumentListResponse { try await base.listDocuments(folder: folder) }
    func getDocument(id: String) async throws -> TonaDocument { try await base.getDocument(id: id) }
    func uploadDocument(filename: String, data: Data) async throws -> TonaDocument { try await base.uploadDocument(filename: filename, data: data) }
    func fetchDocumentPreview(id: String) async throws -> Data? { try await base.fetchDocumentPreview(id: id) }
    func fetchDocumentPage(id: String, page: Int, maxDim: Int) async throws -> Data? { try await base.fetchDocumentPage(id: id, page: page, maxDim: maxDim) }
    func listNoteTree() async throws -> [NoteNode] { try await base.listNoteTree() }
    func getNotePage(path: String) async throws -> NotePage { try await base.getNotePage(path: path) }
    func saveNotePage(path: String, text: String, rev: String) async throws -> NotePage { try await base.saveNotePage(path: path, text: text, rev: rev) }
    func listNoteVersions(path: String) async throws -> [NoteVersion] { try await base.listNoteVersions(path: path) }
    func getNoteVersionText(path: String, versionID: String) async throws -> String { try await base.getNoteVersionText(path: path, versionID: versionID) }
    func search(query: String, limit: Int) async throws -> [SearchHit] { try await base.search(query: query, limit: limit) }
    func transcribeAudio(wavData: Data, filename: String, language: String?) async throws -> AudioTranscript { try await base.transcribeAudio(wavData: wavData, filename: filename, language: language) }
}

private final class Audit1192HandlerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var handler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?
    func set(_ newHandler: (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))?) { lock.lock(); handler = newHandler; lock.unlock() }
    func get() -> (@Sendable (URLRequest) throws -> (HTTPURLResponse, Data))? { lock.lock(); defer { lock.unlock() }; return handler }
}

private final class Audit1192MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1192HandlerBox()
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
