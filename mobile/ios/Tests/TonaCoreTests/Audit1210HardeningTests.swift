// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1210HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1210-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1210MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1210MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    // MARK: - 1. Stale-credential revokeAllSessions and signOut sync

    func testRevokeAllAdoptsRotatedKeychainCredentialsRefreshesExpiredCookieAndHandlesRemoteRevocation() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let staleSession = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=cookie-v1",
            transport: .lan, deviceToken: "tona_dev_v1", deviceID: "dev-1210"
        )
        let rotatedSession = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=cookie-v2",
            transport: .lan, deviceToken: "tona_dev_v2", deviceID: "dev-1210"
        )

        // Case A: Share Extension rotated credentials in Keychain before revokeAllSessions() runs.
        let storeA = InMemorySessionStore(initial: rotatedSession)
        let authHitsA = Audit1210Counter()
        let clientA = TonaHTTPClient(
            pairedSession: staleSession, urlSession: makeMockSession(), sessionStore: storeA
        )
        Audit1210MockURLProtocol.handlerBox.set { request in
            if request.url?.path == "/api/auth" {
                authHitsA.increment()
            }
            if request.url?.path == "/api/sessions/revoke-all",
               request.value(forHTTPHeaderField: "Authorization") == "Bearer tona_dev_v2",
               request.value(forHTTPHeaderField: "Cookie") == "tona_app_8667=cookie-v2" {
                return (
                    HTTPURLResponse(
                        url: request.url ?? baseURL, statusCode: 200, httpVersion: nil,
                        headerFields: ["Content-Type": "application/json"]
                    )!,
                    Data(#"{"revoked":3}"#.utf8)
                )
            }
            return (
                HTTPURLResponse(
                    url: request.url ?? baseURL, statusCode: 401, httpVersion: nil,
                    headerFields: ["Content-Type": "application/json"]
                )!,
                Data(#"{"error":"signed_out"}"#.utf8)
            )
        }
        let revokedA = try await clientA.revokeAllSessions()
        XCTAssertEqual(revokedA, 3)
        XCTAssertEqual(authHitsA.value(), 0)
        XCTAssertEqual(clientA.currentSession.deviceToken, "tona_dev_v2")

        // Case B: Expired session cookie triggers silent /api/auth refresh and retries revoke-all.
        let storeB = InMemorySessionStore(initial: staleSession)
        let authHitsB = Audit1210Counter()
        let revokeHitsB = Audit1210Counter()
        let clientB = TonaHTTPClient(
            pairedSession: staleSession, urlSession: makeMockSession(), sessionStore: storeB
        )
        Audit1210MockURLProtocol.handlerBox.set { request in
            if request.url?.path == "/api/auth" {
                authHitsB.increment()
                let resp = HTTPURLResponse(
                    url: request.url ?? baseURL, statusCode: 200, httpVersion: nil,
                    headerFields: [
                        "Content-Type": "application/json",
                        "Set-Cookie": "tona_app_8667=fresh-cookie; Path=/; HttpOnly",
                    ]
                )!
                return (resp, Data(#"{"ok":true,"device_id":"dev-1210","device_token":"tona_dev_v3"}"#.utf8))
            }
            if request.url?.path == "/api/sessions/revoke-all" {
                revokeHitsB.increment()
                if request.value(forHTTPHeaderField: "Cookie") == "tona_app_8667=fresh-cookie" {
                    return (
                        HTTPURLResponse(
                            url: request.url ?? baseURL, statusCode: 200, httpVersion: nil,
                            headerFields: ["Content-Type": "application/json"]
                        )!,
                        Data(#"{"revoked":2}"#.utf8)
                    )
                }
                return (
                    HTTPURLResponse(
                        url: request.url ?? baseURL, statusCode: 401, httpVersion: nil,
                        headerFields: ["Content-Type": "application/json"]
                    )!,
                    Data(#"{"error":"signed_out"}"#.utf8)
                )
            }
            return (HTTPURLResponse(url: request.url ?? baseURL, statusCode: 404, httpVersion: nil, headerFields: nil)!, Data())
        }
        let revokedB = try await clientB.revokeAllSessions()
        XCTAssertEqual(revokedB, 2)
        XCTAssertEqual(authHitsB.value(), 1)
        XCTAssertEqual(revokeHitsB.value(), 2)

        // Case C: Verified remote revocation on revoke-all + /api/auth clears Keychain and invokes onAuthRevoked.
        let storeC = InMemorySessionStore(initial: staleSession)
        let revokedCallbackC = Audit1210Counter()
        let clientC = TonaHTTPClient(
            pairedSession: staleSession, urlSession: makeMockSession(),
            sessionStore: storeC, onAuthRevoked: { revokedCallbackC.increment() }
        )
        Audit1210MockURLProtocol.handlerBox.set { request in
            (
                HTTPURLResponse(
                    url: request.url ?? baseURL, statusCode: 401, httpVersion: nil,
                    headerFields: ["Content-Type": "application/json"]
                )!,
                Data(#"{"error":"bad_token"}"#.utf8)
            )
        }
        do {
            _ = try await clientC.revokeAllSessions()
            XCTFail("Expected revokeAllSessions to throw on verified remote revocation")
        } catch let apiError as TonaAPIError {
            XCTAssertTrue(apiError.isServerAuthRevocation)
        }
        XCTAssertNil(storeC.load())
        XCTAssertEqual(revokedCallbackC.value(), 1)
    }

    func testSignOutAdoptsKeychainBeforeWipeAndRefreshes401WithoutRepersisting() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let staleSession = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=stale-cookie",
            transport: .lan, deviceToken: "tona_dev_stale", deviceID: "dev-99"
        )
        let rotatedSession = PairedSession(
            serverName: "Home Host", baseURL: baseURL, cookieHeader: "tona_app_8667=rotated-cookie",
            transport: .lan, deviceToken: "tona_dev_rotated", deviceID: "dev-99"
        )
        let sessionStore = InMemorySessionStore(initial: rotatedSession)
        let offlineStore = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await offlineStore.seedIfEmpty(
            todos: [TodoItem(id: "t-1", title: "Local item")], notes: [], documents: [], chats: []
        )

        let log = Audit1210RequestLog()
        let authHits = Audit1210Counter()
        let revokedCallback = Audit1210Counter()
        let outgoingClient = TonaHTTPClient(
            pairedSession: staleSession,
            urlSession: makeMockSession(),
            sessionStore: sessionStore,
            onAuthRevoked: { revokedCallback.increment() }
        )
        outgoingClient.detach(invalidateSession: false)

        Audit1210MockURLProtocol.handlerBox.set { request in
            let method = request.httpMethod ?? ""
            let path = request.url?.path ?? ""
            let auth = request.value(forHTTPHeaderField: "Authorization") ?? ""
            let cookie = request.value(forHTTPHeaderField: "Cookie") ?? ""
            log.append("\(method) \(path) [\(auth)|\(cookie)]")

            if path == "/api/auth" {
                authHits.increment()
                let resp = HTTPURLResponse(
                    url: request.url ?? baseURL, statusCode: 200, httpVersion: nil,
                    headerFields: [
                        "Content-Type": "application/json",
                        "Set-Cookie": "tona_app_8667=ephemeral-cookie; Path=/; HttpOnly",
                    ]
                )!
                return (resp, Data(#"{"ok":true,"device_id":"dev-99","device_token":"tona_dev_ephemeral"}"#.utf8))
            }
            if method == "DELETE" && path == "/api/devices/dev-99" {
                if cookie == "tona_app_8667=ephemeral-cookie" && auth == "Bearer tona_dev_ephemeral" {
                    return (
                        HTTPURLResponse(
                            url: request.url ?? baseURL, statusCode: 200, httpVersion: nil,
                            headerFields: ["Content-Type": "application/json"]
                        )!,
                        Data(#"{"ok":true}"#.utf8)
                    )
                }
                return (
                    HTTPURLResponse(
                        url: request.url ?? baseURL, statusCode: 401, httpVersion: nil,
                        headerFields: ["Content-Type": "application/json"]
                    )!,
                    Data(#"{"error":"signed_out"}"#.utf8)
                )
            }
            return (HTTPURLResponse(url: request.url ?? baseURL, statusCode: 404, httpVersion: nil, headerFields: nil)!, Data())
        }

        let bgTask = await PairingPolicy.signOutLocallyAndRevokeInBackground(
            sessionStore: sessionStore,
            offlineStore: offlineStore,
            outgoingClient: outgoingClient,
            revokeAll: false,
            revocationTimeoutNanoseconds: 2_000_000_000
        )
        XCTAssertNil(sessionStore.load(), "Local credentials must be wiped immediately")
        await bgTask?.value

        XCTAssertNil(sessionStore.load(), "Ephemeral sign-out /api/auth refresh must never re-persist to Keychain")
        XCTAssertEqual(authHits.value(), 1)
        XCTAssertEqual(revokedCallback.value(), 0)
        XCTAssertEqual(log.snapshot(), [
            "DELETE /api/devices/dev-99 [Bearer tona_dev_rotated|tona_app_8667=rotated-cookie]",
            "POST /api/auth [|]",
            "DELETE /api/devices/dev-99 [Bearer tona_dev_ephemeral|tona_app_8667=ephemeral-cookie]",
        ])
    }

    func testAdoptLatestMatchingSessionIgnoresDifferentHostOrDevice() throws {
        let hostA = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let hostB = try XCTUnwrap(URL(string: "http://192.168.1.60:8667"))
        let sessionA = PairedSession(
            serverName: "Host A", baseURL: hostA, cookieHeader: "tona_app_8667=a1",
            transport: .lan, deviceToken: "tok-a1", deviceID: "dev-a"
        )
        let sessionB = PairedSession(
            serverName: "Host B", baseURL: hostB, cookieHeader: "tona_app_8667=b1",
            transport: .lan, deviceToken: "tok-b1", deviceID: "dev-a"
        )
        let store = InMemorySessionStore(initial: sessionB)
        let clientA = TonaHTTPClient(pairedSession: sessionA, urlSession: makeMockSession(), sessionStore: store)
        XCTAssertNil(clientA.adoptLatestMatchingSessionFromStore())
        XCTAssertEqual(clientA.currentSession.deviceToken, "tok-a1")
    }

    // MARK: - 2 & 3. Shell reset, pending destination clearing, and switch-server revocation policy

    func testMissingSessionRevocationPolicyAndAppStateShellInvariants() throws {
        // Non-demo, unlocked, not pairing, not UI testing, missing stored session -> must revoke.
        XCTAssertTrue(PairingPolicy.shouldRevokeMissingSession(
            isDemoMode: false, isLocked: false, isPairing: false, isUITesting: false, isStoredSessionMissing: true
        ))
        // Stored session present -> must not revoke.
        XCTAssertFalse(PairingPolicy.shouldRevokeMissingSession(
            isDemoMode: false, isLocked: false, isPairing: false, isUITesting: false, isStoredSessionMissing: false
        ))
        // Demo mode, locked, actively pairing, or UI testing -> must not revoke.
        XCTAssertFalse(PairingPolicy.shouldRevokeMissingSession(
            isDemoMode: true, isLocked: false, isPairing: false, isUITesting: false, isStoredSessionMissing: true
        ))
        XCTAssertFalse(PairingPolicy.shouldRevokeMissingSession(
            isDemoMode: false, isLocked: true, isPairing: false, isUITesting: false, isStoredSessionMissing: true
        ))
        XCTAssertFalse(PairingPolicy.shouldRevokeMissingSession(
            isDemoMode: false, isLocked: false, isPairing: true, isUITesting: false, isStoredSessionMissing: true
        ))
        XCTAssertFalse(PairingPolicy.shouldRevokeMissingSession(
            isDemoMode: false, isLocked: false, isPairing: false, isUITesting: true, isStoredSessionMissing: true
        ))

        let root = iosRootURL()
        let appState = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"), encoding: .utf8)
        XCTAssertTrue(appState.contains("@Published public private(set) var sessionID: UInt64 = 0"))
        XCTAssertTrue(appState.contains("sessionID &+= 1"))
        XCTAssertTrue(appState.contains("adoptLatestMatchingSessionFromStore("))

        // handleSceneActive must check missing Keychain session BEFORE returning early on showOnboarding.
        let activeStart = try XCTUnwrap(appState.range(of: "public func handleSceneActive() async"))
        let activeEnd = try XCTUnwrap(appState.range(of: "public func checkServerCompatibility()", range: activeStart.upperBound..<appState.endIndex))
        let activeSlice = String(appState[activeStart.lowerBound..<activeEnd.lowerBound])
        let activeRevokePos = try XCTUnwrap(activeSlice.range(of: "PairingPolicy.shouldRevokeMissingSession("))
        let activeOnboardingPos = try XCTUnwrap(activeSlice.range(of: "guard !showOnboarding else { return }"))
        XCTAssertLessThan(activeRevokePos.lowerBound, activeOnboardingPos.lowerBound)

        // completePostUnlockBootstrap must check missing Keychain session even while OnboardingView is open.
        let postUnlockStart = try XCTUnwrap(appState.range(of: "private func completePostUnlockBootstrap() async"))
        let postUnlockEnd = try XCTUnwrap(appState.range(of: "public func pair(", range: postUnlockStart.upperBound..<appState.endIndex))
        let postUnlockSlice = String(appState[postUnlockStart.lowerBound..<postUnlockEnd.lowerBound])
        XCTAssertTrue(postUnlockSlice.contains("PairingPolicy.shouldRevokeMissingSession("))
        XCTAssertFalse(postUnlockSlice.contains("!showOnboarding"))

        // dismissOnboarding must verify Keychain before letting Back dismiss onboarding.
        let dismissStart = try XCTUnwrap(appState.range(of: "public func dismissOnboarding()"))
        let dismissEnd = try XCTUnwrap(appState.range(of: "public func dismissConflictNotice(", range: dismissStart.upperBound..<appState.endIndex))
        let dismissSlice = String(appState[dismissStart.lowerBound..<dismissEnd.lowerBound])
        XCTAssertTrue(dismissSlice.contains("PairingPolicy.shouldRevokeMissingSession("))
        XCTAssertTrue(dismissSlice.contains("await handleAuthRevoked()"))

        let rootShell = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/RootShellView.swift"), encoding: .utf8)
        XCTAssertGreaterThanOrEqual(rootShell.components(separatedBy: ".id(appState.sessionID)").count - 1, 2)

        let router = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/NavigationRouter.swift"), encoding: .utf8)
        let resetStart = try XCTUnwrap(router.range(of: "public func resetToChat()"))
        let resetEnd = try XCTUnwrap(router.range(of: "public func openDocument(", range: resetStart.upperBound..<router.endIndex))
        let resetSlice = String(router[resetStart.lowerBound..<resetEnd.lowerBound])
        XCTAssertTrue(resetSlice.contains("pendingDocumentID = nil"))
        XCTAssertTrue(resetSlice.contains("pendingNotePath = nil"))
    }

    // MARK: - 4. Permanently rejected document uploads vs pending queue disposition

    func testPermanentUploadRejectionReportsRejectedDispositionAndTransientFailureStaysPending() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let transport = Audit1210UploadTransport()
        let engine = SyncEngine(store: store, transport: transport)

        // Permanent 4xx rejections (400, 413, 415, 422) quarantine the upload and report .rejected(reason).
        for status in [400, 413, 415, 422] {
            await transport.setMode(.fail(TonaAPIError(statusCode: status, code: "bad_upload", message: "Rejected \(status)")))
            let outcome = try await engine.queueDocumentUpload(
                filename: "bad-\(status).pdf",
                mimeType: "application/pdf",
                data: Data("%PDF-1.7".utf8)
            )
            XCTAssertNil(outcome.uploadedDocument)
            let disposition = await store.uploadDisposition(id: outcome.upload.id)
            if case let .rejected(reason) = disposition {
                XCTAssertTrue(reason?.contains("Rejected \(status)") == true, "Expected rejection reason for HTTP \(status), got \(String(describing: reason))")
            } else {
                XCTFail("Expected .rejected disposition for HTTP \(status), got \(disposition)")
            }
            let pendingIDs = await store.pendingUploads().map(\.id)
            XCTAssertFalse(pendingIDs.contains(outcome.upload.id))
        }

        // Transient 503 failure keeps upload queued and reports .pending.
        await transport.setMode(.fail(TonaAPIError(statusCode: 503, code: "unavailable", message: "Host busy")))
        let queuedOutcome = try await engine.queueDocumentUpload(
            filename: "retry-later.pdf",
            mimeType: "application/pdf",
            data: Data("%PDF-1.7".utf8)
        )
        XCTAssertNil(queuedOutcome.uploadedDocument)
        let transientDisposition = await store.uploadDisposition(id: queuedOutcome.upload.id)
        XCTAssertEqual(transientDisposition, .pending)

        let root = iosRootURL()
        let workspaceVM = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"), encoding: .utf8)
        XCTAssertTrue(workspaceVM.contains("offlineStore.uploadDisposition(id: outcome.upload.id)"))
        XCTAssertTrue(workspaceVM.contains("if case let .rejected(reason) = disposition"))
    }

    // MARK: - 5. Settings destructive action confirmation alerts & EN/DE localization

    func testSettingsSignOutAndRevokeAllRequireConfirmationAlertsWithLocalizedStrings() throws {
        let root = iosRootURL()
        let settings = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Settings/SettingsView.swift"), encoding: .utf8)
        XCTAssertTrue(settings.contains("@State private var showSignOutAlert = false"))
        XCTAssertTrue(settings.contains("@State private var showRevokeAllAlert = false"))
        XCTAssertTrue(settings.contains("showSignOutAlert = true"))
        XCTAssertTrue(settings.contains("showRevokeAllAlert = true"))
        XCTAssertTrue(settings.contains("settings.signOutConfirmTitle"))
        XCTAssertTrue(settings.contains("settings.revokeAllConfirmTitle"))
        XCTAssertTrue(settings.contains("settings.signOutConfirmPendingOne"))
        XCTAssertTrue(settings.contains("settings.signOutConfirmPendingMany"))
        XCTAssertTrue(settings.contains("settings.revokeAllConfirmPendingOne"))
        XCTAssertTrue(settings.contains("settings.revokeAllConfirmPendingMany"))

        let keys = [
            "settings.signOutConfirmTitle",
            "settings.signOutConfirmMessage",
            "settings.signOutConfirmPendingOne",
            "settings.signOutConfirmPendingMany",
            "settings.signOutConfirmAction",
            "settings.revokeAllConfirmTitle",
            "settings.revokeAllConfirmMessage",
            "settings.revokeAllConfirmPendingOne",
            "settings.revokeAllConfirmPendingMany",
            "settings.revokeAllConfirmAction",
        ]
        for key in keys {
            let enVal = L10n.t(key, language: .en)
            let deVal = L10n.t(key, language: .de)
            XCTAssertNotEqual(enVal, key, "Missing EN translation for \(key)")
            XCTAssertNotEqual(deVal, key, "Missing DE translation for \(key)")
            XCTAssertNotEqual(enVal, deVal, "Untranslated DE string for \(key)")
        }
        XCTAssertTrue(L10n.count("settings.signOutConfirmPendingMany", 4, language: .en).contains("4"))
        XCTAssertTrue(L10n.count("settings.signOutConfirmPendingMany", 4, language: .de).contains("4"))
        XCTAssertTrue(L10n.count("settings.revokeAllConfirmPendingMany", 3, language: .en).contains("3"))
        XCTAssertTrue(L10n.count("settings.revokeAllConfirmPendingMany", 3, language: .de).contains("3"))
    }
}

private final class Audit1210Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count: Int = 0
    func increment() { lock.lock(); count += 1; lock.unlock() }
    func value() -> Int { lock.lock(); defer { lock.unlock() }; return count }
}

private final class Audit1210RequestLog: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [String] = []
    func append(_ entry: String) { lock.lock(); entries.append(entry); lock.unlock() }
    func snapshot() -> [String] { lock.lock(); defer { lock.unlock() }; return entries }
}

private final class Audit1210HandlerBox: @unchecked Sendable {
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

private final class Audit1210MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1210HandlerBox()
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

private enum Audit1210UploadMode: Sendable {
    case fail(TonaAPIError)
}

private actor Audit1210UploadTransport: SyncTransportProtocol {
    private var mode: Audit1210UploadMode = .fail(TonaAPIError(statusCode: 503, code: "offline", message: "Offline"))

    func setMode(_ newMode: Audit1210UploadMode) {
        mode = newMode
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        SyncPushResponse(cursor: 0, results: [])
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        SyncPullResponse(cursor: cursor)
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        switch mode {
        case let .fail(error):
            throw error
        }
    }
}
