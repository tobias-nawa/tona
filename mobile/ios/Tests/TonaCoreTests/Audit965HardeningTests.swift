// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit965HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit965-\(UUID().uuidString)", isDirectory: true)
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit965MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit965MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    func testSignOutRevokesDeviceEndpointAndFallsBackToSession() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let recorded = Audit965RequestLog()

        Audit965MockURLProtocol.handlerBox.set { request in
            let method = request.httpMethod ?? ""
            let path = request.url.flatMap {
                URLComponents(url: $0, resolvingAgainstBaseURL: false)?.percentEncodedPath
            } ?? request.url?.path ?? ""
            recorded.append("\(method) \(path)")
            let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (resp, Data(#"{"ok":true}"#.utf8))
        }

        let pairedWithDevice = PairedSession(
            serverName: "Home",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=c1",
            transport: .lan,
            deviceToken: "tok-1",
            deviceID: "dev/42 alpha"
        )
        let client = TonaHTTPClient(pairedSession: pairedWithDevice, urlSession: makeMockSession())
        try await client.signOut()
        XCTAssertEqual(recorded.snapshot(), ["DELETE /api/devices/dev%2F42%20alpha"])

        for fallbackStatus in [404, 405] {
            recorded.clear()
            Audit965MockURLProtocol.handlerBox.set { request in
                let method = request.httpMethod ?? ""
                let path = request.url.flatMap {
                    URLComponents(url: $0, resolvingAgainstBaseURL: false)?.percentEncodedPath
                } ?? request.url?.path ?? ""
                recorded.append("\(method) \(path)")
                let code = path.hasPrefix("/api/devices/") ? fallbackStatus : 204
                let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: code, httpVersion: nil, headerFields: nil)!
                return (resp, Data())
            }
            try await client.signOut()
            XCTAssertEqual(
                recorded.snapshot(),
                ["DELETE /api/devices/dev%2F42%20alpha", "DELETE /api/session"],
                "HTTP \(fallbackStatus) on /api/devices/{id} must fall back to DELETE /api/session"
            )
        }

        recorded.clear()
        let legacySession = PairedSession(
            serverName: "Home",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=c2",
            transport: .lan
        )
        let legacyClient = TonaHTTPClient(pairedSession: legacySession, urlSession: makeMockSession())
        Audit965MockURLProtocol.handlerBox.set { request in
            let method = request.httpMethod ?? ""
            let path = request.url?.path ?? ""
            recorded.append("\(method) \(path)")
            let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: 204, httpVersion: nil, headerFields: nil)!
            return (resp, Data())
        }
        try await legacyClient.signOut()
        XCTAssertEqual(recorded.snapshot(), ["DELETE /api/session"])
    }

    func testLegacyCookieOnly401ClearsCredentialsAndFiresOnAuthRevokedOnce() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let legacy = PairedSession(
            serverName: "Studio",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=legacy-cookie",
            transport: .lan,
            deviceToken: nil,
            deviceID: nil
        )
        let sessionStore = InMemorySessionStore(initial: legacy)
        let counter = Audit965Counter()
        let client = TonaHTTPClient(
            pairedSession: legacy,
            urlSession: makeMockSession(),
            sessionStore: sessionStore,
            onAuthRevoked: { await counter.increment() }
        )

        Audit965MockURLProtocol.handlerBox.set { request in
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"signed_out","message":"Sign in again."}"#.utf8))
        }

        _ = try? await client.listModels()
        let firstCount = await counter.value()
        XCTAssertEqual(firstCount, 1)
        XCTAssertNil(sessionStore.load())
        XCTAssertEqual(client.currentSession.cookieHeader, "")

        _ = try? await client.listModels()
        let repeatCount = await counter.value()
        XCTAssertEqual(repeatCount, 1, "Repeat 401 after credentials are already cleared must not re-fire")
    }

    func testOfflineWorkspaceResetRemovesShareStagingAndPruneDeletesStaleDirs() async throws {
        let baseDir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: baseDir) }

        let store = OfflineWorkspaceStore(directoryURL: baseDir, cachePersistDebounceNanoseconds: 0)
        let stagingRoot = store.shareStagingDirectoryURL
        let staleDir = stagingRoot.appendingPathComponent("stale-batch", isDirectory: true)
        let activeDir = stagingRoot.appendingPathComponent("active-batch", isDirectory: true)
        let freshDir = stagingRoot.appendingPathComponent("fresh-batch", isDirectory: true)
        let fm = FileManager.default
        for dir in [staleDir, activeDir, freshDir] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            try Data("secret".utf8).write(to: dir.appendingPathComponent("doc.pdf"))
        }

        let now = Date()
        let twoHoursAgo = now.addingTimeInterval(-7200)
        try fm.setAttributes([.modificationDate: twoHoursAgo], ofItemAtPath: staleDir.path)
        try fm.setAttributes([.modificationDate: twoHoursAgo], ofItemAtPath: activeDir.path)
        try fm.setAttributes([.modificationDate: now], ofItemAtPath: freshDir.path)

        let removed = OfflineWorkspaceStore.pruneStaleShareStaging(
            baseDirectory: baseDir,
            excluding: activeDir,
            maxAge: 3600,
            now: now
        )
        XCTAssertEqual(removed, 1)
        XCTAssertFalse(fm.fileExists(atPath: staleDir.path))
        XCTAssertTrue(fm.fileExists(atPath: activeDir.path), "Excluded active staging dir must remain")
        XCTAssertTrue(fm.fileExists(atPath: freshDir.path), "Fresh staging dir must remain")

        try await store.reset()
        XCTAssertFalse(fm.fileExists(atPath: stagingRoot.path), "reset() must wipe share-staging/")
    }

    func testAppLockPolicyMirrorsRequireBiometricsIntoSharedDefaults() throws {
        let standardName = "tona.audit965.std.\(UUID().uuidString)"
        let sharedName = "tona.audit965.shared.\(UUID().uuidString)"
        let extStandardName = "tona.audit965.ext.\(UUID().uuidString)"
        let standard = try XCTUnwrap(UserDefaults(suiteName: standardName))
        let shared = try XCTUnwrap(UserDefaults(suiteName: sharedName))
        let extStandard = try XCTUnwrap(UserDefaults(suiteName: extStandardName))
        defer {
            standard.removePersistentDomain(forName: standardName)
            shared.removePersistentDomain(forName: sharedName)
            extStandard.removePersistentDomain(forName: extStandardName)
        }

        standard.set(true, forKey: AppLockPolicy.biometricsPreferenceKey)
        XCTAssertTrue(AppLockPolicy.loadAndSyncRequireBiometrics(standard: standard, shared: shared))
        XCTAssertTrue(AppLockPolicy.isBiometricsRequiredForExtension(shared: shared, standard: extStandard))

        AppLockPolicy.saveRequireBiometrics(false, standard: standard, shared: shared)
        XCTAssertFalse(standard.bool(forKey: AppLockPolicy.biometricsPreferenceKey))
        XCTAssertFalse(AppLockPolicy.isBiometricsRequiredForExtension(shared: shared, standard: extStandard))
    }

    func testIOSAppAndShareExtensionWiringInvariants() throws {
        let root = iosRootURL()
        let shareVC = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/ShareViewController.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(shareVC.contains("import LocalAuthentication"))
        XCTAssertTrue(shareVC.contains("AppLockPolicy.isBiometricsRequiredForExtension()"))
        XCTAssertTrue(shareVC.contains("deviceOwnerAuthentication"))
        XCTAssertTrue(shareVC.contains(".passcodeNotSet"))
        XCTAssertTrue(shareVC.contains("OfflineWorkspaceStore.pruneStaleShareStaging(excluding: stagingDirectory)"))

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appState.contains("AppLockPolicy.loadAndSyncRequireBiometrics()"))
        XCTAssertTrue(appState.contains("AppLockPolicy.saveRequireBiometrics(requireBiometrics)"))
        XCTAssertTrue(appState.contains("OfflineWorkspaceStore.pruneStaleShareStaging(baseDirectory: baseDir)"))

        let noteView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NoteDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(noteView.contains("@Environment(\\.scenePhase)"))
        XCTAssertTrue(noteView.contains("commitPendingEdit(exitEditing: false)"))

        let todoView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Todos/TodoDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(todoView.contains("@Environment(\\.scenePhase)"))
        XCTAssertTrue(todoView.contains("saveTitle(normalizeField: false)"))
    }
}

private actor Audit965Counter {
    private var count: Int = 0
    func increment() { count += 1 }
    func value() -> Int { count }
}

private final class Audit965RequestLog: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [String] = []

    func append(_ entry: String) {
        lock.lock()
        entries.append(entry)
        lock.unlock()
    }

    func clear() {
        lock.lock()
        entries.removeAll()
        lock.unlock()
    }

    func snapshot() -> [String] {
        lock.lock()
        defer { lock.unlock() }
        return entries
    }
}

private final class Audit965HandlerBox: @unchecked Sendable {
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

private final class Audit965MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit965HandlerBox()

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
