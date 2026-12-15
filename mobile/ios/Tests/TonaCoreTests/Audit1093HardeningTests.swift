// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1093HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1093-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1093MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1093MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    func testVerifySessionReturnsFalseOnlyOnTonaJSON401AndThrowsOn403AndTransientErrors() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(
            serverName: "Studio Mac",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=valid-cookie",
            transport: .lan,
            deviceToken: "dev-tok-1093",
            deviceID: "dev-1093"
        )
        let sessionStore = InMemorySessionStore(initial: session)
        let client = TonaHTTPClient(
            pairedSession: session,
            urlSession: makeMockSession(),
            sessionStore: sessionStore
        )

        for status in [200, 204] {
            Audit1093MockURLProtocol.handlerBox.set { request in
                let headers = status == 200 ? ["Content-Type": "application/json"] : nil
                let body = status == 200 ? Data(#"{"ok":true}"#.utf8) : Data()
                let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: status, httpVersion: nil, headerFields: headers)!
                return (resp, body)
            }
            let ok = try await client.verifySession()
            XCTAssertTrue(ok, "Expected HTTP \(status) to verify session")
            XCTAssertNotNil(sessionStore.load())
        }

        for status in [302, 404, 429, 500, 502, 503] {
            Audit1093MockURLProtocol.handlerBox.set { request in
                let headers = status == 302 ? ["Location": "http://captive.local/login"] : nil
                let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: status, httpVersion: nil, headerFields: headers)!
                return (resp, Data(#"{"error":"transient"}"#.utf8))
            }
            do {
                _ = try await client.verifySession()
                XCTFail("Expected HTTP \(status) to throw TonaAPIError instead of returning false")
            } catch let apiError as TonaAPIError {
                XCTAssertEqual(apiError.statusCode, status)
                if status == 302 {
                    XCTAssertEqual(apiError.code, "redirect_blocked")
                }
            }
            XCTAssertNotNil(sessionStore.load(), "Transient HTTP \(status) must preserve stored session")
        }

        // Initial tokenless pairing remains fail-closed when verifySession throws on 503.
        Audit1093MockURLProtocol.handlerBox.set { request in
            let resp = HTTPURLResponse(url: request.url ?? baseURL, statusCode: 503, httpVersion: nil, headerFields: nil)!
            return (resp, Data(#"{"error":"unavailable"}"#.utf8))
        }
        do {
            _ = try await PairingPolicy.verifyPairing(rawURL: baseURL.absoluteString, urlSession: makeMockSession())
            XCTFail("Expected tokenless pairing to stay fail-closed on HTTP 503")
        } catch let err as PairingURLError {
            XCTAssertEqual(err, .unverifiedSession)
        }

        // HTTP 403 must throw TonaAPIError and preserve the stored session.
        let store403 = InMemorySessionStore(initial: session)
        let client403 = TonaHTTPClient(
            pairedSession: session,
            urlSession: makeMockSession(),
            sessionStore: store403
        )
        Audit1093MockURLProtocol.handlerBox.set { request in
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: 403,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json; charset=utf-8"]
            )!
            return (resp, Data(#"{"error":"forbidden","message":"Forbidden"}"#.utf8))
        }
        do {
            _ = try await client403.verifySession()
            XCTFail("Expected HTTP 403 to throw TonaAPIError instead of returning false")
        } catch let apiError as TonaAPIError {
            XCTAssertEqual(apiError.statusCode, 403)
            XCTAssertFalse(apiError.isServerAuthRevocation)
        }
        XCTAssertNotNil(store403.load(), "HTTP 403 must preserve stored session")

        for errorCode in ["signed_out", "bad_token"] {
            let authStore = InMemorySessionStore(initial: session)
            let authClient = TonaHTTPClient(
                pairedSession: session,
                urlSession: makeMockSession(),
                sessionStore: authStore
            )
            Audit1093MockURLProtocol.handlerBox.set { request in
                let resp = HTTPURLResponse(
                    url: request.url ?? baseURL,
                    statusCode: 401,
                    httpVersion: nil,
                    headerFields: ["Content-Type": "application/json; charset=utf-8"]
                )!
                return (resp, Data(#"{"error":"\#(errorCode)","message":"Revoked"}"#.utf8))
            }
            let ok = try await authClient.verifySession()
            XCTAssertFalse(ok, "Expected Tona JSON 401 (\(errorCode)) to return false")
        }
    }

    func testShareUploadPolicyAbortsOfflineEnqueueWhenSessionClearedOrSwitched() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let urlA = try XCTUnwrap(URL(string: "http://192.168.1.10:8667"))
        let urlB = try XCTUnwrap(URL(string: "http://192.168.1.20:8667"))
        let sessionA = PairedSession(serverName: "Host A", baseURL: urlA, cookieHeader: "c=a", transport: .lan, deviceToken: "ta", deviceID: "dev-a")
        let sessionB = PairedSession(serverName: "Host B", baseURL: urlB, cookieHeader: "c=b", transport: .lan, deviceToken: "tb", deviceID: "dev-b")

        let offlineStore = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await offlineStore.seedIfEmpty(
            todos: [TodoItem(id: "t-b", title: "Host B task")],
            notes: [],
            documents: [],
            chats: []
        )

        // 1. Signed-out sessionStore aborts offline enqueue and deletes staged file.
        let clearedStore = InMemorySessionStore(initial: nil)
        let fileSignedOut = dir.appendingPathComponent("signed-out.pdf")
        try Data("secret-a".utf8).write(to: fileSignedOut)
        let signedOutSummary = await ShareUploadPolicy.processBatch(
            items: [ShareUploadBatchItem(fileURL: fileSignedOut, filename: "signed-out.pdf", mimeType: "application/pdf")],
            unauthorizedMessage: "Session changed",
            baseDirectory: dir,
            offlineStore: offlineStore,
            sessionStore: clearedStore,
            expectedSession: sessionA
        ) { _ in
            throw TonaAPIError(statusCode: 503, code: "http_503", message: "Offline")
        }
        XCTAssertTrue(signedOutSummary.authRevoked)
        XCTAssertEqual(signedOutSummary.queuedCount, 0)
        XCTAssertEqual(signedOutSummary.lastError, "Session changed")
        XCTAssertFalse(FileManager.default.fileExists(atPath: fileSignedOut.path))

        // 2. Switched host aborts offline enqueue without touching Host B store or share-inbox.
        let switchedStore = InMemorySessionStore(initial: sessionB)
        let fileSwitched = dir.appendingPathComponent("switched.pdf")
        try Data("secret-a-2".utf8).write(to: fileSwitched)
        let switchedSummary = await ShareUploadPolicy.processBatch(
            items: [ShareUploadBatchItem(fileURL: fileSwitched, filename: "switched.pdf", mimeType: "application/pdf")],
            unauthorizedMessage: "Session changed",
            baseDirectory: dir,
            offlineStore: offlineStore,
            sessionStore: switchedStore,
            expectedSession: sessionA
        ) { _ in
            throw URLError(.notConnectedToInternet)
        }
        XCTAssertTrue(switchedSummary.authRevoked)
        XCTAssertEqual(switchedSummary.queuedCount, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: fileSwitched.path))
        XCTAssertEqual(switchedStore.load()?.serverName, "Host B")
        let todosAfterSwitch = await offlineStore.activeTodos()
        XCTAssertEqual(todosAfterSwitch.map(\.id), ["t-b"])
        let drainedForB = try await offlineStore.drainShareInbox(expectedOrigin: "http://192.168.1.20:8667", expectedDeviceID: "dev-b")
        XCTAssertTrue(drainedForB.isEmpty)

        // 3. Matching session stamps targetOrigin and targetDeviceID into share-inbox.
        let matchingStore = InMemorySessionStore(initial: sessionA)
        let fileValid = dir.appendingPathComponent("valid-a.pdf")
        try Data("valid-a".utf8).write(to: fileValid)
        let queuedSummary = await ShareUploadPolicy.processBatch(
            items: [ShareUploadBatchItem(fileURL: fileValid, filename: "valid-a.pdf", mimeType: "application/pdf")],
            unauthorizedMessage: "Session changed",
            baseDirectory: dir,
            offlineStore: offlineStore,
            sessionStore: matchingStore,
            expectedSession: sessionA
        ) { _ in
            throw URLError(.timedOut)
        }
        XCTAssertFalse(queuedSummary.authRevoked)
        XCTAssertEqual(queuedSummary.queuedCount, 1)
        let drainedForA = try await offlineStore.drainShareInbox(expectedOrigin: "http://192.168.1.10:8667", expectedDeviceID: "dev-a")
        XCTAssertEqual(drainedForA.map(\.filename), ["valid-a.pdf"])
    }

    func testDrainShareInboxDropsMismatchedAndUntaggedItemsAndDemoNeverDrains() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        XCTAssertThrowsError(
            try ShareInbox.enqueueData(Data("x".utf8), filename: "no-origin.pdf", targetOrigin: "   ", baseDirectory: dir)
        ) { error in
            XCTAssertEqual(error as? ShareInboxError, .missingTargetOrigin)
        }

        let metaKeep = try ShareInbox.enqueueData(
            Data("for-a".utf8),
            filename: "keep-a.pdf",
            mimeType: "application/pdf",
            targetOrigin: "HTTP://192.168.1.10:8667/",
            targetDeviceID: "dev-a",
            baseDirectory: dir
        )
        _ = try ShareInbox.enqueueData(
            Data("for-b".utf8),
            filename: "drop-b.pdf",
            mimeType: "application/pdf",
            targetOrigin: "http://192.168.1.20:8667",
            targetDeviceID: "dev-b",
            baseDirectory: dir
        )
        _ = try ShareInbox.enqueueData(
            Data("for-other-dev".utf8),
            filename: "drop-dev.pdf",
            mimeType: "application/pdf",
            targetOrigin: "http://192.168.1.10:8667",
            targetDeviceID: "dev-stale",
            baseDirectory: dir
        )

        // Write a legacy untagged metadata JSON + payload directly to verify fail-closed purge.
        let inboxDir = ShareInbox.directoryURL(baseDirectory: dir)
        let legacyID = UUIDv7.generate()
        try Data("legacy-untagged".utf8).write(to: inboxDir.appendingPathComponent("\(legacyID).bin"))
        let legacyMeta = ShareInboxItemMetadata(
            id: legacyID,
            filename: "legacy.pdf",
            mimeType: "application/pdf",
            payloadFileName: "\(legacyID).bin",
            byteCount: 15
        )
        let legacyJSON = try TonaJSONCoding.makeEncoder().encode(legacyMeta)
        try legacyJSON.write(to: inboxDir.appendingPathComponent("\(legacyID).json"))

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        // Demo / signed-out SyncEngine (transport == nil) must never drain share-inbox.
        let demoEngine = SyncEngine(store: store, transport: nil, initialOffline: false)
        let demoDrained = await demoEngine.drainShareInbox()
        XCTAssertTrue(demoDrained.isEmpty)
        _ = await demoEngine.syncNow()
        let pendingAfterDemo = await store.pendingUploads()
        XCTAssertTrue(pendingAfterDemo.isEmpty)

        // Paired Host A drain ingests only matching targetOrigin + targetDeviceID and deletes all others.
        let ingested = try await store.drainShareInbox(expectedOrigin: "http://192.168.1.10:8667", expectedDeviceID: "dev-a")
        XCTAssertEqual(ingested.map(\.id), [metaKeep.id])
        XCTAssertEqual(ingested.map(\.filename), ["keep-a.pdf"])
        let remainingInbox = try FileManager.default.contentsOfDirectory(atPath: inboxDir.path)
        XCTAssertTrue(remainingInbox.isEmpty, "Mismatched and untagged inbox items must be purged: \(remainingInbox)")
    }

    func testEvictChatAndEvictNoteRespectStoreGeneration() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let chat = ChatDetail(id: "chat-404", title: "Gone chat", messages: [ChatMessage(role: "user", content: "hi")])
        let widget = CanvasWidget(id: "w-1", type: "text", title: "Widget", content: CanvasContent(text: "body"))
        let note = CachedNote(path: "work/spec.md", name: "Spec", text: "Secret body", rev: "4", syncRev: 4, bodyLoaded: true)
        try await store.seedIfEmpty(
            todos: [],
            notes: [note],
            documents: [],
            chats: [chat.meta],
            chatDetails: [chat],
            widgets: [chat.id: [widget]]
        )

        let gen = await store.storeGeneration
        try await store.evictChat(id: "chat-404", expectedStoreGeneration: gen + 1)
        try await store.evictNote(path: "work/spec.md", expectedStoreGeneration: gen + 1)
        let chatStillCached = await store.cachedChatDetail(id: "chat-404")
        let noteStillCached = await store.cachedNotePage(path: "work/spec.md")
        XCTAssertNotNil(chatStillCached)
        XCTAssertNotNil(noteStillCached)

        try await store.evictChat(id: "chat-404", expectedStoreGeneration: gen)
        let chatsAfter = await store.cachedChats()
        let detailAfter = await store.cachedChatDetail(id: "chat-404")
        let widgetsAfter = await store.cachedCanvasWidgets(chatID: "chat-404")
        XCTAssertTrue(chatsAfter.isEmpty)
        XCTAssertNil(detailAfter)
        XCTAssertTrue(widgetsAfter.isEmpty)

        try await store.evictNote(path: "work/spec.md#L12", expectedStoreGeneration: gen)
        let noteAfter = await store.cachedNotePage(path: "work/spec.md")
        let nodesAfter = await store.cachedNoteNodes()
        XCTAssertNil(noteAfter)
        XCTAssertTrue(nodesAfter.isEmpty)
    }

    func testRejectedNoteSaveInvalidatesCachedNoteAndSurfacesSyncError() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.seedIfEmpty(
            todos: [],
            notes: [
                CachedNote(path: "ops/plan.md", name: "Plan", text: "Server v3", rev: "r3", syncRev: 3, contentRev: "r3", bodyLoaded: true),
            ],
            documents: [],
            chats: []
        )
        try await store.applyPullDelta(SyncPullResponse(cursor: 3, epoch: "ep-1093"))

        _ = try await store.saveNoteOffline(path: "ops/plan.md", name: "Plan", text: "Rejected draft", baseRev: "r3", syncRev: 3)
        let transport = Audit1093RejectingSyncTransport(reason: "could not save note")
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)

        let snap = await engine.syncNow()
        XCTAssertEqual(snap.syncState, .error("could not save note"))
        XCTAssertEqual(snap.rejectedOpsCount, 1)
        XCTAssertEqual(snap.lastRejectedMessage, "could not save note")

        let needsFetch = await store.noteNeedsRemoteFetch(path: "ops/plan.md")
        XCTAssertTrue(needsFetch, "Rejected note save must invalidate cached body for reload")
        let cachedOpt = await store.cachedNote(path: "ops/plan.md")
        let cached = try XCTUnwrap(cachedOpt)
        XCTAssertEqual(cached.text, "")
        XCTAssertFalse(cached.bodyLoaded)
        XCTAssertEqual(cached.syncRev, 0)

        // When a newer pending .noteSave remains for the same path, rejecting an older op must keep the newer draft.
        try await store.cacheNotePage(NotePage(path: "ops/plan.md", name: "Plan", text: "Server v4", rev: "r4", syncRev: 4))
        let (_, firstOp) = try await store.saveNoteOffline(path: "ops/plan.md", name: "Plan", text: "Draft 1", baseRev: "r4", syncRev: 4)
        await store.setInFlightOutboxOpIDs([firstOp.opID])
        _ = try await store.saveNoteOffline(path: "ops/plan.md", name: "Plan", text: "Draft 2", baseRev: "r4", syncRev: 4)
        _ = try await store.recordPushResults(SyncPushResponse(results: [
            SyncPushResultItem(opID: firstOp.opID, status: "rejected", entityID: "ops/plan.md", message: "stale"),
        ]))
        let preserved = await store.cachedNote(path: "ops/plan.md")
        XCTAssertEqual(preserved?.text, "Draft 2")
        XCTAssertEqual(preserved?.bodyLoaded, true)
    }

    func testAudit1093AppAndShareExtensionWiringInvariants() throws {
        let root = iosRootURL()

        let authCoord = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"), encoding: .utf8)
        let resetRange = try XCTUnwrap(authCoord.range(of: "try? await offlineStore.reset()"))
        let saveRange = try XCTUnwrap(authCoord.range(of: "try sessionStore.save(session)"))
        let betweenResetAndSave = String(authCoord[resetRange.upperBound..<saveRange.lowerBound])
        XCTAssertTrue(betweenResetAndSave.contains("if let shouldCommit, !shouldCommit()"))

        let appState = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"), encoding: .utf8)
        XCTAssertFalse(appState.contains("_ = beginSessionTransition()"))
        let signOutStart = try XCTUnwrap(appState.range(of: "public func signOut(revokeAll: Bool) async"))
        let signOutEnd = try XCTUnwrap(appState.range(of: "public func setManualOffline(", range: signOutStart.upperBound..<appState.endIndex))
        let signOutSlice = String(appState[signOutStart.lowerBound..<signOutEnd.lowerBound])
        let authSignOutPos = try XCTUnwrap(signOutSlice.range(of: "await auth.signOut("))
        let signOutOnboardingPos = try XCTUnwrap(signOutSlice.range(of: "auth.showOnboarding = true"))
        XCTAssertLessThan(authSignOutPos.lowerBound, signOutOnboardingPos.lowerBound)
        XCTAssertTrue(signOutSlice.contains("let token = beginSessionTransition()"))
        XCTAssertGreaterThanOrEqual(signOutSlice.components(separatedBy: "guard sessionTransitionToken == token else { return }").count - 1, 4)

        let revokedStart = try XCTUnwrap(appState.range(of: "private func handleAuthRevoked() async"))
        let revokedSlice = String(appState[revokedStart.lowerBound...])
        let clearRevokedPos = try XCTUnwrap(revokedSlice.range(of: "await auth.clearRevokedSession(offlineStore: offlineStore)"))
        let revokedOnboardingPos = try XCTUnwrap(revokedSlice.range(of: "auth.showOnboarding = true"))
        XCTAssertLessThan(clearRevokedPos.lowerBound, revokedOnboardingPos.lowerBound)
        XCTAssertTrue(revokedSlice.contains("let token = beginSessionTransition()"))
        XCTAssertGreaterThanOrEqual(revokedSlice.components(separatedBy: "guard sessionTransitionToken == token else { return }").count - 1, 4)

        let chatVM = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"), encoding: .utf8)
        XCTAssertGreaterThanOrEqual(chatVM.components(separatedBy: "offlineStore.evictChat(id:").count - 1, 2)
        XCTAssertGreaterThanOrEqual(chatVM.components(separatedBy: "apiError.statusCode == 403 || apiError.statusCode == 404").count - 1, 2)

        let workspaceVM = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"), encoding: .utf8)
        XCTAssertTrue(workspaceVM.contains("offlineStore.evictNoteUnlessUnsaved(path: cleanPath, expectedStoreGeneration: storeGen)"))
        XCTAssertTrue(workspaceVM.contains("apiError.statusCode == 403 || apiError.statusCode == 404"))

        let shareVC = try String(contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/ShareViewController.swift"), encoding: .utf8)
        XCTAssertGreaterThanOrEqual(shareVC.components(separatedBy: "ShareUploadPolicy.sessionMatches(").count - 1, 2)
        XCTAssertTrue(shareVC.contains("abortForSessionChange()"))

        let syncCoord = try String(contentsOf: root.appendingPathComponent("Sources/TonaApp/State/SyncCoordinator.swift"), encoding: .utf8)
        XCTAssertTrue(syncCoord.contains("guard !isDemoMode else { return }"))
    }
}

private final class Audit1093RejectingSyncTransport: SyncTransportProtocol, Sendable {
    private let reason: String

    init(reason: String) {
        self.reason = reason
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        let results = request.ops.map { op in
            SyncPushResultItem(opID: op.opID, status: "rejected", entityID: op.entityID, message: reason)
        }
        return SyncPushResponse(cursor: 10, results: results)
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        SyncPullResponse(cursor: max(cursor, 10), epoch: epoch ?? "ep-1093")
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        throw URLError(.unsupportedURL)
    }
}

private final class Audit1093HandlerBox: @unchecked Sendable {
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

private final class Audit1093MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1093HandlerBox()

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
