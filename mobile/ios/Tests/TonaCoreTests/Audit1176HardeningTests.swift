// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Audit1176HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit1176-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeMockSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Audit1176MockURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    override func tearDown() {
        Audit1176MockURLProtocol.handlerBox.set(nil)
        super.tearDown()
    }

    func testSyncPushResultDuplicateWithConflictCopyClassification() throws {
        let decoder = TonaJSONCoding.makeDecoder()

        let dupConflictJSON = Data(
            #"{"op_id":"op-dup-conflict","status":"duplicate","entity_id":"notes/plan.md","conflict_path":"notes/plan (Offline conflict).md","note_rev":5,"error":""}"#.utf8
        )
        let dupConflict = try decoder.decode(SyncPushResultItem.self, from: dupConflictJSON)
        XCTAssertTrue(dupConflict.isConflictCopy)
        XCTAssertFalse(dupConflict.isAppliedOrDuplicate)
        XCTAssertTrue(dupConflict.isCompleted)
        XCTAssertFalse(dupConflict.isRejected)
        XCTAssertEqual(dupConflict.conflictCopy, "notes/plan (Offline conflict).md")
        XCTAssertEqual(dupConflict.resolvedNoteSyncRev, 5)

        let dupAppliedJSON = Data(
            #"{"op_id":"op-dup-ok","status":"duplicate","entity_id":"notes/plan.md","conflict_path":"","note_rev":5,"error":""}"#.utf8
        )
        let dupApplied = try decoder.decode(SyncPushResultItem.self, from: dupAppliedJSON)
        XCTAssertFalse(dupApplied.isConflictCopy)
        XCTAssertTrue(dupApplied.isAppliedOrDuplicate)
        XCTAssertTrue(dupApplied.isCompleted)
        XCTAssertNil(dupApplied.conflictCopy)

        let directEmpty = SyncPushResultItem(opID: "op-e", status: "duplicate", entityID: "notes/plan.md", noteRev: 5, conflictCopy: "")
        XCTAssertFalse(directEmpty.isConflictCopy)
        XCTAssertTrue(directEmpty.isAppliedOrDuplicate)

        let directConflict = SyncPushResultItem(opID: "op-c", status: "conflict_copy", entityID: "notes/plan.md", noteRev: 5, conflictCopy: "notes/plan (conflict).md")
        XCTAssertTrue(directConflict.isConflictCopy)
        XCTAssertFalse(directConflict.isAppliedOrDuplicate)
        XCTAssertTrue(directConflict.isCompleted)

        let applied = SyncPushResultItem(opID: "op-ok", status: "applied", entityID: "notes/plan.md", noteRev: 4)
        XCTAssertFalse(applied.isConflictCopy)
        XCTAssertTrue(applied.isAppliedOrDuplicate)
        XCTAssertTrue(applied.isCompleted)
    }

    func testDuplicateConflictCopyInvalidatesSingleDraftCache() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.cacheNotePage(
            NotePage(path: "notes/plan.md", name: "Plan", text: "Base rev 3", rev: "3", syncRev: 3)
        )
        let (_, op) = try await store.saveNoteOffline(
            path: "notes/plan.md",
            name: "Plan",
            text: "Stale offline draft",
            baseRev: "3",
            syncRev: 3
        )

        let replayResult = SyncPushResultItem(
            opID: op.opID,
            status: "duplicate",
            entityID: "notes/plan.md",
            rev: "5",
            noteRev: 5,
            conflictCopy: "notes/plan (Offline conflict 1).md"
        )
        let notices = try await store.recordPushResults(SyncPushResponse(results: [replayResult]))
        XCTAssertEqual(notices.count, 1)
        XCTAssertEqual(notices.first?.originalPath, "notes/plan.md")
        XCTAssertEqual(notices.first?.conflictCopyPath, "notes/plan (Offline conflict 1).md")

        let remainingOutbox = await store.outbox()
        XCTAssertTrue(remainingOutbox.isEmpty)

        let cached = await store.cachedNote(path: "notes/plan.md")
        XCTAssertEqual(cached?.text, "")
        XCTAssertEqual(cached?.syncRev, 0)
        XCTAssertEqual(cached?.contentRev, "")
        XCTAssertEqual(cached?.bodyLoaded, false)

        let needsFetch = await store.noteNeedsRemoteFetch(path: "notes/plan.md")
        XCTAssertTrue(needsFetch)
    }

    func testRetriedConflictCopyDuplicateDoesNotRebaseFollowUpOrOverwriteDesktop() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.cacheNotePage(
            NotePage(path: "notes/plan.md", name: "Plan", text: "Base rev 3", rev: "3", syncRev: 3)
        )
        try await store.applyPullDelta(SyncPullResponse(cursor: 3, epoch: "ep-1176"))
        let (_, op1) = try await store.saveNoteOffline(
            path: "notes/plan.md", name: "Plan", text: "Offline draft 1", baseRev: "3", syncRev: 3
        )
        // Mark op1 in-flight so a concurrent follow-up edit queues as op2 behind it.
        _ = await store.beginPushBatch()
        let (_, op2) = try await store.saveNoteOffline(
            path: "notes/plan.md", name: "Plan", text: "Offline draft 2", baseRev: "3", syncRev: 3
        )
        await store.setInFlightOutboxOpIDs([])

        let queued = await store.outbox()
        XCTAssertEqual(queued.map(\.opID), [op1.opID, op2.opID])
        XCTAssertEqual(queued.map(\.baseRev), [3, 3])

        let transport = Audit1176ConflictReplayTransport(
            serverNoteText: "Desktop rev 5 content",
            serverNoteRev: 5,
            dropFirstPushResponse: true
        )
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)

        // First sync drops the conflict_copy response after the server records idempotency.
        let failedSnap = await engine.syncNow()
        if case .error = failedSnap.syncState {
            // Expected transient network drop.
        } else {
            XCTFail("Expected dropped response to surface error state, got \(failedSnap.syncState)")
        }

        // Retry receives status="duplicate" with conflict_path and note_rev=5 for op1,
        // must not rebase op2 onto rev 5, and must preserve desktop rev 5 content.
        let retriedSnap = await engine.syncNow()
        XCTAssertEqual(retriedSnap.syncState, .synced)
        XCTAssertEqual(retriedSnap.pendingOpsCount, 0)
        XCTAssertEqual(retriedSnap.conflictNotices.count, 2)

        let pushedBaseRevs = await transport.pushedBaseRevs
        XCTAssertEqual(pushedBaseRevs, [3, 3, 3])

        let serverText = await transport.serverNoteText
        let serverRev = await transport.serverNoteRev
        XCTAssertEqual(serverText, "Desktop rev 5 content")
        XCTAssertEqual(serverRev, 5)

        let cachedAfter = await store.cachedNote(path: "notes/plan.md")
        XCTAssertEqual(cachedAfter?.text, "")
        XCTAssertEqual(cachedAfter?.syncRev, 0)
        XCTAssertEqual(cachedAfter?.bodyLoaded, false)
        let needsFetchAfter = await store.noteNeedsRemoteFetch(path: "notes/plan.md")
        XCTAssertTrue(needsFetchAfter)
    }

    func testCanvasWidgetLocalScopeDecodingAndHelpers() throws {
        let decoder = TonaJSONCoding.makeDecoder()
        let encoder = TonaJSONCoding.makeEncoder()

        let localContentJSON = Data(
            #"{"id":"w-local-flag","type":"text","title":"Private","content":{"text":"secret","local":true},"rev":1}"#.utf8
        )
        let localFlagWidget = try decoder.decode(CanvasWidget.self, from: localContentJSON)
        XCTAssertEqual(localFlagWidget.content.local, true)
        XCTAssertNil(localFlagWidget.scope)
        XCTAssertTrue(localFlagWidget.isLocalScope)

        let localScopeJSON = Data(
            #"{"id":"w-local-scope","type":"text","title":"Private Scope","scope":"LOCAL","content":{"text":"secret"},"rev":1}"#.utf8
        )
        let localScopeWidget = try decoder.decode(CanvasWidget.self, from: localScopeJSON)
        XCTAssertEqual(localScopeWidget.scope, "LOCAL")
        XCTAssertTrue(localScopeWidget.isLocalScope)

        let sharedJSON = Data(
            #"{"id":"w-shared","type":"text","title":"Shared","content":{"text":"public","local":false},"rev":2}"#.utf8
        )
        let sharedWidget = try decoder.decode(CanvasWidget.self, from: sharedJSON)
        XCTAssertEqual(sharedWidget.content.local, false)
        XCTAssertFalse(sharedWidget.isLocalScope)

        let defaultWidget = CanvasWidget(id: "w-def", type: "text", title: "Default", content: CanvasContent(text: "ok"))
        XCTAssertNil(defaultWidget.content.local)
        XCTAssertNil(defaultWidget.scope)
        XCTAssertFalse(defaultWidget.isLocalScope)

        let roundTripped = try decoder.decode(CanvasWidget.self, from: try encoder.encode(localFlagWidget))
        XCTAssertEqual(roundTripped, localFlagWidget)
        XCTAssertTrue(roundTripped.isLocalScope)
    }

    func testHTTPClientFiltersLocalScopeCanvasWidgets() async throws {
        let baseURL = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let session = PairedSession(
            serverName: "Home Host",
            baseURL: baseURL,
            cookieHeader: "tona_app_8667=ok",
            transport: .lan,
            deviceToken: "tok-1176",
            deviceID: "dev-1176"
        )
        let client = TonaHTTPClient(
            pairedSession: session,
            urlSession: makeMockSession(),
            sessionStore: InMemorySessionStore(initial: session)
        )

        Audit1176MockURLProtocol.handlerBox.set { request in
            let body = #"""
            {
              "widgets": [
                {"id":"w-shared","type":"text","title":"Shared","content":{"text":"ok"},"rev":1},
                {"id":"w-local-content","type":"text","title":"Local Content","content":{"text":"secret","local":true},"rev":1},
                {"id":"w-local-scope","type":"text","title":"Local Scope","scope":"local","content":{"text":"secret"},"rev":1}
              ]
            }
            """#
            let resp = HTTPURLResponse(
                url: request.url ?? baseURL,
                statusCode: 200,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json"]
            )!
            return (resp, Data(body.utf8))
        }

        let fetched = try await client.listCanvasWidgets(chatID: "chat-1")
        XCTAssertEqual(fetched.map(\.id), ["w-shared"])
    }

    func testOfflineStoreFiltersLocalScopeCanvasWidgets() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let shared = CanvasWidget(id: "w-shared", type: "text", title: "Shared", content: CanvasContent(text: "ok"))
        let localFlag = CanvasWidget(id: "w-flag", type: "text", title: "Local Flag", content: CanvasContent(text: "secret", local: true))
        let localScope = CanvasWidget(id: "w-scope", type: "text", title: "Local Scope", content: CanvasContent(text: "secret"), scope: "local")

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.seedIfEmpty(
            todos: [],
            notes: [],
            documents: [],
            chats: [
                ChatMeta(id: "chat-1", title: "Shared Chat"),
                ChatMeta(id: "chat-local", title: "Local Chat", scope: "local"),
            ],
            chatDetails: [
                ChatDetail(id: "chat-1", title: "Shared Chat"),
                ChatDetail(id: "chat-local", title: "Local Chat", scope: "local"),
            ],
            widgets: ["chat-1": [shared, localFlag, localScope], "chat-local": [shared]]
        )

        let seeded = await store.cachedCanvasWidgets(chatID: "chat-1")
        XCTAssertEqual(seeded.map(\.id), ["w-shared"])
        let seededLocalChat = await store.cachedCanvasWidgets(chatID: "chat-local")
        XCTAssertTrue(seededLocalChat.isEmpty)

        try await store.cacheChatDetail(
            ChatDetail(id: "chat-1", title: "Shared Chat"),
            widgets: [shared, localFlag, localScope]
        )
        let rawState = await store.currentState()
        XCTAssertEqual(rawState.canvasWidgets["chat-1"]?.map(\.id), ["w-shared"])

        // Legacy persisted workspace-state.json containing local widgets must be filtered on read.
        let legacyDir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: legacyDir) }
        let legacyState = OfflineWorkspaceState(
            chats: [ChatMeta(id: "chat-legacy", title: "Legacy Chat")],
            chatDetails: ["chat-legacy": ChatDetail(id: "chat-legacy", title: "Legacy Chat")],
            canvasWidgets: ["chat-legacy": [shared, localFlag, localScope]]
        )
        let encodedLegacy = try TonaJSONCoding.makeEncoder().encode(legacyState)
        try encodedLegacy.write(to: legacyDir.appendingPathComponent("workspace-state.json"))

        let legacyStore = OfflineWorkspaceStore(directoryURL: legacyDir, cachePersistDebounceNanoseconds: 0)
        let legacyWidgets = await legacyStore.cachedCanvasWidgets(chatID: "chat-legacy")
        XCTAssertEqual(legacyWidgets.map(\.id), ["w-shared"])
    }

    func testChatViewModelLocalCanvasWidgetFilterInvariants() throws {
        let root = iosRootURL()
        let chatVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"),
            encoding: .utf8
        )

        let selectStart = try XCTUnwrap(chatVM.range(of: "public func selectChat("))
        let startNewChatStart = try XCTUnwrap(
            chatVM.range(of: "public func startNewChat()", range: selectStart.upperBound..<chatVM.endIndex)
        )
        let selectSlice = String(chatVM[selectStart.lowerBound..<startNewChatStart.lowerBound])
        XCTAssertTrue(selectSlice.contains("listCanvasWidgets(chatID: id)"))
        XCTAssertTrue(selectSlice.contains(".filter { !$0.isLocalScope }"))

        let refreshStart = try XCTUnwrap(chatVM.range(of: "private func refreshAfterStream("))
        let handleStreamStart = try XCTUnwrap(
            chatVM.range(of: "private func handleStreamEvent(", range: refreshStart.upperBound..<chatVM.endIndex)
        )
        let refreshSlice = String(chatVM[refreshStart.lowerBound..<handleStreamStart.lowerBound])
        XCTAssertTrue(refreshSlice.contains("listCanvasWidgets(chatID: chatID)"))
        XCTAssertTrue(refreshSlice.contains(".filter { !$0.isLocalScope }"))
    }

    func testBackgroundLockPolicyAndSwitchServerBiometricInvariants() throws {
        XCTAssertTrue(
            AppLockPolicy.shouldLockOnBackground(hasActivePairedSession: true, requireBiometrics: true, isUITesting: false)
        )
        XCTAssertFalse(
            AppLockPolicy.shouldLockOnBackground(hasActivePairedSession: false, requireBiometrics: true, isUITesting: false)
        )
        XCTAssertFalse(
            AppLockPolicy.shouldLockOnBackground(hasActivePairedSession: true, requireBiometrics: false, isUITesting: false)
        )
        XCTAssertFalse(
            AppLockPolicy.shouldLockOnBackground(hasActivePairedSession: true, requireBiometrics: true, isUITesting: true)
        )

        let root = iosRootURL()
        let companion = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/TonaCompanionApp.swift"),
            encoding: .utf8
        )
        let bgStart = try XCTUnwrap(companion.range(of: "if newPhase == .background"))
        let activeStart = try XCTUnwrap(
            companion.range(of: "else if newPhase == .active", range: bgStart.upperBound..<companion.endIndex)
        )
        let bgSlice = String(companion[bgStart.lowerBound..<activeStart.lowerBound])
        XCTAssertFalse(bgSlice.contains("showOnboarding"))
        XCTAssertTrue(bgSlice.contains("AppLockPolicy.shouldLockOnBackground("))
        XCTAssertTrue(bgSlice.contains("hasActivePairedSession: appState.hasActivePairedSession"))
        XCTAssertTrue(bgSlice.contains("requireBiometrics: appState.requireBiometrics"))
        XCTAssertTrue(bgSlice.contains("isUITesting: appState.isUITesting"))

        let authCoord = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AuthCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(authCoord.contains("public var hasActivePairedSession: Bool {\n        !isDemoMode\n    }"))

        let bootstrap = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppBootstrap.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(bootstrap.contains("showOnboarding: true,\n            isDemoMode: true"))

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appState.contains("switchClient(to: demo, isDemo: true, isActiveDemo: true)"))
        XCTAssertTrue(appState.contains("switchClient(to: demo, isDemo: true)"))
    }
}

private actor Audit1176ConflictReplayTransport: SyncTransportProtocol {
    var serverNoteText: String
    var serverNoteRev: Int64
    private var dropFirstPushResponse: Bool
    private var idempotencyResults: [String: SyncPushResultItem] = [:]
    private var conflictCounter: Int = 0
    private(set) var pushedBaseRevs: [Int64] = []

    init(serverNoteText: String, serverNoteRev: Int64, dropFirstPushResponse: Bool) {
        self.serverNoteText = serverNoteText
        self.serverNoteRev = serverNoteRev
        self.dropFirstPushResponse = dropFirstPushResponse
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        var results: [SyncPushResultItem] = []
        for op in request.ops {
            pushedBaseRevs.append(op.baseRev)
            if let cached = idempotencyResults[op.opID] {
                results.append(SyncPushResultItem(
                    opID: op.opID,
                    status: "duplicate",
                    entityID: cached.entityID,
                    rev: cached.rev,
                    noteRev: cached.noteRev,
                    syncRev: cached.syncRev,
                    conflictCopy: cached.conflictCopy,
                    message: cached.message
                ))
                continue
            }
            if op.kind == .noteSave {
                let item = applyNoteSave(op)
                idempotencyResults[op.opID] = item
                results.append(item)
            }
        }
        if dropFirstPushResponse {
            dropFirstPushResponse = false
            throw URLError(.networkConnectionLost)
        }
        return SyncPushResponse(cursor: serverNoteRev, results: results)
    }

    private func applyNoteSave(_ op: SyncOperation) -> SyncPushResultItem {
        if op.baseRev != serverNoteRev {
            conflictCounter += 1
            return SyncPushResultItem(
                opID: op.opID,
                status: "conflict_copy",
                entityID: op.entityID,
                rev: String(serverNoteRev),
                noteRev: serverNoteRev,
                conflictCopy: "\(op.entityID) (Offline conflict \(conflictCounter))"
            )
        }
        serverNoteText = op.payload.text ?? ""
        serverNoteRev += 1
        return SyncPushResultItem(
            opID: op.opID,
            status: "applied",
            entityID: op.entityID,
            rev: String(serverNoteRev),
            noteRev: serverNoteRev
        )
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        SyncPullResponse(cursor: max(cursor, serverNoteRev))
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        throw URLError(.unsupportedURL)
    }
}

private final class Audit1176HandlerBox: @unchecked Sendable {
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

private final class Audit1176MockURLProtocol: URLProtocol, @unchecked Sendable {
    static let handlerBox = Audit1176HandlerBox()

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
