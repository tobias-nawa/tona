// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class AuditA25HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audita25-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    // MARK: - 1. Shared chat sync invalidation and active chat refresh

    func testSharedChatSyncUpdateEvictsCachedDetailAndWidgets() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let t0 = Date(timeIntervalSince1970: 1_700_000_000)
        let t1 = Date(timeIntervalSince1970: 1_700_000_120)
        let sharedChat = ChatDetail(
            id: "chat-shared",
            title: "Project Notes",
            created: t0,
            updated: t0,
            messages: [
                ChatMessage(id: "m1", role: "user", content: "Shared intro"),
                ChatMessage(id: "m2", role: "assistant", content: "SecretPayloadToHide"),
            ]
        )
        let untouchedChat = ChatDetail(
            id: "chat-untouched",
            title: "Other Chat",
            created: t0,
            updated: t0,
            messages: [ChatMessage(id: "m3", role: "user", content: "KeepMe")]
        )
        let widget = CanvasWidget(id: "w-1", type: "text", title: "Draft", content: CanvasContent(text: "stale"))

        try await store.seedIfEmpty(
            todos: [], notes: [], documents: [],
            chats: [sharedChat.meta, untouchedChat.meta],
            chatDetails: [sharedChat, untouchedChat],
            widgets: ["chat-shared": [widget], "chat-untouched": [widget]]
        )

        // Advance cursor first so subsequent pulls are incremental deltas.
        try await store.applyPullDelta(SyncPullResponse(cursor: 5))

        // Incremental delta emits updated shared chat (e.g. a message was marked local on desktop).
        let delta = SyncPullResponse(
            cursor: 12,
            chats: [ChatMeta(id: "chat-shared", title: "Project Notes", created: t0, updated: t1)]
        )
        try await store.applyPullDelta(delta)

        let cachedChats = await store.cachedChats()
        XCTAssertEqual(Set(cachedChats.map(\.id)), Set(["chat-shared", "chat-untouched"]))
        let sharedDetail = await store.cachedChatDetail(id: "chat-shared")
        let sharedWidgets = await store.cachedCanvasWidgets(chatID: "chat-shared")
        XCTAssertNil(sharedDetail)
        XCTAssertTrue(sharedWidgets.isEmpty)

        // Unchanged chats stay cached.
        let untouchedDetail = await store.cachedChatDetail(id: "chat-untouched")
        let untouchedWidgets = await store.cachedCanvasWidgets(chatID: "chat-untouched")
        XCTAssertNotNil(untouchedDetail)
        XCTAssertEqual(untouchedWidgets.count, 1)

        // Offline search and reloaded disk state must no longer contain the evicted message.
        let hits = await store.searchOffline(query: "SecretPayloadToHide", limit: 6)
        XCTAssertTrue(hits.isEmpty)
        let reloaded = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let reloadedDetail = await reloaded.cachedChatDetail(id: "chat-shared")
        XCTAssertNil(reloadedDetail)

        // Even a same-timestamp incremental delta (e.g. sub-second scope toggle) must evict.
        try await store.cacheChatDetail(sharedChat, widgets: [widget])
        let sameTsDelta = SyncPullResponse(
            cursor: 13,
            chats: [ChatMeta(id: "chat-shared", title: "Project Notes", created: t0, updated: t0)]
        )
        try await store.applyPullDelta(sameTsDelta)
        let evictedOnSameTs = await store.cachedChatDetail(id: "chat-shared")
        let evictedWidgetsOnSameTs = await store.cachedCanvasWidgets(chatID: "chat-shared")
        XCTAssertNil(evictedOnSameTs)
        XCTAssertTrue(evictedWidgetsOnSameTs.isEmpty)
    }

    func testChatRemoteSnapshotEvictsStaleDetailAndRefreshPolicy() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let t0 = Date(timeIntervalSince1970: 1_700_000_000)
        let t1 = Date(timeIntervalSince1970: 1_700_000_120)
        let sharedChat = ChatDetail(
            id: "chat-shared",
            title: "Project Notes",
            created: t0,
            updated: t0,
            messages: [ChatMessage(id: "m1", role: "user", content: "Old")]
        )
        let untouchedChat = ChatDetail(
            id: "chat-untouched",
            title: "Other Chat",
            created: t0,
            updated: t0,
            messages: [ChatMessage(id: "m2", role: "user", content: "Keep")]
        )
        let widget = CanvasWidget(id: "w-1", type: "text", title: "Draft", content: CanvasContent(text: "stale"))

        try await store.seedIfEmpty(
            todos: [], notes: [], documents: [],
            chats: [sharedChat.meta, untouchedChat.meta],
            chatDetails: [sharedChat, untouchedChat],
            widgets: ["chat-shared": [widget], "chat-untouched": [widget]]
        )

        try await store.cacheRemoteSnapshot(chats: [
            ChatMeta(id: "chat-shared", title: "Project Notes", created: t0, updated: t1),
            untouchedChat.meta,
        ])
        let snapShared = await store.cachedChatDetail(id: "chat-shared")
        let snapSharedWidgets = await store.cachedCanvasWidgets(chatID: "chat-shared")
        let snapUntouched = await store.cachedChatDetail(id: "chat-untouched")
        XCTAssertNil(snapShared)
        XCTAssertTrue(snapSharedWidgets.isEmpty)
        XCTAssertNotNil(snapUntouched)

        let cachedChats = await store.cachedChats()
        XCTAssertTrue(ChatSelectionPolicy.shouldRefreshInvalidatedActiveChatAfterSync(
            activeChatID: "chat-shared", cachedChats: cachedChats, hasCachedDetail: false, isStreaming: false
        ))
        XCTAssertFalse(ChatSelectionPolicy.shouldRefreshInvalidatedActiveChatAfterSync(
            activeChatID: "chat-shared", cachedChats: cachedChats, hasCachedDetail: true, isStreaming: false
        ))
        XCTAssertFalse(ChatSelectionPolicy.shouldRefreshInvalidatedActiveChatAfterSync(
            activeChatID: "chat-shared", cachedChats: cachedChats, hasCachedDetail: false, isStreaming: true
        ))
        XCTAssertFalse(ChatSelectionPolicy.shouldRefreshInvalidatedActiveChatAfterSync(
            activeChatID: "chat-deleted", cachedChats: cachedChats, hasCachedDetail: false, isStreaming: false
        ))
    }

    // MARK: - 2. Online search zero-hit fallback and active chat / todo wiring invariants

    func testChatSearchAndTodoSyncWiringInvariants() throws {
        let root = iosRootURL()

        let chatVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(chatVM.contains("public func reloadCachedChatList(isOnline: Bool) async"))
        XCTAssertTrue(chatVM.contains("ChatSelectionPolicy.shouldRefreshInvalidatedActiveChatAfterSync("))
        XCTAssertTrue(chatVM.contains("refreshInvalidatedActiveChat(id: activeID, isOnline: isOnline, generation: gen)"))

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(
            appState.contains("chatVM.reloadCachedChatList(isOnline: isHostReachable && !isDemoMode && !isUITesting)")
        )

        let workspaceVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel+Search.swift"),
            encoding: .utf8
        )
        let searchStart = try XCTUnwrap(workspaceVM.range(of: "public func performSearch("))
        let searchSlice = String(workspaceVM[searchStart.lowerBound...])
        XCTAssertTrue(searchSlice.contains("let remoteHits = try await client.search(query: trimmed, limit: 6)"))
        XCTAssertTrue(workspaceVM.contains("searchHits = visible"))
        XCTAssertFalse(searchSlice.contains("if !filteredHits.isEmpty"))
        XCTAssertTrue(searchSlice.contains("catch is CancellationError"))
        XCTAssertTrue(searchSlice.contains("urlError.code == .cancelled"))

        let todoDetail = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Todos/TodoDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(todoDetail.contains(".onChange(of: appState.syncSnapshot.lastSyncDate)"))
        XCTAssertTrue(todoDetail.contains("await appState.offlineStore.activeTodos()"))
        XCTAssertTrue(todoDetail.contains("TodoItem.reconcileAfterSync("))
        XCTAssertTrue(todoDetail.contains("guard !appState.isDemoMode, !appState.isUITesting, !isUnavailable else { return }"))
        XCTAssertTrue(todoDetail.contains("isUnavailable = true"))
        XCTAssertTrue(todoDetail.contains("if !isUnavailable {"))
    }

    // MARK: - 3. TodoDetailView sync reconciliation

    func testTodoReconciliationDismissesDeletedOrLocalAndPreservesDirtyTitle() {
        var current = TodoItem(id: "t-1", title: "Original", dueBucket: "today", listName: "General")
        current.done = false

        // Deleted or local (absent from activeTodos) returns nil so detail view dismisses without saving.
        XCTAssertNil(TodoItem.reconcileAfterSync(current: current, lastSavedTitle: "Original", cached: nil))
        let localTodo = TodoItem(id: "t-1", title: "Original", scope: "local")
        XCTAssertNil(TodoItem.reconcileAfterSync(current: current, lastSavedTitle: "Original", cached: localTodo))
        let deletedTodo = TodoItem(id: "t-1", title: "Original", deletedAt: Date())
        XCTAssertNil(TodoItem.reconcileAfterSync(current: current, lastSavedTitle: "Original", cached: deletedTodo))

        // Clean title adopts updated remote title and all other fields.
        var remote = TodoItem(
            id: "t-1",
            title: "Renamed on Desktop",
            dueBucket: "week",
            dueLabel: "Next week",
            listName: "Work",
            subtasks: [TodoSubtask(text: "Step 1", done: true)]
        )
        remote.done = true
        let cleanResult = TodoItem.reconcileAfterSync(current: current, lastSavedTitle: "Original", cached: remote)
        XCTAssertEqual(cleanResult?.item.title, "Renamed on Desktop")
        XCTAssertEqual(cleanResult?.lastSavedTitle, "Renamed on Desktop")
        XCTAssertEqual(cleanResult?.item.done, true)
        XCTAssertEqual(cleanResult?.item.listName, "Work")
        XCTAssertEqual(cleanResult?.item.subtasks.count, 1)

        // Dirty unsaved title edit is preserved while adopting remote non-title updates.
        var dirty = current
        dirty.title = "In-progress mobile edit"
        let dirtyResult = TodoItem.reconcileAfterSync(current: dirty, lastSavedTitle: "Original", cached: remote)
        XCTAssertEqual(dirtyResult?.item.title, "In-progress mobile edit")
        XCTAssertEqual(dirtyResult?.lastSavedTitle, "Original")
        XCTAssertEqual(dirtyResult?.item.done, true)
        XCTAssertEqual(dirtyResult?.item.dueBucket, "week")
        XCTAssertEqual(dirtyResult?.item.listName, "Work")
    }

    // MARK: - 4. Sibling A: Reject public cleartext HTTP and leading-zero IPv4 octets

    func testPairingURLRejectsPublicHTTPAndLeadingZeroIPv4Octets() throws {
        let token = String(repeating: "a1", count: 8)
        let leadingZeroHosts = [
            "010.8.8.8", "0177.0.0.1", "012.0.0.1",
            "192.168.01.50", "127.0.0.01", "10.0.0.00",
            "172.016.0.1", "100.064.0.1",
        ]
        for host in leadingZeroHosts {
            XCTAssertFalse(PairingURLParser.isPrivateLANHost(host), "Leading-zero IPv4 must be rejected: \(host)")
            XCTAssertThrowsError(try PairingURLParser.parse("http://\(host):8667/#token=\(token)")) { err in
                XCTAssertEqual(err as? PairingURLError, .publicHTTPBlocked, "Expected publicHTTPBlocked for \(host)")
            }
        }

        let publicHosts = ["8.8.8.8", "example.com", "tona.ts.net", "172.32.0.1", "100.128.0.1", ".local", "2001:db8::1"]
        for host in publicHosts {
            XCTAssertFalse(PairingURLParser.isPrivateLANHost(host), "Public host must not be private LAN: \(host)")
        }
        XCTAssertThrowsError(try PairingURLParser.parse("http://example.com:8667/#token=\(token)")) { err in
            XCTAssertEqual(err as? PairingURLError, .publicHTTPBlocked)
        }
        XCTAssertThrowsError(try PairingURLParser.parse("http://8.8.8.8:8667/#token=\(token)")) { err in
            XCTAssertEqual(err as? PairingURLError, .publicHTTPBlocked)
        }

        let allowedHosts = [
            "10.0.0.1", "127.0.0.1", "192.168.1.50", "172.16.0.1", "172.31.255.254",
            "100.64.0.1", "100.127.0.1", "localhost", "mac.local", "box.lan", "nas.home.arpa",
            "::1", "[::1]", "fd12:3456::1", "fe80::1%en0",
        ]
        for host in allowedHosts {
            XCTAssertTrue(PairingURLParser.isPrivateLANHost(host), "Expected private LAN host to be allowed: \(host)")
        }

        let httpsPublic = try PairingURLParser.parse("https://tona.ts.net/#token=\(token)")
        XCTAssertEqual(httpsPublic.transport, .https)
        XCTAssertEqual(httpsPublic.origin, "https://tona.ts.net")

        let enMsg = L10n.t("error.pairing.publicHTTPBlocked", language: .en)
        let deMsg = L10n.t("error.pairing.publicHTTPBlocked", language: .de)
        XCTAssertFalse(enMsg.hasPrefix("error."))
        XCTAssertFalse(deMsg.hasPrefix("error."))
    }

    // MARK: - 5. Sibling B: Rejected / quarantined ops invalidate notes and trigger todo reset pull

    func testQuarantined413NoteSaveInvalidatesCachedBodyWithoutResetPull() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        try await store.seedIfEmpty(
            todos: [],
            notes: [CachedNote(path: "ops/big.md", name: "Big", text: "Server v1", rev: "r1", syncRev: 1, bodyLoaded: true)],
            documents: [],
            chats: []
        )
        try await store.applyPullDelta(SyncPullResponse(cursor: 7))

        let (_, bigOp) = try await store.saveNoteOffline(
            path: "ops/big.md", name: "Big", text: "Oversized draft", baseRev: "r1", syncRev: 1
        )
        let transport = AuditA25SyncTransport(fail413OpIDs: [bigOp.opID], pullResponse: SyncPullResponse(cursor: 7))
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)

        let snap = await engine.syncNow()
        XCTAssertEqual(snap.rejectedOpsCount, 1)
        let needsFetch = await store.noteNeedsRemoteFetch(path: "ops/big.md")
        XCTAssertTrue(needsFetch, "413-quarantined note.save must invalidate cached draft")
        let cachedOpt = await store.cachedNote(path: "ops/big.md")
        let cached = try XCTUnwrap(cachedOpt)
        XCTAssertEqual(cached.text, "")
        XCTAssertFalse(cached.bodyLoaded)
        XCTAssertEqual(cached.syncRev, 0)

        let pulls = await transport.pullRequests
        XCTAssertEqual(pulls.map(\.cursor), [7], "Quarantined note.save must keep incremental cursor")

        // When a newer pending note.save exists for the same path, quarantining an older op preserves it.
        try await store.cacheNotePage(NotePage(path: "ops/big.md", name: "Big", text: "Server v2", rev: "r2", syncRev: 2))
        let (_, opOld) = try await store.saveNoteOffline(path: "ops/big.md", name: "Big", text: "Old draft", baseRev: "r2", syncRev: 2)
        await store.setInFlightOutboxOpIDs([opOld.opID])
        _ = try await store.saveNoteOffline(path: "ops/big.md", name: "Big", text: "Newer draft", baseRev: "r2", syncRev: 2)
        try await store.quarantineOutboxOp(opID: opOld.opID, reason: "HTTP 413")
        let preserved = await store.cachedNote(path: "ops/big.md")
        XCTAssertEqual(preserved?.text, "Newer draft")
        XCTAssertEqual(preserved?.bodyLoaded, true)
    }

    func testRejectedTodoOpsForceResetPullAndPersistAcrossTransientPullFailure() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let serverTodo = TodoItem(id: "t-server", title: "Authoritative Title", dueBucket: "today")
        try await store.seedIfEmpty(todos: [serverTodo], notes: [], documents: [], chats: [])
        try await store.applyPullDelta(SyncPullResponse(cursor: 10, epoch: "ep-1"))

        let (phantom, phantomOp) = try await store.createTodoOffline(title: "Phantom Rejected Todo")
        let patchResult = try await store.updateTodoOffline(
            id: "t-server",
            request: TodoUpdateRequest(title: "Rejected Edit")
        )
        let (_, patchOp) = try XCTUnwrap(patchResult)

        let transport = AuditA25SyncTransport(
            rejectOpIDs: [phantomOp.opID: "invalid todo", patchOp.opID: "read-only"],
            failNextPull: true,
            pullResponse: SyncPullResponse(cursor: 11, epoch: "ep-1", todos: [serverTodo])
        )
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)

        // First sync pass rejects todo ops and fails pull transiently; needsResetPull must persist on disk.
        _ = await engine.syncNow()
        let needsResetAfterFail = await store.needsResetPull()
        XCTAssertTrue(needsResetAfterFail)

        let reloadedStore = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let persistedFlag = await reloadedStore.needsResetPull()
        XCTAssertTrue(persistedFlag, "needsResetPull must survive process restart if pull fails")

        // Second sync pass executes full reset pull (since: 0, epoch: nil) and reconciles todos.
        let engine2 = SyncEngine(store: reloadedStore, transport: transport, initialOffline: false)
        let snap2 = await engine2.syncNow()
        XCTAssertEqual(snap2.syncState, .synced)
        let flagCleared = await reloadedStore.needsResetPull()
        XCTAssertFalse(flagCleared)

        let pulls = await transport.pullRequests
        XCTAssertEqual(pulls.last?.cursor, 0)
        XCTAssertNil(pulls.last?.epoch)

        let todos = await reloadedStore.activeTodos()
        XCTAssertFalse(todos.contains(where: { $0.id == phantom.id }), "Rejected phantom todo must be removed")
        XCTAssertEqual(todos.first(where: { $0.id == "t-server" })?.title, "Authoritative Title")
    }
}

private actor AuditA25SyncTransport: SyncTransportProtocol {
    struct PullRequest: Equatable, Sendable {
        let cursor: Int64
        let epoch: String?
    }

    let rejectOpIDs: [String: String]
    let fail413OpIDs: Set<String>
    var failNextPull: Bool
    let pullResponse: SyncPullResponse
    private(set) var pullRequests: [PullRequest] = []

    init(
        rejectOpIDs: [String: String] = [:],
        fail413OpIDs: Set<String> = [],
        failNextPull: Bool = false,
        pullResponse: SyncPullResponse
    ) {
        self.rejectOpIDs = rejectOpIDs
        self.fail413OpIDs = fail413OpIDs
        self.failNextPull = failNextPull
        self.pullResponse = pullResponse
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        if request.ops.count == 1, let only = request.ops.first, fail413OpIDs.contains(only.opID) {
            throw TonaAPIError(statusCode: 413, code: "too_large", message: "Payload too large")
        }
        let results = request.ops.map { op -> SyncPushResultItem in
            if let reason = rejectOpIDs[op.opID] {
                return SyncPushResultItem(opID: op.opID, status: "rejected", entityID: op.entityID, message: reason)
            }
            return SyncPushResultItem(opID: op.opID, status: "applied", entityID: op.entityID)
        }
        return SyncPushResponse(results: results)
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        pullRequests.append(PullRequest(cursor: cursor, epoch: epoch))
        if failNextPull {
            failNextPull = false
            throw URLError(.networkConnectionLost)
        }
        return pullResponse
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        TonaDocument(id: "d-1", origName: filename, title: filename, folder: "Inbox", docDate: "2026-12-15", amount: "-")
    }
}
