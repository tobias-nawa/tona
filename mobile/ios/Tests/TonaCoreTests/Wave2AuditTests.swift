// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class Wave2AuditTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-wave2-audit-\(UUID().uuidString)", isDirectory: true)
    }

    func testPushCursorDoesNotAdvanceSyncCursorBeforePullDelta() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.applyPullDelta(SyncPullResponse(cursor: 10, epoch: "ep-1"))
        let initialCursor = await store.syncCursor()
        XCTAssertEqual(initialCursor, 10)

        let (_, localOp) = try await store.createTodoOffline(title: "Mobile task")
        let pushResp = SyncPushResponse(
            cursor: 14,
            results: [SyncPushResultItem(opID: localOp.opID, status: "applied", entityID: localOp.entityID, syncRev: 14)]
        )
        _ = try await store.recordPushResults(pushResp)

        // Push response cursor must never advance syncCursor before GET /api/sync runs.
        let cursorAfterPush = await store.syncCursor()
        XCTAssertEqual(cursorAfterPush, 10)

        // End-to-end SyncEngine pass must still pull since cursor 10 and receive desktop edits 11..13.
        let (_, secondOp) = try await store.createTodoOffline(title: "Second mobile task")
        let desktopTodo = TodoItem(id: "desktop-12", title: "Concurrent desktop edit", dueBucket: "today", syncRev: 12)
        let transport = Wave2MockTransport(
            pushResponseCursor: 15,
            deltaTodosBySince: [10: [desktopTodo]],
            pullCursor: 15,
            pullEpoch: "ep-1"
        )
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let snap = await engine.syncNow()

        XCTAssertEqual(snap.syncState, .synced)
        let pushedIDs = await transport.pushedOpIDs
        XCTAssertEqual(pushedIDs, [secondOp.opID])
        let pullCursors = await transport.pullSinceCursors
        XCTAssertEqual(pullCursors, [10])
        let finalCursor = await store.syncCursor()
        XCTAssertEqual(finalCursor, 15)
        let activeIDs = await store.activeTodos().map(\.id)
        XCTAssertTrue(activeIDs.contains("desktop-12"))
    }

    func testConflictCopyInvalidatesCachedNoteTextAndDoesNotAdoptServerRev() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let seeded = CachedNote(path: "Tax Notes", name: "Tax Notes", text: "v1 body", rev: "rev1", syncRev: 1)
        try await store.seedIfEmpty(todos: [], notes: [seeded], documents: [], chats: [])

        let (_, op) = try await store.saveNoteOffline(
            path: "Tax Notes",
            name: "Tax Notes",
            text: "Rejected mobile draft",
            baseRev: "rev1",
            syncRev: 1
        )
        let pushResp = SyncPushResponse(
            cursor: 8,
            results: [
                SyncPushResultItem(
                    opID: op.opID,
                    status: "conflict_copy",
                    entityID: "Tax Notes",
                    rev: "2",
                    noteRev: 2,
                    syncRev: 8,
                    conflictCopy: "Tax Notes (Offline conflict)"
                ),
            ]
        )
        let conflicts = try await store.recordPushResults(pushResp)
        XCTAssertEqual(conflicts.count, 1)
        XCTAssertEqual(conflicts.first?.conflictCopyPath, "Tax Notes (Offline conflict)")

        // Rejected client draft must be cleared and must not adopt server note_rev 2.
        let afterPush = await store.cachedNote(path: "Tax Notes")
        XCTAssertEqual(afterPush?.text, "")
        XCTAssertEqual(afterPush?.syncRev, 0)
        XCTAssertEqual(afterPush?.contentRev, "")

        // Subsequent metadata-only pull adopts syncRev 2 with empty text so open refetches body.
        let metaDelta = SyncPullResponse(
            cursor: 8,
            notes: [CachedNote(path: "Tax Notes", name: "Tax Notes", text: "", rev: "2", syncRev: 2)]
        )
        try await store.applyPullDelta(metaDelta)
        let afterPull = await store.cachedNote(path: "Tax Notes")
        XCTAssertEqual(afterPull?.text, "")
        XCTAssertEqual(afterPull?.syncRev, 2)
    }

    func testMergeRemoteNotesGuardsStaleCachedTextWithZeroSyncRev() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        // Case 1: Cached body with syncRev == 0 and no pending local edit must invalidate stale body
        // when a newer server metadata delta arrives, instead of stamping remote syncRev onto stale text.
        try await store.cacheNotePage(
            NotePage(path: "Design", name: "Design", text: "Stale cached body", rev: "a1b2c3d4e5f60708", syncRev: nil)
        )
        let beforeMeta = await store.cachedNote(path: "Design")
        XCTAssertEqual(beforeMeta?.syncRev, 0)

        try await store.applyPullDelta(
            SyncPullResponse(
                cursor: 5,
                notes: [CachedNote(path: "Design", name: "Design", text: "", rev: "5", syncRev: 5)]
            )
        )
        let afterMeta = await store.cachedNote(path: "Design")
        XCTAssertEqual(afterMeta?.text, "")
        XCTAssertEqual(afterMeta?.syncRev, 5)

        // Case 2: Cached body with syncRev == 0 and a pending local noteSave must preserve the draft
        // and keep syncRev == 0 so push still detects server divergence cleanly.
        _ = try await store.saveNoteOffline(
            path: "Draft",
            name: "Draft",
            text: "Unsynced mobile edit",
            baseRev: "deadbeef01234567",
            syncRev: nil
        )
        try await store.applyPullDelta(
            SyncPullResponse(
                cursor: 6,
                notes: [CachedNote(path: "Draft", name: "Draft", text: "", rev: "6", syncRev: 6)]
            )
        )
        let pendingDraft = await store.cachedNote(path: "Draft")
        XCTAssertEqual(pendingDraft?.text, "Unsynced mobile edit")
        XCTAssertEqual(pendingDraft?.syncRev, 0)
    }

    func testTodoDueOptionsEmitValidISODatesOrEmpty() throws {
        var utc = Calendar(identifier: .gregorian)
        utc.timeZone = try XCTUnwrap(TimeZone(secondsFromGMT: 0))
        let fixedDate = try XCTUnwrap(utc.date(from: DateComponents(year: 2026, month: 4, day: 15, hour: 12)))
        let isoRegex = try NSRegularExpression(pattern: #"^\d{4}-\d{2}-\d{2}$"#)

        for lang in AppLanguage.allCases {
            let options = TodoDueOption.standardOptions(referenceDate: fixedDate, language: lang, calendar: utc)
            XCTAssertEqual(options.map(\.id), ["today", "day-1", "day-3", "day-7", "none"])
            XCTAssertEqual(options.map(\.isoDate), ["2026-04-15", "2026-04-16", "2026-04-18", "2026-04-22", ""])
            XCTAssertEqual(options.map(\.bucket), ["today", "tomorrow", "week", "week", "none"])

            for opt in options {
                XCTAssertFalse(opt.displayLabel.isEmpty)
                if opt.bucket == "none" {
                    XCTAssertEqual(opt.isoDate, "")
                } else {
                    let range = NSRange(opt.isoDate.startIndex..<opt.isoDate.endIndex, in: opt.isoDate)
                    XCTAssertNotNil(
                        isoRegex.firstMatch(in: opt.isoDate, range: range),
                        "Expected ISO yyyy-MM-dd date, got: \(opt.isoDate)"
                    )
                    XCTAssertNotEqual(opt.isoDate, opt.displayLabel)
                }
            }
        }

        // Verify non-Gregorian user calendars still produce Gregorian ISO yyyy-MM-dd dates.
        var japanese = Calendar(identifier: .japanese)
        japanese.timeZone = utc.timeZone
        let jpOptions = TodoDueOption.standardOptions(referenceDate: fixedDate, language: .en, calendar: japanese)
        XCTAssertEqual(jpOptions.first?.isoDate, "2026-04-15")
    }

    func testPermanent4xxUploadQuarantinesAndNeverBlocksRemainingUploadsOrPull() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let bad415 = try await store.queueUpload(filename: "unsupported.heic", data: Data("BAD-415".utf8))
        let bad413 = try await store.queueUpload(filename: "huge.pdf", data: Data("BAD-413".utf8))
        let good = try await store.queueUpload(filename: "receipt.pdf", data: Data("%PDF-good".utf8))

        let remoteTodo = TodoItem(id: "remote-after-upload", title: "Desktop update", dueBucket: "today", syncRev: 3)
        let transport = Wave2MockTransport(
            deltaTodosBySince: [0: [remoteTodo]],
            pullCursor: 3,
            uploadErrorsByFilename: [
                "unsupported.heic": TonaAPIError(statusCode: 415, code: "unsupported_media", message: "Unsupported file type."),
                "huge.pdf": TonaAPIError(statusCode: 413, code: "too_large", message: "File exceeds limit."),
            ]
        )
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let snap1 = await engine.syncNow()

        // Permanent 4xx uploads are quarantined with user-visible error, good upload succeeds, and pull runs.
        if case let .error(message) = snap1.syncState {
            XCTAssertTrue(message.contains("unsupported.heic"))
        } else {
            XCTFail("Expected user-visible error state after permanent 4xx upload quarantine, got \(snap1.syncState)")
        }
        XCTAssertEqual(snap1.pendingUploadsCount, 0)
        XCTAssertEqual(snap1.rejectedUploadsCount, 2)
        let badData = await store.readUploadData(id: bad415.id)
        let bad413Data = await store.readUploadData(id: bad413.id)
        XCTAssertNil(badData)
        XCTAssertNil(bad413Data)
        let uploaded = await transport.uploadedFilenames
        XCTAssertEqual(uploaded, [good.filename])
        let pullCalls = await transport.pullSinceCursors
        XCTAssertEqual(pullCalls, [0])
        let activeIDs = await store.activeTodos().map(\.id)
        XCTAssertTrue(activeIDs.contains("remote-after-upload"))

        // Second sync does not retry quarantined uploads and finishes cleanly.
        let snap2 = await engine.syncNow()
        XCTAssertEqual(snap2.syncState, .synced)
        let uploadAttempts = await transport.attemptedUploadFilenames
        XCTAssertEqual(uploadAttempts, ["unsupported.heic", "huge.pdf", "receipt.pdf"])
    }

    func testTransientUploadFailureStillRunsPullDelta() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        _ = try await store.queueUpload(filename: "retry-later.pdf", data: Data("%PDF-temp".utf8))

        let remoteTodo = TodoItem(id: "desktop-pull-ok", title: "Not blocked by upload", dueBucket: "today", syncRev: 4)
        let transport = Wave2MockTransport(
            deltaTodosBySince: [0: [remoteTodo]],
            pullCursor: 4,
            uploadErrorsByFilename: [
                "retry-later.pdf": TonaAPIError(statusCode: 503, code: "unavailable", message: "OCR busy."),
            ]
        )
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let snap = await engine.syncNow()

        XCTAssertEqual(snap.pendingUploadsCount, 1)
        XCTAssertEqual(snap.rejectedUploadsCount, 0)
        let pending = await store.pendingUploads()
        XCTAssertEqual(pending.first?.attempts, 1)
        let activeIDs = await store.activeTodos().map(\.id)
        XCTAssertTrue(activeIDs.contains("desktop-pull-ok"))
    }

    func testPushBatchesRespectByteCapAndSplitOrQuarantineOn413() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        // Each note stays under NoteLimits.maxNoteBytes (256 KiB); 14 of them (~3.3 MiB) exceed one push batch.
        let largeBody = String(repeating: "a", count: 250_000)
        let largeNoteCount = 14
        for idx in 1...largeNoteCount {
            _ = try await store.saveNoteOffline(
                path: "BigNote-\(idx)",
                name: "BigNote-\(idx)",
                text: largeBody,
                baseRev: ""
            )
        }

        let byteCapTransport = Wave2MockTransport(pullCursor: 3)
        let engine = SyncEngine(store: store, transport: byteCapTransport, initialOffline: false)
        let snap = await engine.syncNow()
        XCTAssertEqual(snap.syncState, .synced)
        XCTAssertEqual(snap.pendingOpsCount, 0)

        // 14 x ~244 KiB ops (~3.3 MiB total) must split into batches each <= 3 MiB.
        let batchCounts = await byteCapTransport.pushBatchCounts
        let batchBytes = await byteCapTransport.pushBatchBytes
        XCTAssertGreaterThan(batchCounts.count, 1)
        XCTAssertEqual(batchCounts.reduce(0, +), largeNoteCount)
        XCTAssertTrue(batchBytes.allSatisfy { $0 <= SyncEngine.maxPushBatchBytes })

        // Verify HTTP 413 halving on multi-op batches and quarantine on single oversized op.
        let (_, op1) = try await store.createTodoOffline(title: "Small 1")
        let (_, op2) = try await store.createTodoOffline(title: "Small 2")
        let (_, hugeOp) = try await store.saveNoteOffline(path: "Oversized", name: "Oversized", text: "huge", baseRev: "")
        let (_, op3) = try await store.createTodoOffline(title: "Small 3")

        let splitTransport = Wave2MockTransport(
            pullCursor: 10,
            fail413WhenBatchExceeds: 1,
            fail413OpIDs: [hugeOp.opID]
        )
        let splitEngine = SyncEngine(store: store, transport: splitTransport, initialOffline: false)
        let splitSnap = await splitEngine.syncNow()

        XCTAssertEqual(splitSnap.pendingOpsCount, 0)
        XCTAssertEqual(splitSnap.rejectedOpsCount, 1)
        let pushedIDs = await splitTransport.pushedOpIDs
        XCTAssertEqual(Set(pushedIDs), Set([op1.opID, op2.opID, op3.opID]))
        let quarantined = await store.rejectedOps()
        XCTAssertEqual(quarantined.map(\.opID), [hugeOp.opID])
        let pullCalls = await splitTransport.pullSinceCursors
        XCTAssertEqual(pullCalls, [3])
    }

    func testTodayFilterAndBadgeCountIncludeOverdueTodos() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let overdueOpen = TodoItem(id: "t-overdue-open", title: "Pay utility bill", dueBucket: "overdue", dueLabel: "Yesterday")
        var overdueDone = TodoItem(id: "t-overdue-done", title: "Filed tax form", dueBucket: "overdue", dueLabel: "Apr 10")
        overdueDone.done = true
        let todayOpen = TodoItem(id: "t-today-open", title: "Call supplier", dueBucket: "today", dueLabel: "Today")
        var todayDone = TodoItem(id: "t-today-done", title: "Send quote", dueBucket: "today", dueLabel: "Today")
        todayDone.done = true
        let weekOpen = TodoItem(id: "t-week-open", title: "Plan trip", dueBucket: "week", dueLabel: "Apr 20")
        let noneOpen = TodoItem(id: "t-none-open", title: "Someday idea", dueBucket: "none")

        try await store.seedIfEmpty(
            todos: [overdueOpen, overdueDone, todayOpen, todayDone, weekOpen, noneOpen],
            notes: [],
            documents: [],
            chats: []
        )

        let todayResp = await store.todoListResponse(view: "today", listName: nil)
        let todayIDs = Set(todayResp.todos.map(\.id))
        XCTAssertTrue(todayIDs.contains("t-overdue-open"))
        XCTAssertTrue(todayIDs.contains("t-overdue-done"))
        XCTAssertTrue(todayIDs.contains("t-today-open"))
        XCTAssertTrue(todayIDs.contains("t-today-done"))
        XCTAssertFalse(todayIDs.contains("t-week-open"))
        XCTAssertFalse(todayIDs.contains("t-none-open"))
        XCTAssertEqual(todayResp.counts.today, 2)
    }
}

private actor Wave2MockTransport: SyncTransportProtocol {
    let pushResponseCursor: Int64?
    let deltaTodosBySince: [Int64: [TodoItem]]
    let pullCursor: Int64
    let pullEpoch: String?
    let uploadErrorsByFilename: [String: TonaAPIError]
    let fail413WhenBatchExceeds: Int?
    let fail413OpIDs: Set<String>

    private(set) var pushedOpIDs: [String] = []
    private(set) var pushBatchCounts: [Int] = []
    private(set) var pushBatchBytes: [Int] = []
    private(set) var pullSinceCursors: [Int64] = []
    private(set) var uploadedFilenames: [String] = []
    private(set) var attemptedUploadFilenames: [String] = []
    private var cursor: Int64 = 0

    init(
        pushResponseCursor: Int64? = nil,
        deltaTodosBySince: [Int64: [TodoItem]] = [:],
        pullCursor: Int64 = 0,
        pullEpoch: String? = nil,
        uploadErrorsByFilename: [String: TonaAPIError] = [:],
        fail413WhenBatchExceeds: Int? = nil,
        fail413OpIDs: Set<String> = []
    ) {
        self.pushResponseCursor = pushResponseCursor
        self.deltaTodosBySince = deltaTodosBySince
        self.pullCursor = pullCursor
        self.pullEpoch = pullEpoch
        self.uploadErrorsByFilename = uploadErrorsByFilename
        self.fail413WhenBatchExceeds = fail413WhenBatchExceeds
        self.fail413OpIDs = fail413OpIDs
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        let encodedBytes = (try? TonaJSONCoding.makeEncoder().encode(request).count) ?? 0
        pushBatchCounts.append(request.ops.count)
        pushBatchBytes.append(encodedBytes)

        if let maxOps = fail413WhenBatchExceeds, request.ops.count > maxOps {
            throw TonaAPIError(statusCode: 413, code: "too_large", message: "Batch too large.")
        }
        if request.ops.count == 1, let only = request.ops.first, fail413OpIDs.contains(only.opID) {
            throw TonaAPIError(statusCode: 413, code: "too_large", message: "Single op exceeds 4 MiB limit.")
        }

        var results: [SyncPushResultItem] = []
        for op in request.ops {
            cursor += 1
            pushedOpIDs.append(op.opID)
            results.append(SyncPushResultItem(opID: op.opID, status: "applied", entityID: op.entityID, syncRev: cursor))
        }
        return SyncPushResponse(cursor: pushResponseCursor ?? cursor, results: results)
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        pullSinceCursors.append(cursor)
        return SyncPullResponse(
            cursor: pullCursor,
            epoch: pullEpoch ?? epoch,
            reset: false,
            todos: deltaTodosBySince[cursor] ?? []
        )
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        attemptedUploadFilenames.append(filename)
        if let err = uploadErrorsByFilename[filename] {
            throw err
        }
        uploadedFilenames.append(filename)
        return TonaDocument(
            id: "doc-\(filename)",
            origName: filename,
            title: filename,
            folder: "Inbox",
            docDate: "2026-04-15",
            amount: "-"
        )
    }
}
