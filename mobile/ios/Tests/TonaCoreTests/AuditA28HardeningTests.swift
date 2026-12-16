// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class AuditA28HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audita28-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func readWorkspaceStateText(in dir: URL) throws -> String {
        try String(contentsOf: dir.appendingPathComponent("workspace-state.json"), encoding: .utf8)
    }

    #if os(iOS) || os(macOS)
    private func assertExcludedFromBackup(
        _ url: URL,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let values = try url.resourceValues(forKeys: [.isExcludedFromBackupKey])
        XCTAssertEqual(
            values.isExcludedFromBackup,
            true,
            "Expected \(url.lastPathComponent) to be excluded from iCloud and device backups",
            file: file,
            line: line
        )
    }
    #endif

    // MARK: - 1. Backup exclusion for OfflineWorkspaceStore, ShareInbox, and ShareAttachmentStager

    func testOfflineStoreAndShareInboxExcludeStorageFromBackup() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseDir = dir.appendingPathComponent("TonaOffline", isDirectory: true)
        let store = OfflineWorkspaceStore(directoryURL: baseDir, cachePersistDebounceNanoseconds: 0)
        await store.preload()
        let upload = try await store.queueUpload(
            filename: "invoice.pdf",
            mimeType: "application/pdf",
            data: Data("sensitive-pdf".utf8)
        )

        let shareMeta = try ShareInbox.enqueueData(
            Data("shared-secret".utf8),
            filename: "receipt.pdf",
            mimeType: "application/pdf",
            targetOrigin: "https://tona.local:8667",
            baseDirectory: baseDir
        )

        let stateURL = baseDir.appendingPathComponent("workspace-state.json")
        let uploadsDir = baseDir.appendingPathComponent("uploads", isDirectory: true)
        let uploadFileURL = uploadsDir.appendingPathComponent(upload.localFileName)
        let inboxDir = ShareInbox.directoryURL(baseDirectory: baseDir)
        let inboxPayloadURL = inboxDir.appendingPathComponent(shareMeta.payloadFileName)
        let inboxMetaURL = inboxDir.appendingPathComponent("\(shareMeta.id).json")

        let fm = FileManager.default
        XCTAssertTrue(fm.fileExists(atPath: stateURL.path))
        XCTAssertTrue(fm.fileExists(atPath: uploadFileURL.path))
        XCTAssertTrue(fm.fileExists(atPath: inboxPayloadURL.path))
        XCTAssertTrue(fm.fileExists(atPath: inboxMetaURL.path))

        #if os(iOS) || os(macOS)
        try assertExcludedFromBackup(baseDir)
        try assertExcludedFromBackup(uploadsDir)
        try assertExcludedFromBackup(stateURL)
        try assertExcludedFromBackup(uploadFileURL)
        try assertExcludedFromBackup(inboxDir)
        try assertExcludedFromBackup(inboxPayloadURL)
        try assertExcludedFromBackup(inboxMetaURL)
        #endif
    }

    func testOrphanedOfflineStoreResetPolicy() {
        // Cold launch with no stored Keychain session outside UI testing must wipe orphaned state.
        XCTAssertTrue(LocalStorageProtection.shouldResetOrphanedOfflineStore(
            isUITesting: false,
            isPairing: false,
            hasActiveDemoSession: false,
            hasStoredSession: false
        ))
        XCTAssertFalse(LocalStorageProtection.shouldResetOrphanedOfflineStore(
            isUITesting: true,
            isPairing: false,
            hasActiveDemoSession: false,
            hasStoredSession: false
        ))
        XCTAssertFalse(LocalStorageProtection.shouldResetOrphanedOfflineStore(
            isUITesting: false,
            isPairing: true,
            hasActiveDemoSession: false,
            hasStoredSession: false
        ))
        XCTAssertFalse(LocalStorageProtection.shouldResetOrphanedOfflineStore(
            isUITesting: false,
            isPairing: false,
            hasActiveDemoSession: true,
            hasStoredSession: false
        ))
        XCTAssertFalse(LocalStorageProtection.shouldResetOrphanedOfflineStore(
            isUITesting: false,
            isPairing: false,
            hasActiveDemoSession: false,
            hasStoredSession: true
        ))
    }

    func testBackupExclusionAndOrphanResetWiringInvariants() throws {
        let root = iosRootURL()
        let offlineStoreSrc = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaCore/Sync/OfflineWorkspaceStore.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(offlineStoreSrc.contains("LocalStorageProtection.excludeFromBackup(base)"))
        XCTAssertTrue(offlineStoreSrc.contains("LocalStorageProtection.excludeFromBackup(uploads)"))
        XCTAssertTrue(offlineStoreSrc.contains("LocalStorageProtection.excludeFromBackup(stateFileURL)"))
        XCTAssertTrue(offlineStoreSrc.contains("LocalStorageProtection.excludeFromBackup(url)"))

        let shareInboxSrc = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaCore/Sync/ShareInbox.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(shareInboxSrc.contains("LocalStorageProtection.excludeFromBackup(url.deletingLastPathComponent())"))
        XCTAssertTrue(shareInboxSrc.contains("LocalStorageProtection.excludeFromBackup(url)"))

        let stagerSrc = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/ShareAttachmentStager.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(stagerSrc.contains("LocalStorageProtection.excludeFromBackup(parent.deletingLastPathComponent())"))
        XCTAssertTrue(stagerSrc.contains("LocalStorageProtection.excludeFromBackup(parent)"))
        XCTAssertTrue(stagerSrc.contains("LocalStorageProtection.excludeFromBackup(url)"))

        let bootstrapSrc = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppBootstrap.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(bootstrapSrc.contains("shouldResetOrphanedStore: true"))
        XCTAssertTrue(bootstrapSrc.contains("LocalStorageProtection.shouldResetOrphanedOfflineStore("))

        let syncCoordSrc = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/SyncCoordinator.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(syncCoordSrc.contains("if allowOrphanedReset"))
        XCTAssertTrue(syncCoordSrc.contains("try? await offlineStore.reset()"))

        let appStateSrc = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appStateSrc.contains("shouldResetOrphanedStore: setup.shouldResetOrphanedStore"))
        XCTAssertTrue(appStateSrc.contains("AppBootstrap.shouldResetOrphanedOfflineStore(auth: auth, isUITesting: isUITesting)"))
    }

    // MARK: - 2. HLC deleted_at decoding and fail-closed tombstone semantics

    func testParseISO8601AcceptsSyncV1HLCTimestampsAndRejectsGarbage() {
        let plain = TonaJSONCoding.parseISO8601("2026-12-09T10:05:00Z")
        let hlcNano = TonaJSONCoding.parseISO8601("2026-12-09T10:05:00.000000000Z-dev1")
        let hlcWhole = TonaJSONCoding.parseISO8601("2026-12-09T10:05:00Z-dev2")

        XCTAssertNotNil(plain)
        XCTAssertEqual(hlcNano, plain)
        XCTAssertEqual(hlcWhole, plain)
        XCTAssertNil(TonaJSONCoding.parseISO8601(""))
        XCTAssertNil(TonaJSONCoding.parseISO8601("   "))
        XCTAssertNil(TonaJSONCoding.parseISO8601("not-a-timestamp"))
    }

    func testTodoAndNoteDecodersHonorHLCTombstonesAndFailClosedOnUnparseableValues() throws {
        let decoder = TonaJSONCoding.makeDecoder()
        let expectedDate = try XCTUnwrap(TonaJSONCoding.parseISO8601("2026-12-09T10:05:00Z"))

        let hlcTodoJSON = """
        {
          "id": "t-hlc",
          "title": "Deleted via HLC",
          "done": false,
          "deleted_at": "2026-12-09T10:05:00.000000000Z-dev1",
          "field_clocks": {"deleted_at": "2026-12-09T10:05:00.000000000Z-dev1"},
          "sync_rev": 9
        }
        """
        let hlcTodo = try decoder.decode(TodoItem.self, from: Data(hlcTodoJSON.utf8))
        XCTAssertTrue(hlcTodo.isDeleted)
        XCTAssertEqual(hlcTodo.deletedAt, expectedDate)

        // Plain JSONDecoder without custom date strategy must also decode HLC tombstones safely.
        let hlcTodoDefault = try JSONDecoder().decode(TodoItem.self, from: Data(hlcTodoJSON.utf8))
        XCTAssertTrue(hlcTodoDefault.isDeleted)
        XCTAssertEqual(hlcTodoDefault.deletedAt, expectedDate)

        // Unparseable non-empty deleted_at must fail closed to epoch 0, never nil.
        let opaqueTodoJSON = """
        {
          "id": "t-opaque",
          "title": "Opaque Tombstone",
          "done": false,
          "deleted_at": "opaque-future-hlc-token",
          "sync_rev": 10
        }
        """
        let opaqueTodo = try decoder.decode(TodoItem.self, from: Data(opaqueTodoJSON.utf8))
        XCTAssertTrue(opaqueTodo.isDeleted)
        XCTAssertEqual(opaqueTodo.deletedAt, Date(timeIntervalSince1970: 0))

        // Empty, whitespace, and null deleted_at remain active.
        for rawValue in ["\"\"", "\"   \"", "null"] {
            let activeJSON = "{\"id\":\"t-active\",\"title\":\"Active\",\"done\":false,\"deleted_at\":\(rawValue)}"
            let activeTodo = try decoder.decode(TodoItem.self, from: Data(activeJSON.utf8))
            XCTAssertFalse(activeTodo.isDeleted)
            XCTAssertNil(activeTodo.deletedAt)
        }

        // CachedNote also honors HLC and unparseable non-empty deleted_at without deleted:true.
        let hlcNoteJSON = """
        {
          "path": "notes/hlc-deleted.md",
          "name": "Deleted Note",
          "rev": "5",
          "updated_at": "2026-12-09T10:05:00Z",
          "deleted_at": "2026-12-09T10:05:00.000000000Z-dev1"
        }
        """
        let hlcNote = try decoder.decode(CachedNote.self, from: Data(hlcNoteJSON.utf8))
        XCTAssertTrue(hlcNote.isDeleted)
        XCTAssertEqual(hlcNote.deletedAt, expectedDate)

        let opaqueNoteJSON = """
        {
          "path": "notes/opaque-deleted.md",
          "name": "Opaque Note",
          "rev": "6",
          "updated_at": "2026-12-09T10:05:00Z",
          "deleted_at": "opaque-future-hlc-token"
        }
        """
        let opaqueNote = try decoder.decode(CachedNote.self, from: Data(opaqueNoteJSON.utf8))
        XCTAssertTrue(opaqueNote.isDeleted)
        XCTAssertEqual(opaqueNote.deletedAt, Date(timeIntervalSince1970: 0))
    }

    func testMergeRemoteTodosEvictsHLCDecodedTombstonesInsteadOfResurrecting() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let existing = TodoItem(
            id: "t-evict",
            title: "SecretHLCDeletedTodo",
            sortKey: "U",
            fieldClocks: ["title": "2026-12-09T10:00:00.000000000Z-dev1"],
            syncRev: 1
        )
        let keep = TodoItem(id: "t-keep", title: "Keep Active", sortKey: "V", syncRev: 1)
        try await store.seedIfEmpty(todos: [existing, keep], notes: [], documents: [], chats: [])

        let pullJSON = """
        {
          "protocol_version": 1,
          "cursor": 42,
          "server_time": "2026-12-09T10:06:00Z",
          "todos": [
            {
              "id": "t-evict",
              "title": "SecretHLCDeletedTodo",
              "done": false,
              "sort_key": "U",
              "field_clocks": {"deleted_at": "2026-12-09T10:05:00.000000000Z-dev1"},
              "deleted_at": "2026-12-09T10:05:00.000000000Z-dev1",
              "sync_rev": 2
            },
            {
              "id": "t-never-insert",
              "title": "GhostHLCTombstone",
              "done": false,
              "sort_key": "W",
              "field_clocks": {"deleted_at": "2026-12-09T10:05:01.000000000Z-dev2"},
              "deleted_at": "2026-12-09T10:05:01.000000000Z-dev2",
              "sync_rev": 3
            },
            {
              "id": "t-opaque-tombstone",
              "title": "GhostOpaqueTombstone",
              "done": false,
              "sort_key": "X",
              "deleted_at": "unparseable-tombstone-format",
              "sync_rev": 4
            }
          ],
          "notes": [],
          "documents": [],
          "chats": []
        }
        """
        let delta = try TonaJSONCoding.makeDecoder().decode(SyncPullResponse.self, from: Data(pullJSON.utf8))
        try await store.applyPullDelta(delta)

        let active = await store.activeTodos()
        XCTAssertEqual(active.map(\.id), ["t-keep"])
        let state = await store.currentState()
        XCTAssertEqual(state.todos.map(\.id), ["t-keep"])

        let rawJSON = try readWorkspaceStateText(in: dir)
        for leaked in ["SecretHLCDeletedTodo", "GhostHLCTombstone", "GhostOpaqueTombstone", "t-evict", "t-never-insert", "t-opaque-tombstone"] {
            XCTAssertFalse(rawJSON.contains(leaked), "workspace-state.json must purge \(leaked)")
        }
    }
}
