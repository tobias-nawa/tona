// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

/// A rejected `note.save` draft is the only copy of an offline edit. It survives a note that is gone on the server
/// and is dropped only when the note became local-scope.
final class AuditA34DraftKeepTests: XCTestCase {
    private let notePath = "shared/draft-note.md"

    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audita34draft-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func seededEngineWithDraft(
        store: OfflineWorkspaceStore
    ) async throws -> SyncEngine {
        let note = CachedNote(
            path: notePath, name: "Draft", text: "Body", rev: "r1", syncRev: 1, contentRev: "r1", bodyLoaded: true
        )
        try await store.seedIfEmpty(todos: [], notes: [note], documents: [], chats: [])
        let gen = await store.storeGeneration
        // The first sync (cursor 0) is a reset pull that still lists the note, so the rejected draft stays.
        let rejecting = AuditA34DraftTransport(
            rejectNotes: true, pullResponse: SyncPullResponse(cursor: 10, notes: [note])
        )
        let engine = SyncEngine(store: store, transport: rejecting, initialOffline: false)
        _ = try await engine.saveNoteIfCurrent(
            path: notePath, name: "Draft", text: "Offline edit", baseRev: "r1", syncRev: 1, expectedStoreGeneration: gen
        )
        let drafts = await store.rejectedOps()
        XCTAssertEqual(drafts.first?.draftText, "Offline edit")
        return engine
    }

    func testResetSnapshotWithoutTheNoteKeepsRejectedDraft() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let engine = try await seededEngineWithDraft(store: store)

        await engine.setTransport(AuditA34DraftTransport(
            rejectNotes: false, pullResponse: SyncPullResponse(cursor: 20, reset: true)
        ))
        _ = await engine.syncNow()

        let cached = await store.cachedNote(path: notePath)
        XCTAssertNil(cached)
        let drafts = await store.rejectedOps()
        XCTAssertEqual(drafts.first?.draftText, "Offline edit")
    }

    func testIncrementalDeleteKeepsRejectedDraft() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let engine = try await seededEngineWithDraft(store: store)

        let deleted = CachedNote(path: notePath, name: "Draft", text: "", rev: "2", syncRev: 2, deletedAt: Date())
        await engine.setTransport(AuditA34DraftTransport(
            rejectNotes: false, pullResponse: SyncPullResponse(cursor: 21, notes: [deleted])
        ))
        _ = await engine.syncNow()

        let cached = await store.cachedNote(path: notePath)
        XCTAssertNil(cached)
        let drafts = await store.rejectedOps()
        XCTAssertEqual(drafts.first?.draftText, "Offline edit")
    }

    func testLocalScopeExclusionDropsRejectedDraft() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let engine = try await seededEngineWithDraft(store: store)

        let localNote = CachedNote(
            path: notePath, name: "Draft", text: "", rev: "2", syncRev: 2, scope: "local"
        )
        await engine.setTransport(AuditA34DraftTransport(
            rejectNotes: false, pullResponse: SyncPullResponse(cursor: 22, notes: [localNote])
        ))
        _ = await engine.syncNow()

        let drafts = await store.rejectedOps()
        XCTAssertTrue(drafts.isEmpty)
    }

    func testResetSnapshotWithLocalScopeNoteDropsRejectedDraft() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let engine = try await seededEngineWithDraft(store: store)

        let localNote = CachedNote(
            path: notePath, name: "Draft", text: "", rev: "2", syncRev: 2, scope: "local"
        )
        await engine.setTransport(AuditA34DraftTransport(
            rejectNotes: false, pullResponse: SyncPullResponse(cursor: 23, reset: true, notes: [localNote])
        ))
        _ = await engine.syncNow()

        let drafts = await store.rejectedOps()
        XCTAssertTrue(drafts.isEmpty)
    }
}

private actor AuditA34DraftTransport: SyncTransportProtocol {
    let rejectNotes: Bool
    let pullResponse: SyncPullResponse

    init(rejectNotes: Bool, pullResponse: SyncPullResponse) {
        self.rejectNotes = rejectNotes
        self.pullResponse = pullResponse
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        let results = request.ops.map { op -> SyncPushResultItem in
            if op.kind == .noteSave, rejectNotes {
                return SyncPushResultItem(opID: op.opID, status: "rejected", entityID: op.entityID, message: "rejected")
            }
            return SyncPushResultItem(opID: op.opID, status: "applied", entityID: op.entityID, noteRev: op.baseRev + 1)
        }
        return SyncPushResponse(results: results)
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        pullResponse
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        TonaDocument(id: "d-1", origName: filename, title: filename, folder: "Inbox", docDate: "2026-12-15", amount: "-")
    }
}
