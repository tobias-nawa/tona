// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class Wave9AuditTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-wave9-audit-\(UUID().uuidString)", isDirectory: true)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testSaveNoteOfflineRefusesUnloadedSnapshotStubAndFragmentPath() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        try await store.cacheRemoteSnapshot(
            notes: [
                CachedNote(
                    path: "ops/runbook.md",
                    name: "Runbook",
                    text: "",
                    rev: "r4",
                    syncRev: 4,
                    contentRev: "r4",
                    bodyLoaded: false
                ),
            ]
        )

        do {
            _ = try await store.saveNoteOffline(
                path: "ops/runbook.md",
                name: "Runbook",
                text: "Accidental blank overwrite",
                baseRev: "r4",
                syncRev: 4
            )
            XCTFail("Expected saveNoteOffline to reject unloaded cached note")
        } catch let error as OfflineWorkspaceError {
            XCTAssertEqual(error, .noteBodyNotLoaded(path: "ops/runbook.md"))
        }

        do {
            _ = try await store.saveNoteOffline(
                path: "ops/runbook.md#12",
                name: "Runbook",
                text: "Fragment bypass attempt",
                baseRev: "r4",
                syncRev: 4
            )
            XCTFail("Expected saveNoteOffline to normalize line fragment and reject unloaded note")
        } catch let error as OfflineWorkspaceError {
            XCTAssertEqual(error, .noteBodyNotLoaded(path: "ops/runbook.md"))
        }

        let outboxAfterStub = await store.outbox()
        XCTAssertTrue(outboxAfterStub.isEmpty)
        let cachedStub = await store.cachedNote(path: "ops/runbook.md")
        XCTAssertEqual(cachedStub?.bodyLoaded, false)
        XCTAssertEqual(cachedStub?.text, "")
        XCTAssertEqual(cachedStub?.syncRev, 4)
    }

    func testSaveNoteOfflineRefusesInvalidatedNoteAfterRemoteSyncRevAdvance() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        try await store.cacheNotePage(
            NotePage(
                path: "ops/runbook.md",
                name: "Runbook",
                text: "Server v4 body",
                rev: "r4",
                syncRev: 4
            )
        )
        try await store.applyPullDelta(
            SyncPullResponse(
                cursor: 10,
                epoch: "ep-1",
                notes: [
                    CachedNote(
                        path: "ops/runbook.md",
                        name: "Runbook",
                        text: "",
                        rev: "r5",
                        syncRev: 5,
                        contentRev: "r5"
                    ),
                ]
            )
        )

        do {
            _ = try await store.saveNoteOffline(
                path: "ops/runbook.md",
                name: "Runbook",
                text: "Stale edit after remote invalidation",
                baseRev: "r5",
                syncRev: 5
            )
            XCTFail("Expected saveNoteOffline to reject invalidated cached note")
        } catch let error as OfflineWorkspaceError {
            XCTAssertEqual(error, .noteBodyNotLoaded(path: "ops/runbook.md"))
        }

        let outboxAfterInvalidation = await store.outbox()
        XCTAssertTrue(outboxAfterInvalidation.isEmpty)
        let cachedInvalidated = await store.cachedNote(path: "ops/runbook.md")
        XCTAssertEqual(cachedInvalidated?.bodyLoaded, false)
        XCTAssertEqual(cachedInvalidated?.text, "")
        XCTAssertEqual(cachedInvalidated?.syncRev, 5)
    }

    func testSaveNoteOfflineAllowsLoadedEmptyNoteNewNoteAndPendingNote() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        // Brand-new note (not in cache) saves cleanly.
        let (createdPage, createdOp) = try await store.saveNoteOffline(
            path: "notes/fresh.md",
            name: "Fresh",
            text: "Brand new note",
            baseRev: "",
            syncRev: nil
        )
        XCTAssertEqual(createdPage.text, "Brand new note")
        XCTAssertEqual(createdOp.entityID, "notes/fresh.md")
        let cachedFresh = await store.cachedNote(path: "notes/fresh.md")
        XCTAssertEqual(cachedFresh?.bodyLoaded, true)

        // Genuinely empty note fetched from server (bodyLoaded == true) saves cleanly.
        try await store.cacheNotePage(
            NotePage(
                path: "notes/empty.md",
                name: "Empty",
                text: "",
                rev: "r2",
                syncRev: 2
            )
        )
        let (savedEmpty, emptyOp1) = try await store.saveNoteOffline(
            path: "notes/empty.md",
            name: "Empty",
            text: "First paragraph",
            baseRev: "r2",
            syncRev: 2
        )
        XCTAssertEqual(savedEmpty.text, "First paragraph")
        XCTAssertEqual(emptyOp1.baseRev, 2)

        // Re-editing a note that already has a pending note.save op succeeds and coalesces.
        let (resaved, emptyOp2) = try await store.saveNoteOffline(
            path: "notes/empty.md",
            name: "Empty",
            text: "Second paragraph",
            baseRev: "r2",
            syncRev: 2
        )
        XCTAssertEqual(resaved.text, "Second paragraph")
        XCTAssertEqual(emptyOp2.baseRev, 2)
        let pendingOps = await store.outbox().filter { $0.kind == .noteSave && $0.entityID == "notes/empty.md" }
        XCTAssertEqual(pendingOps.count, 1)
        XCTAssertEqual(pendingOps.first?.payload.text, "Second paragraph")
    }

    func testNoteDetailViewGuardsUnloadedEditMode() throws {
        let root = iosRootURL()
        let detailView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NoteDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(detailView.contains("@State private var isBodyLoaded = false"))
        XCTAssertTrue(detailView.contains(".disabled(!isEditing && (isReloading || !isBodyLoaded))"))
        XCTAssertTrue(detailView.contains("guard !isReloading, isBodyLoaded else { return }"))
        XCTAssertTrue(detailView.contains("let needsFetch = await workspaceVM.noteNeedsRemoteFetch("))
    }
}
