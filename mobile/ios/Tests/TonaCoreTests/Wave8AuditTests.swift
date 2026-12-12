// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class Wave8AuditTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-wave8-audit-\(UUID().uuidString)", isDirectory: true)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testResolvedAccessGroupValidationAndInfoPlistSanity() throws {
        let validGroup = "ABCDE12345.com.tobiasnawa.tona.mobile.shared"
        XCTAssertEqual(KeychainAccessGroupPolicy.resolved(validGroup), validGroup)
        XCTAssertEqual(KeychainAccessGroupPolicy.resolved("  \(validGroup)  "), validGroup)

        let invalidInputs: [String?] = [
            nil,
            "",
            "   ",
            "com.tobiasnawa.tona.mobile.shared",
            ".com.tobiasnawa.tona.mobile.shared",
            "$(AppIdentifierPrefix)com.tobiasnawa.tona.mobile.shared",
            "abcde12345.com.tobiasnawa.tona.mobile.shared",
            "ABCDE1234.com.tobiasnawa.tona.mobile.shared",
            "ABCDE123456.com.tobiasnawa.tona.mobile.shared",
            "ABCDE12345.",
            "ABCDE12345..shared",
            "ABCDE12345.com.tobiasnawa.tona mobile",
        ]
        for candidate in invalidInputs {
            XCTAssertNil(
                KeychainAccessGroupPolicy.resolved(candidate),
                "Expected invalid access group to fall back to nil: \(String(describing: candidate))"
            )
        }

        #if canImport(Security)
        XCTAssertEqual(KeychainSessionStore.resolvedAccessGroup(validGroup), validGroup)
        for candidate in invalidInputs {
            XCTAssertNil(KeychainSessionStore.resolvedAccessGroup(candidate))
        }
        #endif

        let root = iosRootURL()
        let appPlist = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Info.plist"),
            encoding: .utf8
        )
        let sharePlist = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/Info.plist"),
            encoding: .utf8
        )
        XCTAssertFalse(appPlist.contains("$(AppIdentifierPrefix)"))
        XCTAssertFalse(appPlist.contains("TonaKeychainAccessGroup"))
        XCTAssertFalse(sharePlist.contains("$(AppIdentifierPrefix)"))
        XCTAssertFalse(sharePlist.contains("TonaKeychainAccessGroup"))

        let appEntitlements = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/TonaApp.entitlements"),
            encoding: .utf8
        )
        let shareEntitlements = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/TonaShareExtension.entitlements"),
            encoding: .utf8
        )
        XCTAssertTrue(appEntitlements.contains("$(AppIdentifierPrefix)com.tobiasnawa.tona.mobile.shared"))
        XCTAssertTrue(shareEntitlements.contains("$(AppIdentifierPrefix)com.tobiasnawa.tona.mobile.shared"))

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        let shareVC = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/ShareViewController.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(appState.contains("KeychainSessionStore(accessGroup: nil)"))
        XCTAssertTrue(shareVC.contains("KeychainSessionStore(accessGroup: nil)"))
    }

    func testConflictCopyAndRemoteSyncRevAdvanceTriggerNoteRefetch() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        try await store.seedIfEmpty(
            todos: [],
            notes: [
                CachedNote(
                    path: "ops/runbook.md",
                    name: "Runbook",
                    text: "Initial v1",
                    rev: "r1",
                    syncRev: 1,
                    contentRev: "r1",
                    bodyLoaded: true
                ),
            ],
            documents: [],
            chats: []
        )

        let needsBefore = await store.noteNeedsRemoteFetch(path: "ops/runbook.md")
        XCTAssertFalse(needsBefore)

        let transport = Wave8ConflictSyncTransport(
            conflictPath: "ops/runbook-conflict.md",
            deltaSyncRev: 2
        )
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)

        let saved = try await engine.saveNote(
            path: "ops/runbook.md",
            name: "Runbook",
            text: "Stale mobile draft",
            baseRev: "r1",
            syncRev: 1
        )
        XCTAssertEqual(saved.text, "")
        XCTAssertEqual(saved.syncRev, 2)

        let needsAfterConflict = await store.noteNeedsRemoteFetch(path: "ops/runbook.md")
        XCTAssertTrue(needsAfterConflict)
        let notices = await store.conflictNotices()
        XCTAssertEqual(notices.first?.originalPath, "ops/runbook.md")
        XCTAssertEqual(notices.first?.conflictCopyPath, "ops/runbook-conflict.md")

        // Caching the refetched authoritative page clears the invalidation flag.
        try await store.cacheNotePage(
            NotePage(
                path: "ops/runbook.md",
                name: "Runbook",
                text: "Desktop authoritative v2",
                rev: "r2",
                syncRev: 2
            )
        )
        let needsAfterRefetch = await store.noteNeedsRemoteFetch(path: "ops/runbook.md")
        XCTAssertFalse(needsAfterRefetch)
        let cachedAfterRefetch = await store.cachedNotePage(path: "ops/runbook.md")
        XCTAssertEqual(cachedAfterRefetch?.text, "Desktop authoritative v2")
        XCTAssertEqual(cachedAfterRefetch?.syncRev, 2)

        // A later remote sync_rev advance with metadata-only delta invalidates the cached body again.
        try await store.applyPullDelta(
            SyncPullResponse(
                cursor: 30,
                epoch: "ep-1",
                notes: [
                    CachedNote(
                        path: "ops/runbook.md",
                        name: "Runbook",
                        text: "",
                        rev: "r3",
                        syncRev: 3,
                        contentRev: "r3"
                    ),
                ]
            )
        )
        let needsAfterRemoteAdvance = await store.noteNeedsRemoteFetch(path: "ops/runbook.md")
        XCTAssertTrue(needsAfterRemoteAdvance)

        // A genuinely empty page fetched from the server stays loaded across same-rev metadata deltas.
        try await store.cacheNotePage(
            NotePage(
                path: "ops/runbook.md",
                name: "Runbook",
                text: "",
                rev: "r3",
                syncRev: 3
            )
        )
        let needsForEmptyLoaded = await store.noteNeedsRemoteFetch(path: "ops/runbook.md")
        XCTAssertFalse(needsForEmptyLoaded)
        try await store.applyPullDelta(
            SyncPullResponse(
                cursor: 31,
                epoch: "ep-1",
                notes: [
                    CachedNote(
                        path: "ops/runbook.md",
                        name: "Runbook",
                        text: "",
                        rev: "r3",
                        syncRev: 3,
                        contentRev: "r3"
                    ),
                ]
            )
        )
        let needsAfterSameRevDelta = await store.noteNeedsRemoteFetch(path: "ops/runbook.md")
        XCTAssertFalse(needsAfterSameRevDelta)

        let root = iosRootURL()
        let detailView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NoteDetailView.swift"),
            encoding: .utf8
        )
        let workspaceVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(detailView.contains("await workspaceVM.noteNeedsRemoteFetch("))
        XCTAssertTrue(detailView.contains("await workspaceVM.fetchNotePage("))
        XCTAssertTrue(detailView.contains("await reloadIfInvalidated()"))
        XCTAssertTrue(detailView.contains(".onChange(of: appState.syncSnapshot)"))
        XCTAssertTrue(workspaceVM.contains("await offlineStore.noteNeedsRemoteFetch(path: cleanPath)"))
    }
}

private final class Wave8ConflictSyncTransport: SyncTransportProtocol, Sendable {
    private let conflictPath: String
    private let deltaSyncRev: Int64

    init(conflictPath: String, deltaSyncRev: Int64) {
        self.conflictPath = conflictPath
        self.deltaSyncRev = deltaSyncRev
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        let results = request.ops.map { op in
            SyncPushResultItem(
                opID: op.opID,
                status: "conflict_copy",
                entityID: op.entityID,
                conflictCopy: conflictPath
            )
        }
        return SyncPushResponse(cursor: 20, results: results)
    }

    func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        SyncPullResponse(
            cursor: max(cursor, 20),
            epoch: epoch ?? "ep-1",
            notes: [
                CachedNote(
                    path: "ops/runbook.md",
                    name: "Runbook",
                    text: "",
                    rev: "r\(deltaSyncRev)",
                    syncRev: deltaSyncRev,
                    contentRev: "r\(deltaSyncRev)"
                ),
            ]
        )
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        throw URLError(.unsupportedURL)
    }
}
