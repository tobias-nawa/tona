// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

private actor BlockingPullSyncTransport: SyncTransportProtocol {
    private var pullEnteredContinuation: CheckedContinuation<Void, Never>?
    private var pullEntered = false
    private var releasePullContinuation: CheckedContinuation<Void, Never>?
    private var pullReleased = false

    func waitForPullStart() async {
        if pullEntered { return }
        await withCheckedContinuation { continuation in
            pullEnteredContinuation = continuation
        }
    }

    func releasePull() {
        pullReleased = true
        releasePullContinuation?.resume()
        releasePullContinuation = nil
    }

    func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        SyncPushResponse(cursor: 1, results: [])
    }

    func pullSyncDelta(since clientCursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        pullEntered = true
        pullEnteredContinuation?.resume()
        pullEnteredContinuation = nil

        if !pullReleased {
            await withCheckedContinuation { continuation in
                releasePullContinuation = continuation
            }
        }
        return SyncPullResponse(
            cursor: 42,
            epoch: "ep-stale",
            reset: false,
            todos: [TodoItem(id: "stale-todo", title: "Should not repopulate after sign-out")],
            notes: [],
            documents: [],
            chats: []
        )
    }

    func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        TonaDocument(
            id: "doc-1",
            origName: filename,
            title: filename,
            folder: "Inbox",
            docDate: "Today",
            amount: "-"
        )
    }
}

final class Audit942HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit942-\(UUID().uuidString)", isDirectory: true)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testInFlightPullDoesNotRepopulateStoreAfterTransportDetachAndReset() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let transport = BlockingPullSyncTransport()
        let engine = SyncEngine(store: store, transport: transport)

        let syncTask = Task {
            await engine.syncNow()
        }
        await transport.waitForPullStart()

        await engine.setTransport(nil)
        try await store.reset()
        await transport.releasePull()
        _ = await syncTask.value

        let todos = await store.activeTodos()
        let cursor = await store.syncCursor()
        XCTAssertTrue(todos.isEmpty, "Stale in-flight pull must not repopulate todos after sign-out")
        XCTAssertEqual(cursor, 0, "Stale in-flight pull must not advance sync cursor after sign-out")
    }

    func testMissingBlobUploadIsQuarantinedDuringSync() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let transport = MockSyncTransport()
        let engine = SyncEngine(store: store, transport: transport)

        let queued = try await store.queueUpload(filename: "missing.pdf", data: Data([0x25, 0x50, 0x44, 0x46]))
        let blobURL = dir.appendingPathComponent("uploads", isDirectory: true)
            .appendingPathComponent(queued.localFileName)
        try FileManager.default.removeItem(at: blobURL)

        let snap = await engine.syncNow()
        let remaining = await store.pendingUploads()
        let rejected = await store.rejectedUploads()

        XCTAssertEqual(remaining.count, 0)
        XCTAssertEqual(snap.pendingUploadsCount, 0)
        XCTAssertEqual(rejected.count, 1)
        XCTAssertEqual(rejected.first?.filename, "missing.pdf")
        // The reason follows the system language, so compare against the catalog instead of English text.
        let expectedReason = L10n.t(
            "error.sync.uploadFileMissing",
            language: L10n.systemDefault(),
            args: ["filename": "missing.pdf"]
        )
        XCTAssertEqual(rejected.first?.reason, expectedReason)
    }

    func testMarkdownLinkSanitizerAllowsOnlyBareHttpsLinks() throws {
        let allowed = MarkdownLinkSanitizer.inlineAttributed("[Docs](https://example.com/a)")
        let allowedLinks = allowed.runs.compactMap(\.link)
        let expectedURL = try XCTUnwrap(URL(string: "https://example.com/a"))
        XCTAssertEqual(allowedLinks, [expectedURL])

        let blockedCases = [
            "[Pair](tona://pair?host=evil&token=abc)",
            "[Call](tel:+1234567890)",
            "[Run](shortcuts://run-shortcut?name=exfil)",
            "[PlainHTTP](http://example.com/path)",
            "[UserInfo](https://user:pass@example.com/secret)",
        ]
        for markdown in blockedCases {
            let rendered = MarkdownLinkSanitizer.inlineAttributed(markdown)
            let links = rendered.runs.compactMap(\.link)
            XCTAssertTrue(links.isEmpty, "Expected no .link attribute for \(markdown), got \(links)")
            XCTAssertFalse(String(rendered.characters).isEmpty)
        }
    }

    func testAppStateSignOutDetachesSyncBeforeResetAndRenderersUseSanitizer() throws {
        let root = iosRootURL()
        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        let funcStart = try XCTUnwrap(appState.range(of: "public func signOut(revokeAll: Bool)"))
        let signOutSlice = appState[funcStart.lowerBound...]
        let stopRange = try XCTUnwrap(signOutSlice.range(of: "await sync.stopReachabilityMonitoring()"))
        let detachRange = try XCTUnwrap(signOutSlice.range(of: "await sync.attachTransport(nil)"))
        let signOutRange = try XCTUnwrap(signOutSlice.range(of: "await auth.signOut("))
        XCTAssertLessThan(stopRange.lowerBound, signOutRange.lowerBound)
        XCTAssertLessThan(detachRange.lowerBound, signOutRange.lowerBound)

        let mdBody = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Theme/MarkdownBodyView.swift"),
            encoding: .utf8
        )
        let chatViews = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Chat/ChatMessageViews.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(mdBody.contains("MarkdownLinkSanitizer.inlineAttributed("))
        XCTAssertTrue(chatViews.contains("MarkdownLinkSanitizer.inlineAttributed("))
    }
}
