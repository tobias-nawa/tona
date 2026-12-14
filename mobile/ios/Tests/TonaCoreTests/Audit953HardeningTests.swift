// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class Audit953HardeningTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-audit953-\(UUID().uuidString)", isDirectory: true)
    }

    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func stageTempFile(in dir: URL, name: String, bytes: Data = Data([0x25, 0x50, 0x44, 0x46])) throws -> URL {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent(name)
        try bytes.write(to: url)
        return url
    }

    func testShareUploadPolicyClassifiesRevocationPermanentAndTransientErrors() {
        let unauthMsg = "Please re-pair"
        for code in ["signed_out", "bad_token"] {
            XCTAssertEqual(
                ShareUploadPolicy.classify(
                    error: TonaAPIError(statusCode: 401, code: code, message: "Expired"),
                    unauthorizedMessage: unauthMsg
                ),
                .revokeAndWipe(message: unauthMsg)
            )
        }
        XCTAssertEqual(
            ShareUploadPolicy.classify(
                error: TonaAPIError(statusCode: 401, code: "http_401", message: "Captive portal"),
                unauthorizedMessage: unauthMsg
            ),
            .enqueueOffline
        )
        XCTAssertEqual(
            ShareUploadPolicy.classify(
                error: TonaAPIError(statusCode: 403, code: "forbidden", message: "Forbidden"),
                unauthorizedMessage: unauthMsg
            ),
            .enqueueOffline
        )
        for code in [400, 413, 415, 422] {
            let err = TonaAPIError(statusCode: code, code: "http_\(code)", message: "Rejected \(code)")
            XCTAssertEqual(
                ShareUploadPolicy.classify(error: err, unauthorizedMessage: unauthMsg),
                .rejectPermanent(message: "Rejected \(code)")
            )
        }
        let transient = TonaAPIError(statusCode: 503, code: "http_503", message: "Unavailable")
        XCTAssertEqual(
            ShareUploadPolicy.classify(error: transient, unauthorizedMessage: unauthMsg),
            .enqueueOffline
        )
    }

    func testShareUploadBatchWipesStoreAndSkipsInboxOnTonaRevocation401() async throws {
        for errorCode in ["signed_out", "bad_token"] {
            let baseDir = makeTempDirectory()
            let stageDir = makeTempDirectory()
            defer {
                try? FileManager.default.removeItem(at: baseDir)
                try? FileManager.default.removeItem(at: stageDir)
            }

            let store = OfflineWorkspaceStore(directoryURL: baseDir, cachePersistDebounceNanoseconds: 0)
            try await store.cacheRemoteSnapshot(todos: [TodoItem(id: "t-secret", title: "Private task")])
            let sessionStore = InMemorySessionStore(
                initial: PairedSession(
                    serverName: "Home",
                    baseURL: URL(string: "http://127.0.0.1:8667")!,
                    cookieHeader: "tona_app_8667=stale",
                    transport: .lan,
                    deviceToken: "revoked"
                )
            )
            let file1 = try stageTempFile(in: stageDir, name: "a.pdf")
            let file2 = try stageTempFile(in: stageDir, name: "b.pdf")
            let items = [
                ShareUploadBatchItem(fileURL: file1, filename: "a.pdf", mimeType: "application/pdf"),
                ShareUploadBatchItem(fileURL: file2, filename: "b.pdf", mimeType: "application/pdf"),
            ]

            let summary = await ShareUploadPolicy.processBatch(
                items: items,
                unauthorizedMessage: "Re-pair required",
                baseDirectory: baseDir,
                offlineStore: store,
                sessionStore: sessionStore
            ) { _ in
                throw TonaAPIError(statusCode: 401, code: errorCode, message: "Denied")
            }

            XCTAssertTrue(summary.authRevoked)
            XCTAssertEqual(summary.queuedCount, 0)
            XCTAssertEqual(summary.lastError, "Re-pair required")
            XCTAssertNil(sessionStore.load(), "Session must be cleared on Tona 401 \(errorCode)")
            let remainingTodos = await store.activeTodos()
            XCTAssertTrue(remainingTodos.isEmpty, "Offline workspace must be wiped on Tona 401 \(errorCode)")
            let drained = try await store.drainShareInbox(expectedOrigin: "http://127.0.0.1:8667")
            XCTAssertTrue(drained.isEmpty, "ShareInbox must not receive files on Tona 401 \(errorCode)")
            XCTAssertFalse(FileManager.default.fileExists(atPath: file1.path))
            XCTAssertFalse(FileManager.default.fileExists(atPath: file2.path))
        }
    }

    func testShareUploadBatchRejectsPermanent4xxAndQueuesTransientErrors() async throws {
        let baseDir = makeTempDirectory()
        let stageDir = makeTempDirectory()
        defer {
            try? FileManager.default.removeItem(at: baseDir)
            try? FileManager.default.removeItem(at: stageDir)
        }

        let store = OfflineWorkspaceStore(directoryURL: baseDir, cachePersistDebounceNanoseconds: 0)
        try await store.cacheRemoteSnapshot(todos: [TodoItem(id: "t-keep", title: "Keep me")])
        let hostSession = PairedSession(
            serverName: "Home",
            baseURL: URL(string: "http://127.0.0.1:8667")!,
            cookieHeader: "tona_app_8667=ok",
            transport: .lan,
            deviceToken: "dev-tok",
            deviceID: "dev-953"
        )
        let sessionStore = InMemorySessionStore(initial: hostSession)

        for code in [400, 413, 415, 422] {
            let file = try stageTempFile(in: stageDir, name: "bad-\(code).pdf")
            let item = ShareUploadBatchItem(fileURL: file, filename: "bad-\(code).pdf", mimeType: "application/pdf")
            let summary = await ShareUploadPolicy.processBatch(
                items: [item],
                unauthorizedMessage: "Re-pair required",
                baseDirectory: baseDir,
                offlineStore: store,
                sessionStore: sessionStore,
                expectedSession: hostSession
            ) { _ in
                throw TonaAPIError(statusCode: code, code: "http_\(code)", message: "Permanent \(code)")
            }

            XCTAssertFalse(summary.authRevoked)
            XCTAssertEqual(summary.queuedCount, 0)
            XCTAssertEqual(summary.lastError, "Permanent \(code)")
            XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
        }
        let todosAfterPermanent = await store.activeTodos()
        XCTAssertEqual(todosAfterPermanent.count, 1, "Permanent 4xx must not wipe offline store")
        let inboxAfterPermanent = try await store.drainShareInbox(
            expectedOrigin: "http://127.0.0.1:8667",
            expectedDeviceID: "dev-953"
        )
        XCTAssertTrue(inboxAfterPermanent.isEmpty, "Permanent 4xx must not enqueue into ShareInbox")

        let transientFile = try stageTempFile(in: stageDir, name: "offline.pdf")
        let transientItem = ShareUploadBatchItem(
            fileURL: transientFile,
            filename: "offline.pdf",
            mimeType: "application/pdf"
        )
        let queuedSummary = await ShareUploadPolicy.processBatch(
            items: [transientItem],
            unauthorizedMessage: "Re-pair required",
            baseDirectory: baseDir,
            offlineStore: store,
            sessionStore: sessionStore,
            expectedSession: hostSession
        ) { _ in
            throw TonaAPIError(statusCode: 503, code: "http_503", message: "Host asleep")
        }

        XCTAssertFalse(queuedSummary.authRevoked)
        XCTAssertEqual(queuedSummary.queuedCount, 1)
        let drained = try await store.drainShareInbox(
            expectedOrigin: "http://127.0.0.1:8667",
            expectedDeviceID: "dev-953"
        )
        XCTAssertEqual(drained.count, 1)
        XCTAssertEqual(drained.first?.filename, "offline.pdf")
    }

    func testSyncEngineManualOfflineResetRestoresOnlineState() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let engine = SyncEngine(store: store, transport: nil, initialOffline: false)

        await engine.setManualOffline(true)
        let offline = await engine.isOnline
        XCTAssertFalse(offline)

        await engine.setManualOffline(false)
        let online = await engine.isOnline
        XCTAssertTrue(online)
    }

    func testIOSAppStateNoteAutosaveAndShareExtensionGuards() throws {
        let root = iosRootURL()

        let shareVC = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaShareExtension/ShareViewController.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(shareVC.contains("ShareUploadPolicy.processBatch("))

        let noteView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NoteDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(noteView.contains(".onDisappear"))
        XCTAssertTrue(noteView.contains("commitPendingEdit(exitEditing: true)"))
        XCTAssertTrue(noteView.contains("commitPendingEdit(exitEditing: false)"))
        XCTAssertTrue(noteView.contains("guard isEditing, isBodyLoaded, let outgoingPage = page"))

        let workspaceVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(workspaceVM.contains("self.selectedFolder = \"all\""))
        XCTAssertTrue(workspaceVM.contains("self.documentFolders = []"))
        XCTAssertTrue(workspaceVM.contains("self.todoLists = []"))
        XCTAssertTrue(workspaceVM.contains("self.todoCounts = TodoCounts()"))
        XCTAssertTrue(workspaceVM.contains("self.pendingUploads = []"))
        XCTAssertTrue(workspaceVM.contains("self.searchQuery = \"\""))
        XCTAssertTrue(workspaceVM.contains("self.errorMessage = nil"))

        let chatVM = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/ChatViewModel.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(chatVM.contains("self.drawerSearch = \"\""))
        XCTAssertTrue(chatVM.contains("self.models = []"))

        let appState = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/AppState.swift"),
            encoding: .utf8
        )
        let resetCount = appState.components(separatedBy: "await sync.resetManualOffline()").count - 1
        XCTAssertEqual(
            resetCount,
            4,
            "AppState must reset manual offline mode in pair, signOut, handleAuthRevoked, and enterOfflineDemo"
        )
    }
}
