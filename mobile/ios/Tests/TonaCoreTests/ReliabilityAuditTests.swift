// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class ReliabilityAuditTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-reliability-audit-\(UUID().uuidString)", isDirectory: true)
    }

    func testShareInboxAcceptsAlreadyMovedPayloadOnCrashRetryAndPersistsFirst() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let payload = Data("%PDF-1.7-crash-recovery".utf8)
        let meta = try ShareInbox.enqueueData(
            payload,
            filename: "contract.pdf",
            mimeType: "application/pdf",
            targetOrigin: "http://192.168.1.50:8667",
            baseDirectory: dir
        )

        // Simulate crash after moving payload into uploads/ but before workspace-state.json persisted.
        let fm = FileManager.default
        let inboxDir = ShareInbox.directoryURL(baseDirectory: dir)
        let uploadsDir = dir.appendingPathComponent("uploads", isDirectory: true)
        try fm.createDirectory(at: uploadsDir, withIntermediateDirectories: true)

        let payloadURL = inboxDir.appendingPathComponent(meta.payloadFileName)
        let movedURL = uploadsDir.appendingPathComponent("\(meta.id).pdf")
        let metaURL = inboxDir.appendingPathComponent("\(meta.id).json")
        try fm.moveItem(at: payloadURL, to: movedURL)
        XCTAssertFalse(fm.fileExists(atPath: payloadURL.path))
        XCTAssertTrue(fm.fileExists(atPath: movedURL.path))
        XCTAssertTrue(fm.fileExists(atPath: metaURL.path))

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let recovered = try await store.drainShareInbox(expectedOrigin: "http://192.168.1.50:8667")
        XCTAssertEqual(recovered.count, 1)
        XCTAssertEqual(recovered.first?.id, meta.id)
        XCTAssertFalse(fm.fileExists(atPath: metaURL.path), "Metadata must be deleted only after persist succeeds")

        // Verify state persisted across store reload and payload bytes survived intact.
        let reloaded = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let uploads = await reloaded.pendingUploads()
        XCTAssertEqual(uploads.map(\.id), [meta.id])
        let bytes = await reloaded.readUploadData(id: meta.id)
        XCTAssertEqual(bytes, payload)
    }

    func testRecordingSessionGatePreventsCancelledAndSupersededStarts() {
        var gate = RecordingSessionGate()
        let first = gate.beginSession()
        XCTAssertTrue(gate.isCurrent(first, taskCancelled: false))
        XCTAssertFalse(gate.isCurrent(first, taskCancelled: true))

        // Cancel invalidates in-flight start token.
        _ = gate.invalidate()
        XCTAssertFalse(gate.isCurrent(first, taskCancelled: false))

        // A second start supersedes any prior token monotonically.
        let second = gate.beginSession()
        XCTAssertGreaterThan(second, first)
        XCTAssertTrue(gate.isCurrent(second, taskCancelled: false))
        let third = gate.beginSession()
        XCTAssertFalse(gate.isCurrent(second, taskCancelled: false))
        XCTAssertTrue(gate.isCurrent(third, taskCancelled: false))
    }

    func testPairingPolicyResetsOfflineStoreOnDemoExitAndHostSwitch() throws {
        let hostA = try XCTUnwrap(URL(string: "http://192.168.1.50:8667"))
        let hostASlash = try XCTUnwrap(URL(string: "http://192.168.1.50:8667/"))
        let hostB = try XCTUnwrap(URL(string: "http://192.168.1.51:8667"))
        let httpsUpper = try XCTUnwrap(URL(string: "HTTPS://TONA.TS.NET:443"))
        let httpsLower = try XCTUnwrap(URL(string: "https://tona.ts.net"))

        // Exiting Offline Demo must always clear offlineStore.
        XCTAssertTrue(PairingPolicy.shouldResetOfflineStore(wasDemoMode: true, previousBaseURL: hostA, newBaseURL: hostA))
        // First real host pairing with no prior URL must clear offlineStore.
        XCTAssertTrue(PairingPolicy.shouldResetOfflineStore(wasDemoMode: false, previousBaseURL: nil, newBaseURL: hostA))
        // Switching hosts or schemes must clear offlineStore.
        XCTAssertTrue(PairingPolicy.shouldResetOfflineStore(wasDemoMode: false, previousBaseURL: hostA, newBaseURL: hostB))
        XCTAssertTrue(PairingPolicy.shouldResetOfflineStore(wasDemoMode: false, previousBaseURL: hostA, newBaseURL: httpsLower))
        // Re-authenticating to the same normalized host origin preserves pending outbox.
        XCTAssertFalse(PairingPolicy.shouldResetOfflineStore(wasDemoMode: false, previousBaseURL: hostA, newBaseURL: hostASlash))
        XCTAssertFalse(PairingPolicy.shouldResetOfflineStore(wasDemoMode: false, previousBaseURL: httpsUpper, newBaseURL: httpsLower))
    }

    func testBonjourEndpointBuilderResolvesActualSRVHostAndPort() {
        let lan = BonjourEndpointBuilder.makeEndpoint(
            name: "Studio Mac",
            domain: "local.",
            hostName: "mac-mini-4.local.",
            port: 9123
        )
        XCTAssertEqual(lan?.name, "Studio Mac")
        XCTAssertEqual(lan?.baseURL.absoluteString, "http://mac-mini-4.local:9123")
        XCTAssertEqual(lan?.transport, .lan)

        let tls = BonjourEndpointBuilder.makeEndpoint(
            name: "Studio Mac",
            domain: "local.",
            hostName: "mac-mini-4.local.",
            port: 9443,
            txtRecord: ["tls": "1"]
        )
        XCTAssertEqual(tls?.baseURL.absoluteString, "https://mac-mini-4.local:9443")
        XCTAssertEqual(tls?.transport, .https)

        XCTAssertNil(BonjourEndpointBuilder.makeEndpoint(name: "Bad", domain: "local.", hostName: nil, port: 8667))
        XCTAssertNil(BonjourEndpointBuilder.makeEndpoint(name: "Bad", domain: "local.", hostName: "a.local.", port: 0))
    }

    func testCoalescedCachePersistenceBatchesRapidWritesWhileMutationsStayAtomic() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 500_000_000)

        try await store.cacheRemoteSnapshot(todos: [TodoItem(id: "t1", title: "One")])
        try await store.cacheRemoteSnapshot(documents: [
            TonaDocument(id: "d1", origName: "a.pdf", title: "A", folder: "Tax", docDate: "2026-12-10", amount: "10.00"),
        ])
        try await store.cacheRemoteSnapshot(chats: [ChatMeta(id: "c1", title: "Chat")])
        try await store.cacheNotePage(NotePage(path: "NoteA", name: "NoteA", text: "Body", rev: "abcd", syncRev: 2))

        let writesBeforeDebounce = await store.diskWriteCount
        XCTAssertEqual(writesBeforeDebounce, 0, "Rapid cache-only writes should coalesce")

        var writesAfterDebounce = 0
        let debounceDeadline = ProcessInfo.processInfo.systemUptime + 5.0
        while ProcessInfo.processInfo.systemUptime < debounceDeadline {
            writesAfterDebounce = await store.diskWriteCount
            if writesAfterDebounce >= 1 { break }
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        XCTAssertEqual(writesAfterDebounce, 1, "All 4 cache-only writes must coalesce into 1 disk write")

        // Outbox mutation must persist immediately and atomically without waiting for debounce.
        _ = try await store.createTodoOffline(title: "Immediate durable todo")
        let writesAfterMutation = await store.diskWriteCount
        XCTAssertEqual(writesAfterMutation, 2)

        let reloaded = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let activeTodos = await reloaded.activeTodos()
        XCTAssertTrue(activeTodos.contains(where: { $0.title == "Immediate durable todo" }))
    }

    func testQRHintAndVoiceOverStringsExistInEnglishAndGerman() {
        let qrEN = L10n.t("qr.hint", language: .en)
        let qrDE = L10n.t("qr.hint", language: .de)
        XCTAssertTrue(qrEN.contains("Settings -> Devices"), "Unexpected EN qr.hint: \(qrEN)")
        XCTAssertTrue(qrDE.contains("Einstellungen -> Ger\u{00E4}te"), "Unexpected DE qr.hint: \(qrDE)")

        for key in ["common.done", "common.open", "common.send", "common.clear"] {
            let en = L10n.t(key, language: .en)
            let de = L10n.t(key, language: .de)
            XCTAssertNotEqual(en, key)
            XCTAssertNotEqual(de, key)
            XCTAssertNotEqual(en, de)
        }
    }
}
