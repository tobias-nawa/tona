// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class Wave3AuditTests: XCTestCase {
    private func makeTempDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-wave3-audit-\(UUID().uuidString)", isDirectory: true)
    }

    func testReachabilityMonitoringStartIsIdempotentAndRestartsAfterStop() async {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)
        let engine = SyncEngine(store: store, transport: nil, initialOffline: false)

        let initialActive = await engine.isReachabilityMonitoringActive
        XCTAssertFalse(initialActive)

        await engine.startReachabilityMonitoring()
        let afterFirstStart = await engine.isReachabilityMonitoringActive
        XCTAssertTrue(afterFirstStart)

        // Calling start again must remain idempotent and keep monitoring active.
        await engine.startReachabilityMonitoring()
        let afterSecondStart = await engine.isReachabilityMonitoringActive
        XCTAssertTrue(afterSecondStart)

        // Sign-out stops monitoring; re-pairing must be able to start it again cleanly.
        await engine.stopReachabilityMonitoring()
        let afterStop = await engine.isReachabilityMonitoringActive
        XCTAssertFalse(afterStop)

        await engine.startReachabilityMonitoring()
        let afterRestart = await engine.isReachabilityMonitoringActive
        XCTAssertTrue(afterRestart)

        await engine.stopReachabilityMonitoring()
    }

    func testAppStatePairStartsLiveReachabilityMonitoring() throws {
        let iosRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let appStateURL = iosRoot.appendingPathComponent("Sources/TonaApp/State/AppState.swift")
        let source = try String(contentsOf: appStateURL, encoding: .utf8)

        guard let pairRange = source.range(of: "public func pair("),
              let signOutRange = source.range(of: "public func signOut(", range: pairRange.upperBound..<source.endIndex)
        else {
            XCTFail("Expected pair() and signOut() definitions in AppState.swift")
            return
        }
        let pairBody = String(source[pairRange.lowerBound..<signOutRange.lowerBound])
        XCTAssertTrue(
            pairBody.contains("await sync.prepareLiveBootstrap()"),
            "AppState.pair() must call sync.prepareLiveBootstrap() so NWPathMonitor starts after onboarding and re-pair"
        )
    }
}
