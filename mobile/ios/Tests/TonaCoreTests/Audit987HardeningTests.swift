// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest

final class Audit987HardeningTests: XCTestCase {
    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testRootShellUnmountsUnlockedViewsAndModalsWhenBiometricLocked() throws {
        let root = iosRootURL()
        let src = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/RootShellView.swift"),
            encoding: .utf8
        )

        let bodyStart = try XCTUnwrap(src.range(of: "public var body: some View"))
        let helperStart = try XCTUnwrap(src.range(of: "private func unlockedShell"))
        let bodySlice = String(src[bodyStart.lowerBound..<helperStart.lowerBound])

        XCTAssertTrue(
            bodySlice.contains("if appState.lockManager.isLocked {"),
            "RootShellView.body must branch on appState.lockManager.isLocked"
        )
        XCTAssertTrue(
            bodySlice.contains("biometricLockOverlay(palette: palette)"),
            "Locked branch must render biometricLockOverlay"
        )
        XCTAssertTrue(
            bodySlice.contains("unlockedShell(palette: palette)"),
            "Unlocked branch must render unlockedShell separately"
        )
        XCTAssertFalse(
            bodySlice.contains("OnboardingView()"),
            "RootShellView.body must not keep OnboardingView mounted alongside biometricLockOverlay"
        )
        XCTAssertFalse(
            bodySlice.contains("iphoneTabShell("),
            "RootShellView.body must not keep iphoneTabShell mounted alongside biometricLockOverlay"
        )
        XCTAssertFalse(
            bodySlice.contains("ipadSplitShell("),
            "RootShellView.body must not keep ipadSplitShell mounted alongside biometricLockOverlay"
        )
        XCTAssertFalse(
            bodySlice.contains("TonaToastView("),
            "Toasts must stay inside unlockedShell and never render while locked"
        )
        XCTAssertTrue(
            bodySlice.contains("!appState.lockManager.isLocked && appState.pendingPairingRequest != nil"),
            "Pairing confirmation alert must stay suppressed while biometric lock is active"
        )
    }
}
