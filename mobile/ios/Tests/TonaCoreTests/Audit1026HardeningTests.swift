// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore
import XCTest

final class Audit1026HardeningTests: XCTestCase {
    private func iosRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testNoteDetailViewIdentityAndAsyncCancellationGuards() throws {
        let root = iosRootURL()
        let searchView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NotesSearchView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(
            searchView.contains("NoteDetailView(notePath: path)\n                    .id(path)"),
            "NotesSearchView must key NoteDetailView with .id(path) so switching notes resets state"
        )

        let detailView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Notes/NoteDetailView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(detailView.contains("@State private var activePath: String"))
        XCTAssertTrue(detailView.contains("@State private var loadGeneration = UUID()"))
        XCTAssertTrue(detailView.contains("@State private var saveTask: Task<Void, Never>?"))
        XCTAssertTrue(detailView.contains("@State private var reloadTask: Task<Void, Never>?"))
        XCTAssertTrue(detailView.contains(".onChange(of: notePath)"))
        XCTAssertTrue(detailView.contains("cancelPendingTasks()"))

        let cancelGuardCount = detailView.components(
            separatedBy: "guard !Task.isCancelled, isCurrent(generation, path: expectedPath) else { return }"
        ).count - 1
        XCTAssertGreaterThanOrEqual(
            cancelGuardCount,
            10,
            "All post-await mutations in loadNote, reloadIfInvalidated, finishEditingAndSave, and helpers must check cancellation and generation"
        )
        let guardedDeferCount = detailView.components(
            separatedBy: "if isCurrent(generation, path: expectedPath) {\n                    isReloading = false"
        ).count - 1
        let guardedLoadDeferCount = detailView.components(
            separatedBy: "if isCurrent(generation, path: expectedPath) {\n                isReloading = false"
        ).count - 1
        XCTAssertGreaterThanOrEqual(
            guardedDeferCount + guardedLoadDeferCount,
            4,
            "Every defer resetting isReloading must verify current generation and activePath"
        )
    }

    func testVoiceDictationSheetCancelsAndGuardsInFlightTranscription() throws {
        let root = iosRootURL()
        let sheet = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Chat/VoiceDictationSheet.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(sheet.contains("@State private var transcribeTask: Task<Void, Never>?"))
        XCTAssertTrue(sheet.contains("@State private var isDismissed = false"))
        XCTAssertTrue(sheet.contains("transcribeTask?.cancel()"))
        XCTAssertTrue(sheet.contains("transcribeTask = nil"))
        XCTAssertTrue(sheet.contains("cancelAndCleanup()"))

        let guardCount = sheet.components(
            separatedBy: "guard !Task.isCancelled, !isDismissed else { return }"
        ).count - 1
        XCTAssertGreaterThanOrEqual(
            guardCount,
            3,
            "VoiceDictationSheet must guard every post-await state mutation, callback, and dismiss"
        )
    }
}
