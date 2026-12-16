// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class AuditA36IosHardeningTests: XCTestCase {
    private let pngHead = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0])
    private let pdfHead = Data("%PDF-1.7\n".utf8)
    private let jpegHead = Data([0xFF, 0xD8, 0xFF, 0xE0, 0, 0x10])

    private func tempDir() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-a36-tests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRoot(_ filePath: String = #filePath) -> URL {
        URL(fileURLWithPath: filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }

    // MARK: - Share file naming

    func testSniffRecognizesSupportedFormats() {
        XCTAssertEqual(ShareFileNaming.sniff(pdfHead)?.mimeType, "application/pdf")
        XCTAssertEqual(ShareFileNaming.sniff(jpegHead)?.fileExtension, "jpg")
        XCTAssertEqual(ShareFileNaming.sniff(pngHead)?.mimeType, "image/png")
        XCTAssertEqual(ShareFileNaming.sniff(Data("GIF89a".utf8))?.mimeType, "image/gif")
        XCTAssertEqual(ShareFileNaming.sniff(Data("RIFF\0\0\0\0WEBPVP8 ".utf8))?.mimeType, "image/webp")
        XCTAssertEqual(ShareFileNaming.sniff(Data([0, 0, 0, 0x18] + Array("ftypheic".utf8)))?.mimeType, "image/heic")
        XCTAssertEqual(ShareFileNaming.sniff(Data([0, 0, 0, 0x18] + Array("ftypmif1".utf8)))?.mimeType, "image/heif")
        XCTAssertNil(ShareFileNaming.sniff(Data([0, 0, 0, 0x18] + Array("ftypmp42".utf8))))
        XCTAssertNil(ShareFileNaming.sniff(Data("hello".utf8)))
        XCTAssertNil(ShareFileNaming.sniff(Data()))
    }

    /// The Data fallback writes to a temp file named raw-<UUID>; the user must see the provider fallback name,
    /// with the extension and MIME type of the actual bytes.
    func testRawDataFallbackUsesDisplayNameAndSniffedType() {
        let identity = ShareFileNaming.resolve(
            sourceName: "raw-1F2E.tmp",
            displayName: "shared-image-2.jpg",
            fallbackName: "shared-image-2.jpg",
            fallbackMimeType: "image/jpeg",
            head: pngHead
        )
        XCTAssertEqual(identity.filename, "shared-image-2.png")
        XCTAssertEqual(identity.mimeType, "image/png")
        XCTAssertEqual(identity.fileExtension, "png")
        XCTAssertFalse(identity.filename.hasPrefix("raw-"))
    }

    func testMatchingExtensionIsKept() {
        let identity = ShareFileNaming.resolve(
            sourceName: "Statement.PDF", displayName: nil, fallbackName: "shared-document-1.pdf",
            fallbackMimeType: "application/pdf", head: pdfHead
        )
        XCTAssertEqual(identity.filename, "Statement.PDF")
        XCTAssertEqual(identity.mimeType, "application/pdf")
        XCTAssertEqual(identity.fileExtension, "pdf")
    }

    func testNameWithoutExtensionGetsExtensionFromBytes() {
        let identity = ShareFileNaming.resolve(
            sourceName: "Invoice March", displayName: nil, fallbackName: "shared-document-1.pdf",
            fallbackMimeType: "application/pdf", head: pdfHead
        )
        XCTAssertEqual(identity.filename, "Invoice March.pdf")
        XCTAssertEqual(identity.mimeType, "application/pdf")
    }

    func testTitleDotIsNotMistakenForExtension() {
        let identity = ShareFileNaming.resolve(
            sourceName: "Report v1.2", displayName: nil, fallbackName: "shared-document-1.pdf",
            fallbackMimeType: "application/pdf", head: pdfHead
        )
        XCTAssertEqual(identity.filename, "Report v1.2.pdf")
    }

    func testWrongAndPlaceholderExtensionsAreReplaced() {
        let wrong = ShareFileNaming.resolve(
            sourceName: "scan.jpg", displayName: nil, fallbackName: "shared-image-1.jpg",
            fallbackMimeType: "image/jpeg", head: pdfHead
        )
        XCTAssertEqual(wrong.filename, "scan.pdf")
        let placeholder = ShareFileNaming.resolve(
            sourceName: "123.tmp", displayName: nil, fallbackName: "shared-file-1.bin",
            fallbackMimeType: "application/octet-stream", head: jpegHead
        )
        XCTAssertEqual(placeholder.filename, "123.jpg")
        XCTAssertEqual(placeholder.mimeType, "image/jpeg")
    }

    func testUnrecognizedBytesUseExtensionThenDeclaredType() {
        let byName = ShareFileNaming.resolve(
            sourceName: "notes.txt", displayName: nil, fallbackName: "shared-file-1.bin",
            fallbackMimeType: "application/octet-stream", head: Data("hello".utf8)
        )
        XCTAssertEqual(byName.mimeType, "text/plain")
        XCTAssertEqual(byName.filename, "notes.txt")
        let declared = ShareFileNaming.resolve(
            sourceName: "statement", displayName: nil, fallbackName: "shared-document-1.pdf",
            fallbackMimeType: "application/pdf", head: Data("odd".utf8)
        )
        XCTAssertEqual(declared.filename, "statement.pdf")
        let generic = ShareFileNaming.resolve(
            sourceName: "blob", displayName: nil, fallbackName: "shared-file-1.bin",
            fallbackMimeType: "application/octet-stream", head: Data("odd".utf8)
        )
        XCTAssertEqual(generic.filename, "blob")
        XCTAssertEqual(generic.mimeType, "application/octet-stream")
        XCTAssertEqual(generic.fileExtension, "bin")
    }

    func testEmptyNamesFallBackAndOddExtensionsAreSanitized() {
        let empty = ShareFileNaming.resolve(
            sourceName: "", displayName: "", fallbackName: "shared-file-3.bin",
            fallbackMimeType: "application/octet-stream", head: Data()
        )
        XCTAssertEqual(empty.filename, "shared-file-3.bin")
        let odd = ShareFileNaming.resolve(
            sourceName: "a.b c", displayName: nil, fallbackName: "x.bin",
            fallbackMimeType: "application/octet-stream", head: Data()
        )
        XCTAssertEqual(odd.fileExtension, "bin")
    }

    /// The stager lives in the extension target, which TonaCoreTests does not build. Pin that it routes names
    /// and types through ShareFileNaming and never reads the temp file name or the extension directly.
    func testStagerUsesSharedNaming() throws {
        let url = iosRoot().appendingPathComponent("Sources/TonaShareExtension/ShareAttachmentStager.swift")
        let source = try String(contentsOf: url, encoding: .utf8)
        XCTAssertTrue(source.contains("ShareFileNaming.resolve("))
        XCTAssertFalse(source.contains("UTType(filenameExtension"))
        XCTAssertFalse(source.contains("lastPathComponent.isEmpty ? fallbackName"))
        XCTAssertTrue(source.contains("namedHints.displayName = hints.fallbackName"))
    }

    // MARK: - Staging lease (another sheet must not prune a live sheet's files)

    func testLeaseBlocksSecondHolderAndReleases() throws {
        let dir = tempDir().appendingPathComponent("a", isDirectory: true)
        let lease = try XCTUnwrap(ShareStagingLease(directory: dir))
        XCTAssertTrue(ShareStagingLease.isLeased(dir))
        XCTAssertNil(ShareStagingLease(directory: dir))
        lease.release()
        lease.release()
        XCTAssertFalse(ShareStagingLease.isLeased(dir))
        XCTAssertNotNil(ShareStagingLease(directory: dir))
        XCTAssertFalse(ShareStagingLease.isLeased(tempDir()))
    }

    func testPruneSkipsLeasedDirectoryAndRemovesStaleOne() throws {
        let base = tempDir()
        let root = OfflineWorkspaceStore.shareStagingDirectoryURL(baseDirectory: base)
        let live = root.appendingPathComponent("live", isDirectory: true)
        let stale = root.appendingPathComponent("stale", isDirectory: true)
        try FileManager.default.createDirectory(at: stale, withIntermediateDirectories: true)
        let lease = try XCTUnwrap(ShareStagingLease(directory: live))
        try Data("x".utf8).write(to: live.appendingPathComponent("a.pdf"))
        let later = Date().addingTimeInterval(3 * 3600)
        let removed = OfflineWorkspaceStore.pruneStaleShareStaging(baseDirectory: base, now: later)
        XCTAssertEqual(removed, 1)
        XCTAssertTrue(FileManager.default.fileExists(atPath: live.appendingPathComponent("a.pdf").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: stale.path))
        lease.release()
        XCTAssertEqual(OfflineWorkspaceStore.pruneStaleShareStaging(baseDirectory: base, now: later), 1)
    }
}
