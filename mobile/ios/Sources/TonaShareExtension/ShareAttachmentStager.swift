// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import ImageIO
import TonaCore
import UIKit
import UniformTypeIdentifiers

internal struct StagedAttachment: Identifiable, Sendable {
    let id: String
    let filename: String
    let mimeType: String
    let fileURL: URL
    let byteCount: Int
}

internal struct ExtractionSummary: Sendable {
    let attachments: [StagedAttachment]
    let skipped: ShareSkippedItems
}

internal enum StageOutcome: Sendable {
    case staged(StagedAttachment)
    case tooLarge
    case unavailable
}

/// What the provider declared about a file, used when the file itself does not say. `displayName` replaces the
/// source file name when that name is internal (raw data written to a temp file).
internal struct StageHints: Sendable {
    let fallbackName: String
    let fallbackMimeType: String
    let isImageType: Bool
    var displayName: String?
}

/// Streams Share Extension attachments directly to App Group disk under strict size and ImageIO
/// downsampling limits so 5x 48 MP photos stay well below the 120 MB iOS Jetsam ceiling.
internal enum ShareAttachmentStager: Sendable {
    /// Matches the activation rule counts in Info.plist; a share with more providers is cut here and reported.
    static let maxAttachmentCount = 5
    static let maxFileBytes = 50 * 1024 * 1024
    static let maxAggregateBytes = 80 * 1024 * 1024
    static let maxImagePixelSize = 2560

    static func ensureStagingDirectory(_ url: URL) {
        let attrs: [FileAttributeKey: Any] = [
            .protectionKey: FileProtectionType.completeUntilFirstUserAuthentication,
        ]
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true, attributes: attrs)
        let parent = url.deletingLastPathComponent()
        if parent.lastPathComponent == "share-staging" {
            LocalStorageProtection.excludeFromBackup(parent.deletingLastPathComponent())
            LocalStorageProtection.excludeFromBackup(parent)
        } else if url.lastPathComponent == "share-staging" {
            LocalStorageProtection.excludeFromBackup(parent)
        }
        LocalStorageProtection.excludeFromBackup(url)
    }

    static func stageFileOnDisk(
        sourceURL: URL,
        stagingDir: URL,
        hints: StageHints,
        remainingBytes: Int
    ) -> StageOutcome {
        autoreleasepool {
            let fileSize = (try? sourceURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
            guard fileSize > 0 else { return .unavailable }
            guard fileSize <= maxFileBytes else { return .tooLarge }

            // The bytes decide the type: provider names can lack an extension or carry a wrong one, and the
            // server routes parsing by the extension of the uploaded name.
            let head = (try? FileHandle(forReadingFrom: sourceURL)).flatMap { handle -> Data? in
                defer { try? handle.close() }
                return try? handle.read(upToCount: ShareFileNaming.sniffLength)
            } ?? Data()
            let identity = ShareFileNaming.resolve(
                sourceName: sourceURL.lastPathComponent,
                displayName: hints.displayName,
                fallbackName: hints.fallbackName,
                fallbackMimeType: hints.fallbackMimeType,
                head: head
            )
            let rawName = identity.filename
            let resolvedMime = identity.mimeType
            let lowerExt = identity.fileExtension
            let needsHEICTranscode = hints.isImageType
                && (lowerExt == "heic" || lowerExt == "heif" || resolvedMime.contains("heic") || resolvedMime.contains("heif"))

            let id = UUIDv7.generate()
            if needsHEICTranscode {
                return transcodeHEICToStaging(
                    sourceURL: sourceURL,
                    stagingDir: stagingDir,
                    id: id,
                    rawName: rawName,
                    remainingBytes: remainingBytes
                )
            }

            guard fileSize <= remainingBytes else { return .tooLarge }
            let destURL = stagingDir.appendingPathComponent("\(id).\(lowerExt)")
            do {
                try FileManager.default.copyItem(at: sourceURL, to: destURL)
                return .staged(StagedAttachment(
                    id: id,
                    filename: rawName,
                    mimeType: resolvedMime,
                    fileURL: destURL,
                    byteCount: fileSize
                ))
            } catch {
                try? FileManager.default.removeItem(at: destURL)
                return .unavailable
            }
        }
    }

    static func stageRawDataOnDisk(
        data: Data,
        stagingDir: URL,
        hints: StageHints,
        remainingBytes: Int
    ) -> StageOutcome {
        guard !data.isEmpty else { return .unavailable }
        guard data.count <= maxFileBytes else { return .tooLarge }
        // The temp name is internal: the provider fallback is the display name, and the bytes pick the extension.
        let tempURL = stagingDir.appendingPathComponent("raw-\(UUID().uuidString).tmp")
        var namedHints = hints
        namedHints.displayName = hints.fallbackName
        do {
            try data.write(to: tempURL, options: [.atomic])
            defer { try? FileManager.default.removeItem(at: tempURL) }
            return stageFileOnDisk(
                sourceURL: tempURL,
                stagingDir: stagingDir,
                hints: namedHints,
                remainingBytes: remainingBytes
            )
        } catch {
            return .unavailable
        }
    }

    static func stageUIImageOnDisk(
        image: UIImage,
        stagingDir: URL,
        fallbackName: String,
        remainingBytes: Int
    ) -> StageOutcome {
        let id = UUIDv7.generate()
        guard let jpeg = image.jpegData(compressionQuality: 0.85) else {
            return .unavailable
        }
        guard jpeg.count <= maxFileBytes, jpeg.count <= remainingBytes else {
            return .tooLarge
        }
        let destURL = stagingDir.appendingPathComponent("\(id).jpg")
        guard (try? jpeg.write(to: destURL, options: [.atomic])) != nil else {
            return .unavailable
        }
        return .staged(StagedAttachment(
            id: id,
            filename: fallbackName,
            mimeType: "image/jpeg",
            fileURL: destURL,
            byteCount: jpeg.count
        ))
    }

    private static func transcodeHEICToStaging(
        sourceURL: URL,
        stagingDir: URL,
        id: String,
        rawName: String,
        remainingBytes: Int
    ) -> StageOutcome {
        let base = URL(fileURLWithPath: rawName).deletingPathExtension().lastPathComponent
        let jpegName = base.isEmpty ? "shared-image.jpg" : "\(base).jpg"
        let destURL = stagingDir.appendingPathComponent("\(id).jpg")
        guard downsampleImageToJPEG(sourceURL: sourceURL, destinationURL: destURL) else {
            try? FileManager.default.removeItem(at: destURL)
            return .unavailable
        }
        let outSize = (try? destURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
        guard outSize > 0, outSize <= maxFileBytes, outSize <= remainingBytes else {
            try? FileManager.default.removeItem(at: destURL)
            return .tooLarge
        }
        return .staged(StagedAttachment(
            id: id,
            filename: jpegName,
            mimeType: "image/jpeg",
            fileURL: destURL,
            byteCount: outSize
        ))
    }

    private static func downsampleImageToJPEG(
        sourceURL: URL,
        destinationURL: URL
    ) -> Bool {
        let sourceOptions: [CFString: Any] = [
            kCGImageSourceShouldCache: false,
        ]
        guard let source = CGImageSourceCreateWithURL(sourceURL as CFURL, sourceOptions as CFDictionary) else {
            return false
        }
        let thumbnailOptions: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceShouldCache: false,
            kCGImageSourceThumbnailMaxPixelSize: maxImagePixelSize,
        ]
        guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbnailOptions as CFDictionary),
              let destination = CGImageDestinationCreateWithURL(
                  destinationURL as CFURL,
                  UTType.jpeg.identifier as CFString,
                  1,
                  nil
              ) else {
            return false
        }
        let props: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: 0.85,
        ]
        CGImageDestinationAddImage(destination, cgImage, props as CFDictionary)
        return CGImageDestinationFinalize(destination)
    }

    private struct ProviderCandidate: Sendable {
        let type: UTType
        let fallbackName: String
        let fallbackMimeType: String
        let isImageType: Bool

        var hints: StageHints {
            StageHints(fallbackName: fallbackName, fallbackMimeType: fallbackMimeType, isImageType: isImageType)
        }
    }

    static func stageProvider(
        _ provider: NSItemProvider,
        stagingDir: URL,
        index: Int,
        remainingBytes: Int
    ) async -> StageOutcome {
        let candidates: [ProviderCandidate] = [
            ProviderCandidate(type: .pdf, fallbackName: "shared-document-\(index).pdf", fallbackMimeType: "application/pdf", isImageType: false),
            ProviderCandidate(type: .image, fallbackName: "shared-image-\(index).jpg", fallbackMimeType: "image/jpeg", isImageType: true),
            ProviderCandidate(type: .fileURL, fallbackName: "shared-file-\(index).bin", fallbackMimeType: "application/octet-stream", isImageType: false),
        ]
        for candidate in candidates {
            guard provider.hasItemConformingToTypeIdentifier(candidate.type.identifier) else { continue }
            let fileOutcome = await loadViaFileRepresentation(
                provider: provider,
                stagingDir: stagingDir,
                candidate: candidate,
                remainingBytes: remainingBytes
            )
            if case .unavailable = fileOutcome {
                let fallbackOutcome = await loadViaFallbackItem(
                    provider: provider,
                    stagingDir: stagingDir,
                    candidate: candidate,
                    remainingBytes: remainingBytes
                )
                if case .unavailable = fallbackOutcome { continue }
                return fallbackOutcome
            }
            return fileOutcome
        }
        return .unavailable
    }

    private static func loadViaFileRepresentation(
        provider: NSItemProvider,
        stagingDir: URL,
        candidate: ProviderCandidate,
        remainingBytes: Int
    ) async -> StageOutcome {
        await withCheckedContinuation { continuation in
            provider.loadFileRepresentation(forTypeIdentifier: candidate.type.identifier) { tempURL, _ in
                guard let tempURL else {
                    continuation.resume(returning: .unavailable)
                    return
                }
                let outcome = stageFileOnDisk(
                    sourceURL: tempURL,
                    stagingDir: stagingDir,
                    hints: candidate.hints,
                    remainingBytes: remainingBytes
                )
                continuation.resume(returning: outcome)
            }
        }
    }

    private static func loadViaFallbackItem(
        provider: NSItemProvider,
        stagingDir: URL,
        candidate: ProviderCandidate,
        remainingBytes: Int
    ) async -> StageOutcome {
        await withCheckedContinuation { continuation in
            provider.loadItem(forTypeIdentifier: candidate.type.identifier, options: nil) { rawItem, _ in
                let outcome = autoreleasepool { () -> StageOutcome in
                    if let url = rawItem as? URL {
                        let accessed = url.startAccessingSecurityScopedResource()
                        defer {
                            if accessed { url.stopAccessingSecurityScopedResource() }
                        }
                        return stageFileOnDisk(
                            sourceURL: url,
                            stagingDir: stagingDir,
                            hints: candidate.hints,
                            remainingBytes: remainingBytes
                        )
                    }
                    if let data = rawItem as? Data {
                        return stageRawDataOnDisk(
                            data: data,
                            stagingDir: stagingDir,
                            hints: candidate.hints,
                            remainingBytes: remainingBytes
                        )
                    }
                    if let image = rawItem as? UIImage {
                        return stageUIImageOnDisk(
                            image: image,
                            stagingDir: stagingDir,
                            fallbackName: candidate.fallbackName,
                            remainingBytes: remainingBytes
                        )
                    }
                    return .unavailable
                }
                continuation.resume(returning: outcome)
            }
        }
    }
}
