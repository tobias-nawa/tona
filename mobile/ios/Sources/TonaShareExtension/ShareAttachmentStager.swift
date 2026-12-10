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
    let skippedTooLarge: Int
}

internal enum StageOutcome: Sendable {
    case staged(StagedAttachment)
    case tooLarge
    case unavailable
}

/// Streams Share Extension attachments directly to App Group disk under strict size and ImageIO
/// downsampling limits so 5x 48 MP photos stay well below the 120 MB iOS Jetsam ceiling.
internal enum ShareAttachmentStager: Sendable {
    static let maxFileBytes = 50 * 1024 * 1024
    static let maxAggregateBytes = 80 * 1024 * 1024
    static let maxImagePixelSize = 2560

    static func ensureStagingDirectory(_ url: URL) {
        let attrs: [FileAttributeKey: Any] = [
            .protectionKey: FileProtectionType.completeUntilFirstUserAuthentication,
        ]
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true, attributes: attrs)
    }

    static func stageFileOnDisk(
        sourceURL: URL,
        stagingDir: URL,
        fallbackName: String,
        fallbackMimeType: String,
        isImageType: Bool,
        remainingBytes: Int
    ) -> StageOutcome {
        autoreleasepool {
            let fileSize = (try? sourceURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
            guard fileSize > 0 else { return .unavailable }
            guard fileSize <= maxFileBytes else { return .tooLarge }

            let rawName = sourceURL.lastPathComponent.isEmpty ? fallbackName : sourceURL.lastPathComponent
            let resolvedMime = UTType(filenameExtension: sourceURL.pathExtension)?.preferredMIMEType ?? fallbackMimeType
            let lowerExt = sourceURL.pathExtension.lowercased()
            let needsHEICTranscode = isImageType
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
            let ext = lowerExt.isEmpty ? "bin" : lowerExt
            let destURL = stagingDir.appendingPathComponent("\(id).\(ext)")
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
        fallbackName: String,
        fallbackMimeType: String,
        isImageType: Bool,
        remainingBytes: Int
    ) -> StageOutcome {
        guard !data.isEmpty else { return .unavailable }
        guard data.count <= maxFileBytes else { return .tooLarge }
        let ext = URL(fileURLWithPath: fallbackName).pathExtension
        let suffix = ext.isEmpty ? "bin" : ext
        let tempURL = stagingDir.appendingPathComponent("raw-\(UUID().uuidString).\(suffix)")
        do {
            try data.write(to: tempURL, options: [.atomic])
            defer { try? FileManager.default.removeItem(at: tempURL) }
            return stageFileOnDisk(
                sourceURL: tempURL,
                stagingDir: stagingDir,
                fallbackName: fallbackName,
                fallbackMimeType: fallbackMimeType,
                isImageType: isImageType,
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
}
