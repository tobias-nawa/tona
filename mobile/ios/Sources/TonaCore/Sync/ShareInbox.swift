// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum ShareInboxError: Error, Equatable, Sendable {
    case missingTargetOrigin
}

/// Immutable metadata descriptor written alongside `<id>.bin` inside the App Group `share-inbox/`
/// directory so the Share Extension never mutates `workspace-state.json` directly.
public struct ShareInboxItemMetadata: Codable, Equatable, Sendable {
    public let id: String
    public let filename: String
    public let mimeType: String
    public let payloadFileName: String
    public let byteCount: Int
    public let createdAt: Date
    public let targetOrigin: String?
    public let targetDeviceID: String?

    public init(
        id: String = UUIDv7.generate(),
        filename: String,
        mimeType: String,
        payloadFileName: String,
        byteCount: Int,
        createdAt: Date = Date(),
        targetOrigin: String? = nil,
        targetDeviceID: String? = nil
    ) {
        self.id = id
        self.filename = filename
        self.mimeType = mimeType
        self.payloadFileName = payloadFileName
        self.byteCount = byteCount
        self.createdAt = createdAt
        self.targetOrigin = targetOrigin
        self.targetDeviceID = targetDeviceID
    }
}

/// Process-safe handoff queue under `<AppGroup>/TonaOffline/share-inbox/`.
/// Writers place `<uuid>.bin` first and atomically write `<uuid>.json` last so readers
/// only ingest complete payloads without contending on `workspace-state.json`.
public enum ShareInbox: Sendable {
    public static let appGroupID = OfflineWorkspaceStore.appGroupIdentifier

    public static func directoryURL(
        baseDirectory: URL = OfflineWorkspaceStore.defaultDirectoryURL()
    ) -> URL {
        baseDirectory.appendingPathComponent("share-inbox", isDirectory: true)
    }

    public static func normalizedOrigin(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if let url = URL(string: trimmed), url.host != nil {
            return PairingURLParser.originString(for: url).lowercased()
        }
        return trimmed.trimmingCharacters(in: CharacterSet(charactersIn: "/")).lowercased()
    }

    @discardableResult
    public static func enqueueFile(
        at sourceURL: URL,
        filename: String,
        mimeType: String = "application/octet-stream",
        targetOrigin: String,
        targetDeviceID: String? = nil,
        id: String = UUIDv7.generate(),
        baseDirectory: URL = OfflineWorkspaceStore.defaultDirectoryURL()
    ) throws -> ShareInboxItemMetadata {
        let resolvedOrigin = normalizedOrigin(targetOrigin)
        guard !resolvedOrigin.isEmpty else {
            throw ShareInboxError.missingTargetOrigin
        }
        let trimmedDevice = targetDeviceID?.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedDevice = (trimmedDevice?.isEmpty == false) ? trimmedDevice : nil

        let inboxDir = directoryURL(baseDirectory: baseDirectory)
        ensureInboxDirectory(inboxDir)

        // A caller that already tried a direct upload passes the same id so the app's retry reuses the idempotency key.
        let payloadName = "\(id).bin"
        let payloadURL = inboxDir.appendingPathComponent(payloadName)
        let metadataURL = inboxDir.appendingPathComponent("\(id).json")
        let fm = FileManager.default

        if fm.fileExists(atPath: payloadURL.path) {
            try fm.removeItem(at: payloadURL)
        }
        try fm.copyItem(at: sourceURL, to: payloadURL)
        applyFileProtection(at: payloadURL)

        let resourceValues = try payloadURL.resourceValues(forKeys: [.fileSizeKey])
        let byteCount = resourceValues.fileSize ?? 0
        let resolvedName = filename.isEmpty ? "shared-file.bin" : filename
        let metadata = ShareInboxItemMetadata(
            id: id,
            filename: resolvedName,
            mimeType: mimeType,
            payloadFileName: payloadName,
            byteCount: byteCount,
            targetOrigin: resolvedOrigin,
            targetDeviceID: resolvedDevice
        )
        let encoded = try TonaJSONCoding.makeEncoder().encode(metadata)
        try writeProtectedAtomic(data: encoded, to: metadataURL)
        return metadata
    }

    @discardableResult
    public static func enqueueData(
        _ data: Data,
        filename: String,
        mimeType: String = "application/octet-stream",
        targetOrigin: String,
        targetDeviceID: String? = nil,
        baseDirectory: URL = OfflineWorkspaceStore.defaultDirectoryURL()
    ) throws -> ShareInboxItemMetadata {
        let resolvedOrigin = normalizedOrigin(targetOrigin)
        guard !resolvedOrigin.isEmpty else {
            throw ShareInboxError.missingTargetOrigin
        }
        let trimmedDevice = targetDeviceID?.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedDevice = (trimmedDevice?.isEmpty == false) ? trimmedDevice : nil

        let inboxDir = directoryURL(baseDirectory: baseDirectory)
        ensureInboxDirectory(inboxDir)

        let id = UUIDv7.generate()
        let payloadName = "\(id).bin"
        let payloadURL = inboxDir.appendingPathComponent(payloadName)
        let metadataURL = inboxDir.appendingPathComponent("\(id).json")

        try writeProtectedAtomic(data: data, to: payloadURL)
        let resolvedName = filename.isEmpty ? "shared-file.bin" : filename
        let metadata = ShareInboxItemMetadata(
            id: id,
            filename: resolvedName,
            mimeType: mimeType,
            payloadFileName: payloadName,
            byteCount: data.count,
            targetOrigin: resolvedOrigin,
            targetDeviceID: resolvedDevice
        )
        let encoded = try TonaJSONCoding.makeEncoder().encode(metadata)
        try writeProtectedAtomic(data: encoded, to: metadataURL)
        return metadata
    }

    internal static func ensureInboxDirectory(_ url: URL) {
        let fm = FileManager.default
        #if os(iOS)
        let attrs: [FileAttributeKey: Any] = [
            .protectionKey: FileProtectionType.completeUntilFirstUserAuthentication,
        ]
        #else
        let attrs: [FileAttributeKey: Any]? = nil
        #endif
        try? fm.createDirectory(at: url, withIntermediateDirectories: true, attributes: attrs)
        LocalStorageProtection.excludeFromBackup(url.deletingLastPathComponent())
        LocalStorageProtection.excludeFromBackup(url)
    }

    private static func applyFileProtection(at url: URL) {
        #if os(iOS)
        try? FileManager.default.setAttributes(
            [.protectionKey: FileProtectionType.completeUntilFirstUserAuthentication],
            ofItemAtPath: url.path
        )
        #endif
        LocalStorageProtection.excludeFromBackup(url)
    }

    private static func writeProtectedAtomic(data: Data, to url: URL) throws {
        #if os(iOS)
        try data.write(to: url, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
        #else
        try data.write(to: url, options: [.atomic])
        #endif
        LocalStorageProtection.excludeFromBackup(url)
    }
}

extension OfflineWorkspaceStore {
    nonisolated public var shareInboxDirectoryURL: URL {
        ShareInbox.directoryURL(baseDirectory: directoryURL)
    }

    nonisolated public var shareStagingDirectoryURL: URL {
        Self.shareStagingDirectoryURL(baseDirectory: directoryURL)
    }

    public static func shareStagingDirectoryURL(
        baseDirectory: URL = defaultDirectoryURL()
    ) -> URL {
        baseDirectory.appendingPathComponent("share-staging", isDirectory: true)
    }

    /// Removes stale per-invocation staging subdirectories under `share-staging/` older than `maxAge`.
    @discardableResult
    public static func pruneStaleShareStaging(
        baseDirectory: URL = defaultDirectoryURL(),
        excluding activeDirectory: URL? = nil,
        maxAge: TimeInterval = 3600,
        now: Date = Date()
    ) -> Int {
        let stagingRoot = shareStagingDirectoryURL(baseDirectory: baseDirectory)
        let fm = FileManager.default
        guard fm.fileExists(atPath: stagingRoot.path) else { return 0 }
        let entries = (try? fm.contentsOfDirectory(
            at: stagingRoot,
            includingPropertiesForKeys: [.contentModificationDateKey, .creationDateKey],
            options: [.skipsHiddenFiles]
        )) ?? []
        let excludedPath = activeDirectory?.standardizedFileURL.path
        let cutoff = now.addingTimeInterval(-maxAge)
        var removed = 0
        for entry in entries {
            if let excludedPath, entry.standardizedFileURL.path == excludedPath {
                continue
            }
            // A sheet that is still open keeps its files however old they are.
            if ShareStagingLease.isLeased(entry) { continue }
            let values = try? entry.resourceValues(forKeys: [.contentModificationDateKey, .creationDateKey])
            let modified = values?.contentModificationDate ?? values?.creationDate ?? .distantPast
            if modified <= cutoff, (try? fm.removeItem(at: entry)) != nil {
                removed += 1
            }
        }
        return removed
    }

    /// Moves completed `share-inbox/<uuid>.{json,bin}` items tagged for the active host into
    /// `pendingUploads`, and drops any untagged or cross-host inbox files from disk.
    @discardableResult
    public func drainShareInbox(
        expectedOrigin: String,
        expectedDeviceID: String? = nil
    ) throws -> [PendingUpload] {
        ensureLoaded()
        let normalizedExpectedOrigin = ShareInbox.normalizedOrigin(expectedOrigin)
        guard !normalizedExpectedOrigin.isEmpty else {
            return []
        }
        let trimmedExpectedDevice = expectedDeviceID?.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedExpectedDevice = (trimmedExpectedDevice?.isEmpty == false) ? trimmedExpectedDevice : nil

        let inboxDir = shareInboxDirectoryURL
        let fm = FileManager.default
        guard fm.fileExists(atPath: inboxDir.path) else {
            return []
        }
        let entries = (try? fm.contentsOfDirectory(
            at: inboxDir,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        )) ?? []
        let metadataFiles = entries
            .filter { $0.pathExtension.lowercased() == "json" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        var ingested: [PendingUpload] = []
        var consumedMetaURLs: [URL] = []
        var droppedMetaURLs: [URL] = []
        for metaURL in metadataFiles {
            guard let raw = try? Data(contentsOf: metaURL),
                  let meta = try? decoder.decode(ShareInboxItemMetadata.self, from: raw) else {
                continue
            }
            let payloadURL = inboxDir.appendingPathComponent(meta.payloadFileName)
            guard Self.matchesShareInboxTarget(
                meta,
                expectedOrigin: normalizedExpectedOrigin,
                expectedDeviceID: normalizedExpectedDevice
            ) else {
                try? fm.removeItem(at: payloadURL)
                droppedMetaURLs.append(metaURL)
                continue
            }
            guard let upload = try ingestShareInboxItem(meta, payloadURL: payloadURL) else {
                droppedMetaURLs.append(metaURL)
                continue
            }
            if !state.pendingUploads.contains(where: { $0.id == upload.id }) {
                state.pendingUploads.append(upload)
                ingested.append(upload)
            }
            consumedMetaURLs.append(metaURL)
        }

        if !ingested.isEmpty {
            try persist()
        }
        for url in consumedMetaURLs + droppedMetaURLs {
            try? fm.removeItem(at: url)
        }
        return ingested
    }

    private func ingestShareInboxItem(
        _ meta: ShareInboxItemMetadata,
        payloadURL: URL
    ) throws -> PendingUpload? {
        let fm = FileManager.default
        let safeExt = URL(fileURLWithPath: meta.filename).pathExtension
        let localName = safeExt.isEmpty ? "\(meta.id).bin" : "\(meta.id).\(safeExt)"
        let destinationURL = uploadsDirectoryURL.appendingPathComponent(localName)

        if fm.fileExists(atPath: payloadURL.path) {
            if fm.fileExists(atPath: destinationURL.path) {
                try? fm.removeItem(at: destinationURL)
            }
            try fm.moveItem(at: payloadURL, to: destinationURL)
            LocalStorageProtection.excludeFromBackup(destinationURL)
        } else if !fm.fileExists(atPath: destinationURL.path) {
            return nil
        }

        return PendingUpload(
            id: meta.id,
            filename: meta.filename.isEmpty ? "shared-file.bin" : meta.filename,
            mimeType: meta.mimeType,
            localFileName: localName,
            byteCount: meta.byteCount,
            createdAt: meta.createdAt
        )
    }

    private static func matchesShareInboxTarget(
        _ meta: ShareInboxItemMetadata,
        expectedOrigin: String,
        expectedDeviceID: String?
    ) -> Bool {
        guard let rawOrigin = meta.targetOrigin else { return false }
        let itemOrigin = ShareInbox.normalizedOrigin(rawOrigin)
        guard !itemOrigin.isEmpty, itemOrigin == expectedOrigin else { return false }
        let trimmedItemDevice = meta.targetDeviceID?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let itemDevice = trimmedItemDevice, !itemDevice.isEmpty, itemDevice != expectedDeviceID {
            return false
        }
        return true
    }
}
