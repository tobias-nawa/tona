// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum ShareUploadFailureAction: Equatable, Sendable {
    case revokeAndWipe(message: String)
    case rejectPermanent(message: String)
    case enqueueOffline
}

public struct ShareUploadBatchItem: Equatable, Sendable {
    /// Stable across direct attempts and the offline queue; sent as the `Idempotency-Key`.
    public let id: String
    public let fileURL: URL
    public let filename: String
    public let mimeType: String

    public init(fileURL: URL, filename: String, mimeType: String, id: String = UUIDv7.generate()) {
        self.id = id
        self.fileURL = fileURL
        self.filename = filename
        self.mimeType = mimeType
    }
}

public struct ShareUploadBatchSummary: Equatable, Sendable {
    public let uploadedCount: Int
    public let queuedCount: Int
    public let lastFolder: String
    public let authRevoked: Bool
    public let lastError: String?

    public init(
        uploadedCount: Int,
        queuedCount: Int,
        lastFolder: String,
        authRevoked: Bool,
        lastError: String?
    ) {
        self.uploadedCount = uploadedCount
        self.queuedCount = queuedCount
        self.lastFolder = lastFolder
        self.authRevoked = authRevoked
        self.lastError = lastError
    }
}

public enum ShareUploadPolicy: Sendable {
    public static let manualOfflinePreferenceKey = "tona.mobile.manualOffline"

    /// Mirrors the manual offline toggle into App Group defaults so the Share Extension avoids host traffic.
    public static func saveManualOffline(
        _ offline: Bool,
        standard: UserDefaults = .standard,
        shared: UserDefaults? = AppLockPolicy.sharedDefaults()
    ) {
        standard.set(offline, forKey: manualOfflinePreferenceKey)
        shared?.set(offline, forKey: manualOfflinePreferenceKey)
    }

    /// Reads the manual offline setting inside the Share Extension process.
    public static func isManualOfflineForExtension(
        shared: UserDefaults? = AppLockPolicy.sharedDefaults(),
        standard: UserDefaults = .standard
    ) -> Bool {
        if let shared, shared.object(forKey: manualOfflinePreferenceKey) != nil {
            return shared.bool(forKey: manualOfflinePreferenceKey)
        }
        return standard.bool(forKey: manualOfflinePreferenceKey)
    }

    public static func classify(
        error: Error,
        unauthorizedMessage: String
    ) -> ShareUploadFailureAction {
        guard let apiError = error as? TonaAPIError else {
            return .enqueueOffline
        }
        if apiError.isServerAuthRevocation {
            return .revokeAndWipe(message: unauthorizedMessage)
        }
        if apiError.isPermanentUploadFailure {
            return .rejectPermanent(message: apiError.errorDescription ?? apiError.localizedDescription)
        }
        return .enqueueOffline
    }

    public static func remainingItems<T>(_ items: [T], fileURL: (T) -> URL) -> [T] {
        items.filter { FileManager.default.fileExists(atPath: fileURL($0).path) }
    }

    public static func sessionMatches(_ candidate: PairedSession?, expected: PairedSession) -> Bool {
        guard let candidate else { return false }
        return sessionIdentityMatches(
            candidate,
            expectedBaseURL: expected.baseURL.absoluteString,
            expectedDeviceID: expected.deviceID
        )
    }

    public static func processBatch(
        items: [ShareUploadBatchItem],
        unauthorizedMessage: String,
        baseDirectory: URL = OfflineWorkspaceStore.defaultDirectoryURL(),
        offlineStore: OfflineWorkspaceStore? = nil,
        sessionStore: SessionStoreProtocol? = nil,
        expectedSession: PairedSession? = nil,
        upload: (ShareUploadBatchItem) async throws -> TonaDocument
    ) async -> ShareUploadBatchSummary {
        var uploadedCount = 0
        var queuedCount = 0
        var lastFolder = ""
        var lastError: String?

        for (index, item) in items.enumerated() {
            do {
                let doc = try await upload(item)
                try? FileManager.default.removeItem(at: item.fileURL)
                uploadedCount += 1
                lastFolder = doc.folder
            } catch {
                switch classify(error: error, unauthorizedMessage: unauthorizedMessage) {
                case let .revokeAndWipe(message):
                    await handleRevocation(
                        remainingItems: items[index...],
                        baseDirectory: baseDirectory,
                        offlineStore: offlineStore,
                        sessionStore: sessionStore,
                        expectedSession: expectedSession
                    )
                    return ShareUploadBatchSummary(
                        uploadedCount: uploadedCount,
                        queuedCount: 0,
                        lastFolder: lastFolder,
                        authRevoked: true,
                        lastError: message
                    )
                case let .rejectPermanent(message):
                    try? FileManager.default.removeItem(at: item.fileURL)
                    lastError = message
                case .enqueueOffline:
                    guard let verifiedSession = resolveEnqueueSession(
                        sessionStore: sessionStore,
                        expectedSession: expectedSession
                    ) else {
                        removeStagedItems(items[index...])
                        return ShareUploadBatchSummary(
                            uploadedCount: uploadedCount,
                            queuedCount: queuedCount,
                            lastFolder: lastFolder,
                            authRevoked: true,
                            lastError: unauthorizedMessage
                        )
                    }
                    if enqueueAndRemove(
                        item: item,
                        targetOrigin: PairingURLParser.originString(for: verifiedSession.baseURL),
                        targetDeviceID: verifiedSession.deviceID,
                        baseDirectory: baseDirectory
                    ) {
                        queuedCount += 1
                    } else {
                        lastError = error.localizedDescription
                    }
                }
            }
        }

        return ShareUploadBatchSummary(
            uploadedCount: uploadedCount,
            queuedCount: queuedCount,
            lastFolder: lastFolder,
            authRevoked: false,
            lastError: lastError
        )
    }

    /// Enqueues staged attachments directly into the offline ShareInbox without issuing host
    /// network traffic (used when manual offline mode is active). Still aborts fail-closed if
    /// the stored session was cleared or switched to another host/device.
    public static func enqueueBatchOffline(
        items: [ShareUploadBatchItem],
        unauthorizedMessage: String,
        baseDirectory: URL = OfflineWorkspaceStore.defaultDirectoryURL(),
        sessionStore: SessionStoreProtocol? = nil,
        expectedSession: PairedSession? = nil
    ) -> ShareUploadBatchSummary {
        var queuedCount = 0
        var lastError: String?
        for (index, item) in items.enumerated() {
            guard let verifiedSession = resolveEnqueueSession(
                sessionStore: sessionStore,
                expectedSession: expectedSession
            ) else {
                removeStagedItems(items[index...])
                return ShareUploadBatchSummary(
                    uploadedCount: 0,
                    queuedCount: queuedCount,
                    lastFolder: "",
                    authRevoked: true,
                    lastError: unauthorizedMessage
                )
            }
            if enqueueAndRemove(
                item: item,
                targetOrigin: PairingURLParser.originString(for: verifiedSession.baseURL),
                targetDeviceID: verifiedSession.deviceID,
                baseDirectory: baseDirectory
            ) {
                queuedCount += 1
            } else {
                lastError = L10n.t("chat.uploadFailedToast", language: L10n.systemDefault())
            }
        }
        return ShareUploadBatchSummary(
            uploadedCount: 0,
            queuedCount: queuedCount,
            lastFolder: "",
            authRevoked: false,
            lastError: lastError
        )
    }

    private static func resolveEnqueueSession(
        sessionStore: SessionStoreProtocol?,
        expectedSession: PairedSession?
    ) -> PairedSession? {
        if let expectedSession {
            guard let sessionStore else { return expectedSession }
            let liveSession = sessionStore.load()
            guard sessionMatches(liveSession, expected: expectedSession) else { return nil }
            return liveSession
        }
        return sessionStore?.load()
    }

    private static func removeStagedItems(_ items: ArraySlice<ShareUploadBatchItem>) {
        for item in items {
            try? FileManager.default.removeItem(at: item.fileURL)
        }
    }

    private static func handleRevocation(
        remainingItems: ArraySlice<ShareUploadBatchItem>,
        baseDirectory: URL,
        offlineStore: OfflineWorkspaceStore?,
        sessionStore: SessionStoreProtocol?,
        expectedSession: PairedSession?
    ) async {
        var shouldWipeWorkspace = true
        if let sessionStore {
            if let expectedSession {
                let cleared = (try? sessionStore.clearIfMatching(
                    baseURL: expectedSession.baseURL.absoluteString,
                    deviceID: expectedSession.deviceID
                )) ?? false
                if !cleared && sessionStore.load() != nil {
                    shouldWipeWorkspace = false
                }
            } else {
                try? sessionStore.clear()
            }
        }
        if shouldWipeWorkspace {
            let store = offlineStore ?? OfflineWorkspaceStore(directoryURL: baseDirectory)
            try? await store.reset()
        }
        removeStagedItems(remainingItems)
    }

    private static func enqueueAndRemove(
        item: ShareUploadBatchItem,
        targetOrigin: String,
        targetDeviceID: String?,
        baseDirectory: URL
    ) -> Bool {
        guard (try? ShareInbox.enqueueFile(
            at: item.fileURL,
            filename: item.filename,
            mimeType: item.mimeType,
            targetOrigin: targetOrigin,
            targetDeviceID: targetDeviceID,
            id: item.id,
            baseDirectory: baseDirectory
        )) != nil else {
            return false
        }
        try? FileManager.default.removeItem(at: item.fileURL)
        return true
    }
}
