// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum ShareUploadFailureAction: Equatable, Sendable {
    case revokeAndWipe(message: String)
    case rejectPermanent(message: String)
    case enqueueOffline
}

public struct ShareUploadBatchItem: Equatable, Sendable {
    public let fileURL: URL
    public let filename: String
    public let mimeType: String

    public init(fileURL: URL, filename: String, mimeType: String) {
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
    public static func classify(
        error: Error,
        unauthorizedMessage: String
    ) -> ShareUploadFailureAction {
        guard let apiError = error as? TonaAPIError else {
            return .enqueueOffline
        }
        if apiError.isUnauthorized || apiError.statusCode == 403 {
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
                    if enqueueAndRemove(item: item, baseDirectory: baseDirectory) {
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
        for item in remainingItems {
            try? FileManager.default.removeItem(at: item.fileURL)
        }
    }

    private static func enqueueAndRemove(
        item: ShareUploadBatchItem,
        baseDirectory: URL
    ) -> Bool {
        guard (try? ShareInbox.enqueueFile(
            at: item.fileURL,
            filename: item.filename,
            mimeType: item.mimeType,
            baseDirectory: baseDirectory
        )) != nil else {
            return false
        }
        try? FileManager.default.removeItem(at: item.fileURL)
        return true
    }
}
