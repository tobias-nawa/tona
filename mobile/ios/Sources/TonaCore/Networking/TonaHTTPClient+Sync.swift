// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

extension TonaHTTPClient: SyncTransportProtocol {
    public func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
        let req = try makeJSONRequest(path: "/api/sync/push", method: "POST", body: request)
        return try await sendJSON(req)
    }

    public func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
        var queryItems = [URLQueryItem(name: "since", value: String(max(0, cursor)))]
        if let epoch, !epoch.isEmpty {
            queryItems.append(URLQueryItem(name: "epoch", value: epoch))
        }
        let req = makeRequest(
            path: "/api/sync",
            method: "GET",
            queryItems: queryItems
        )
        return try await sendJSON(req)
    }

    public func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        try await uploadDocument(filename: filename, data: data)
    }

    public func uploadPendingDocument(filename: String, data: Data, idempotencyKey: String) async throws -> TonaDocument {
        try await uploadDocument(filename: filename, data: data, idempotencyKey: idempotencyKey)
    }
}
