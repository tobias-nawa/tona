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

    public func pullSyncDelta(since cursor: Int64) async throws -> SyncPullResponse {
        let req = makeRequest(
            path: "/api/sync",
            method: "GET",
            queryItems: [URLQueryItem(name: "since", value: String(max(0, cursor)))]
        )
        return try await sendJSON(req)
    }

    public func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
        try await uploadDocument(filename: filename, data: data)
    }
}
