// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Blocks all HTTP redirects so manually attached session cookies or device tokens cannot leak cross-origin.
public final class NoRedirectSessionDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    public override init() {
        super.init()
    }

    public func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

internal struct PairExchangeResponse: Decodable {
    let ok: Bool?
    let deviceID: String?
    let deviceToken: String?
    let deviceName: String?
    let platform: String?

    enum CodingKeys: String, CodingKey {
        case ok, platform
        case deviceID = "device_id"
        case deviceToken = "device_token"
        case deviceName = "device_name"
    }
}

extension TonaHTTPClient {
    public func listModels() async throws -> [ModelInfo] {
        struct ModelsResp: Decodable { let models: [ModelInfo]? }
        let req = makeRequest(path: "/api/models", method: "GET")
        let resp: ModelsResp = try await sendJSON(req)
        return resp.models ?? []
    }

    public func useModel(id: String) async throws {
        struct Body: Encodable { let id: String }
        let req = try makeJSONRequest(path: "/api/models/use", method: "POST", body: Body(id: id))
        let (data, http) = try await sendRaw(req)
        try ensureSuccess(http: http, data: data)
    }

    public func listChats() async throws -> [ChatMeta] {
        struct ChatsResp: Decodable { let chats: [ChatMeta]? }
        let req = makeRequest(path: "/api/chats", method: "GET")
        let resp: ChatsResp = try await sendJSON(req)
        return (resp.chats ?? []).filter { !$0.isDeleted && !$0.isLocalScope }
    }

    public func createChat(title: String) async throws -> ChatDetail {
        struct Body: Encodable { let title: String }
        let body = Body(title: ChatDetail.sanitizedCreateTitle(title))
        return try await sendJSON(try makeJSONRequest(path: "/api/chats", method: "POST", body: body))
    }

    public func getChat(id: String) async throws -> ChatDetail {
        let req = makeRequest(path: "/api/chats/\(escapePath(id))", method: "GET")
        let detail: ChatDetail = try await sendJSON(req)
        return detail.filteringLocalScope()
    }

    public func deleteChat(id: String) async throws {
        let req = makeRequest(path: "/api/chats/\(escapePath(id))", method: "DELETE")
        let (data, http) = try await sendRaw(req)
        try ensureSuccess(http: http, data: data)
    }

    public func streamMessage(
        chatID: String,
        content: String,
        attachments: [ChatAttachment]
    ) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try await self.runSSEStream(
                        chatID: chatID,
                        content: content,
                        attachments: attachments,
                        continuation: continuation
                    )
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
