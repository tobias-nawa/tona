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

public final class TonaHTTPClient: TonaClientProtocol, @unchecked Sendable {
    public let isDemoMode: Bool = false
    public let serverEndpoint: ServerEndpoint

    private static let pathSegmentAllowed = CharacterSet(
        charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
    )

    private let sessionLock = NSLock()
    private var pairedSession: PairedSession
    private let sessionStore: SessionStoreProtocol?
    internal let urlSession: URLSession
    private let ownsSession: Bool
    internal let origin: String
    internal let decoder: JSONDecoder
    private let encoder: JSONEncoder
    internal let refreshCoordinator = AuthRefreshCoordinator()

    public static func makeHardenedConfiguration(protocolClasses: [AnyClass]? = nil) -> URLSessionConfiguration {
        let config = URLSessionConfiguration.ephemeral
        config.httpCookieStorage = nil
        config.httpShouldSetCookies = false
        config.httpCookieAcceptPolicy = .never
        config.urlCache = nil
        if let protocolClasses {
            config.protocolClasses = protocolClasses
        }
        return config
    }

    public static func makeHardenedSession(protocolClasses: [AnyClass]? = nil) -> URLSession {
        let config = makeHardenedConfiguration(protocolClasses: protocolClasses)
        return URLSession(configuration: config, delegate: NoRedirectSessionDelegate(), delegateQueue: nil)
    }

    public init(
        pairedSession: PairedSession,
        urlSession: URLSession? = nil,
        sessionStore: SessionStoreProtocol? = nil
    ) {
        self.pairedSession = pairedSession
        self.sessionStore = sessionStore
        if let urlSession {
            self.urlSession = urlSession
            self.ownsSession = false
        } else {
            self.urlSession = Self.makeHardenedSession()
            self.ownsSession = true
        }
        self.origin = PairingURLParser.originString(for: pairedSession.baseURL)
        self.serverEndpoint = ServerEndpoint(
            name: pairedSession.serverName,
            baseURL: pairedSession.baseURL,
            transport: pairedSession.transport
        )
        self.decoder = TonaJSONCoding.makeDecoder()
        self.encoder = TonaJSONCoding.makeEncoder()
    }

    deinit {
        if ownsSession {
            urlSession.finishTasksAndInvalidate()
        }
    }

    public var currentSession: PairedSession {
        sessionLock.lock()
        defer { sessionLock.unlock() }
        return pairedSession
    }

    internal func storeUpdatedSession(_ updated: PairedSession) {
        sessionLock.lock()
        pairedSession = updated
        sessionLock.unlock()
        try? sessionStore?.save(updated)
    }

    public static func pair(
        link: ParsedPairingLink,
        serverName: String? = nil,
        deviceName: String? = nil,
        platform: String = "ios",
        urlSession: URLSession? = nil
    ) async throws -> PairedSession {
        guard let token = link.token, !token.isEmpty else {
            throw PairingURLError.invalidToken
        }
        let sessionToUse = urlSession ?? makeHardenedSession()
        defer {
            if urlSession == nil {
                sessionToUse.finishTasksAndInvalidate()
            }
        }
        let trimmedDevice = deviceName?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let resolvedDeviceName = trimmedDevice.isEmpty ? "Tona iOS" : trimmedDevice

        // Prefer persistent per-device token exchange (/api/pair/exchange), falling back to legacy /api/session on 404/405.
        let exchangeEndpoint = link.baseURL.appendingPathComponent("api/pair/exchange")
        let exchangeBody: [String: String] = [
            "token": token,
            "device_name": resolvedDeviceName,
            "platform": platform,
        ]
        var (data, http, usedEndpoint) = try await postPairingRequest(
            endpoint: exchangeEndpoint,
            origin: link.origin,
            body: exchangeBody,
            urlSession: sessionToUse
        )
        if http.statusCode == 404 || http.statusCode == 405 {
            let legacyEndpoint = link.baseURL.appendingPathComponent("api/session")
            (data, http, usedEndpoint) = try await postPairingRequest(
                endpoint: legacyEndpoint,
                origin: link.origin,
                body: ["token": token],
                urlSession: sessionToUse
            )
        }

        guard (200...299).contains(http.statusCode) else {
            throw TonaAPIError.decode(statusCode: http.statusCode, data: data)
        }
        let cookie = extractCookie(from: http, url: usedEndpoint) ?? ""
        let decoded = try? JSONDecoder().decode(PairExchangeResponse.self, from: data)
        let resolvedName: String
        if let serverName, !serverName.isEmpty {
            resolvedName = serverName
        } else {
            resolvedName = link.baseURL.host ?? "Tona Host"
        }
        return PairedSession(
            serverName: resolvedName,
            baseURL: link.baseURL,
            cookieHeader: cookie,
            transport: link.transport,
            deviceToken: decoded?.deviceToken,
            deviceID: decoded?.deviceID,
            deviceName: decoded?.deviceName ?? resolvedDeviceName
        )
    }

    public static func escapePathSegment(_ segment: String) -> String {
        segment.addingPercentEncoding(withAllowedCharacters: pathSegmentAllowed) ?? ""
    }

    public func verifySession() async throws -> Bool {
        let req = makeRequest(path: "/api/session", method: "GET")
        let (_, http) = try await sendRaw(req)
        return (200...299).contains(http.statusCode)
    }

    public func signOut() async throws {
        let req = makeRequest(path: "/api/session", method: "DELETE")
        _ = try await sendRaw(req, allowAuthRetry: false)
    }

    public func revokeAllSessions() async throws -> Int {
        struct RevokeResp: Decodable { let revoked: Int }
        let req = try makeJSONRequest(path: "/api/sessions/revoke-all", method: "POST", body: EmptyBody())
        let resp: RevokeResp = try await sendJSON(req)
        return resp.revoked
    }

    public func fetchDevicesInfo() async throws -> DevicesInfo {
        let req = makeRequest(path: "/api/devices/info", method: "GET")
        return try await sendJSON(req)
    }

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
        return resp.chats ?? []
    }

    public func createChat(title: String) async throws -> ChatDetail {
        struct Body: Encodable { let title: String }
        let req = try makeJSONRequest(path: "/api/chats", method: "POST", body: Body(title: title))
        return try await sendJSON(req)
    }

    public func getChat(id: String) async throws -> ChatDetail {
        let req = makeRequest(path: "/api/chats/\(escapePath(id))", method: "GET")
        return try await sendJSON(req)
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

    internal func makeRequest(path: String, method: String, queryItems: [URLQueryItem] = []) -> URLRequest {
        let activeSession = currentSession
        let url: URL
        if var components = URLComponents(url: activeSession.baseURL, resolvingAgainstBaseURL: false) {
            components.percentEncodedPath = path
            if !queryItems.isEmpty {
                components.queryItems = queryItems
            }
            url = components.url ?? activeSession.baseURL
        } else {
            url = activeSession.baseURL
        }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.httpShouldHandleCookies = false
        request.setValue("1", forHTTPHeaderField: "X-Tona-App")
        if method != "GET" && method != "HEAD" {
            request.setValue(origin, forHTTPHeaderField: "Origin")
        }
        applyAuthHeaders(to: &request, session: activeSession)
        return request
    }

    internal func makeJSONRequest<T: Encodable>(path: String, method: String, body: T) throws -> URLRequest {
        var request = makeRequest(path: path, method: method)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try encoder.encode(body)
        return request
    }

    internal func sendRaw(_ request: URLRequest, allowAuthRetry: Bool = true) async throws -> (Data, HTTPURLResponse) {
        let (data, response) = try await urlSession.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw TonaAPIError(
                statusCode: 0,
                code: "network",
                message: L10n.t("error.api.invalidResponse", language: L10n.systemDefault())
            )
        }
        if http.statusCode == 401 && allowAuthRetry,
           let refreshed = await attemptSilentDeviceTokenRefresh(
               failedCookie: request.value(forHTTPHeaderField: "Cookie") ?? "",
               failedAuthorization: request.value(forHTTPHeaderField: "Authorization")
           ) {
            var retried = request
            applyAuthHeaders(to: &retried, session: refreshed)
            return try await sendRaw(retried, allowAuthRetry: false)
        }
        return (data, http)
    }

    internal func sendJSON<T: Decodable>(_ request: URLRequest) async throws -> T {
        let (data, http) = try await sendRaw(request)
        try ensureSuccess(http: http, data: data)
        return try decoder.decode(T.self, from: data)
    }

    internal func ensureSuccess(http: HTTPURLResponse, data: Data) throws {
        if (300...399).contains(http.statusCode) {
            throw TonaAPIError(
                statusCode: http.statusCode,
                code: "redirect_blocked",
                message: L10n.t("error.api.redirectBlocked", language: L10n.systemDefault())
            )
        }
        guard (200...299).contains(http.statusCode) else {
            throw TonaAPIError.decode(statusCode: http.statusCode, data: data)
        }
    }

    internal func escapePath(_ segment: String) -> String {
        Self.escapePathSegment(segment)
    }

    private func applyAuthHeaders(to request: inout URLRequest, session: PairedSession) {
        if let deviceToken = session.deviceToken, !deviceToken.isEmpty {
            request.setValue("Bearer \(deviceToken)", forHTTPHeaderField: "Authorization")
        }
        if !session.cookieHeader.isEmpty {
            request.setValue(session.cookieHeader, forHTTPHeaderField: "Cookie")
        }
    }

    private func runSSEStream(
        chatID: String,
        content: String,
        attachments: [ChatAttachment],
        continuation: AsyncThrowingStream<ChatStreamEvent, Error>.Continuation
    ) async throws {
        struct SendBody: Encodable {
            let content: String
            let attachments: [ChatAttachment]?
        }
        var request = try makeJSONRequest(
            path: "/api/chats/\(escapePath(chatID))/messages",
            method: "POST",
            body: SendBody(content: content, attachments: attachments.isEmpty ? nil : attachments)
        )
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")

        #if canImport(Darwin)
        let (bytes, http) = try await openSSEStreamBytes(for: request)
        if (300...399).contains(http.statusCode) {
            throw TonaAPIError(
                statusCode: http.statusCode,
                code: "redirect_blocked",
                message: L10n.t("error.api.redirectBlocked", language: L10n.systemDefault())
            )
        }
        guard (200...299).contains(http.statusCode) else {
            var errorData = Data()
            for try await byte in bytes { errorData.append(byte) }
            throw TonaAPIError.decode(statusCode: http.statusCode, data: errorData)
        }
        var parser = SSEParser()
        for try await line in bytes.lines {
            if let frame = parser.feedLine(line), let event = parser.decodeChatEvent(from: frame) {
                continuation.yield(event)
            }
        }
        if let frame = parser.finish(), let event = parser.decodeChatEvent(from: frame) {
            continuation.yield(event)
        }
        #else
        let (data, http) = try await sendRaw(request)
        try ensureSuccess(http: http, data: data)
        let text = String(data: data, encoding: .utf8) ?? ""
        var parser = SSEParser()
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            if let frame = parser.feedLine(String(line)), let event = parser.decodeChatEvent(from: frame) {
                continuation.yield(event)
            }
        }
        if let frame = parser.finish(), let event = parser.decodeChatEvent(from: frame) {
            continuation.yield(event)
        }
        #endif
    }

    #if canImport(Darwin)
    private func openSSEStreamBytes(
        for request: URLRequest
    ) async throws -> (URLSession.AsyncBytes, HTTPURLResponse) {
        let (initialBytes, initialResponse) = try await urlSession.bytes(for: request)
        guard let initialHTTP = initialResponse as? HTTPURLResponse else {
            throw TonaAPIError(
                statusCode: 0,
                code: "network",
                message: L10n.t("error.api.invalidStream", language: L10n.systemDefault())
            )
        }
        if initialHTTP.statusCode == 401,
           let refreshed = await attemptSilentDeviceTokenRefresh(
               failedCookie: request.value(forHTTPHeaderField: "Cookie") ?? "",
               failedAuthorization: request.value(forHTTPHeaderField: "Authorization")
           ) {
            var retried = request
            applyAuthHeaders(to: &retried, session: refreshed)
            let (retryBytes, retryResponse) = try await urlSession.bytes(for: retried)
            guard let retryHTTP = retryResponse as? HTTPURLResponse else {
                throw TonaAPIError(
                    statusCode: 0,
                    code: "network",
                    message: L10n.t("error.api.invalidStream", language: L10n.systemDefault())
                )
            }
            return (retryBytes, retryHTTP)
        }
        return (initialBytes, initialHTTP)
    }
    #endif

    internal static func postPairingRequest(
        endpoint: URL,
        origin: String,
        body: [String: String],
        urlSession: URLSession
    ) async throws -> (Data, HTTPURLResponse, URL) {
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.httpShouldHandleCookies = false
        request.setValue("1", forHTTPHeaderField: "X-Tona-App")
        request.setValue(origin, forHTTPHeaderField: "Origin")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)

        let (data, response) = try await urlSession.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw TonaAPIError(
                statusCode: 0,
                code: "network",
                message: L10n.t("error.api.invalidServer", language: L10n.systemDefault())
            )
        }
        if (300...399).contains(http.statusCode) {
            throw TonaAPIError(
                statusCode: http.statusCode,
                code: "redirect_blocked",
                message: L10n.t("error.api.pairingRedirectBlocked", language: L10n.systemDefault())
            )
        }
        return (data, http, endpoint)
    }

    internal static func extractCookie(from response: HTTPURLResponse, url: URL) -> String? {
        if let rawHeader = response.value(forHTTPHeaderField: "Set-Cookie"),
           let cookie = PairingURLParser.extractSessionCookie(from: rawHeader) {
            return cookie
        }
        var stringFields: [String: String] = [:]
        for (key, value) in response.allHeaderFields {
            if let k = key as? String, let v = value as? String {
                stringFields[k] = v
            }
        }
        let cookies = HTTPCookie.cookies(withResponseHeaderFields: stringFields, for: url)
        if let match = cookies.first(where: { $0.name.hasPrefix("tona_app_") }) {
            return "\(match.name)=\(match.value)"
        }
        return nil
    }
}

private struct EmptyBody: Encodable {}
