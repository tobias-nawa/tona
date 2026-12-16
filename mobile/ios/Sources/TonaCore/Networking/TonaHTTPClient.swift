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

    internal let sessionLock = NSLock()
    internal var pairedSession: PairedSession
    private var onAuthRevoked: (@Sendable () async -> Void)?
    internal var detached: Bool = false
    private var hasRevokedSession: Bool = false
    internal let sessionStore: SessionStoreProtocol?
    internal let urlSession: URLSession
    private let ownsSession: Bool
    internal let origin: String
    internal let decoder: JSONDecoder
    private let encoder: JSONEncoder
    internal let refreshCoordinator = AuthRefreshCoordinator()

    /// Server read deadline for a document upload (5 minutes) plus margin for the response.
    public static let uploadTimeoutInterval: TimeInterval = 330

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
        sessionStore: SessionStoreProtocol? = nil,
        onAuthRevoked: (@Sendable () async -> Void)? = nil
    ) {
        self.pairedSession = pairedSession
        self.sessionStore = sessionStore
        self.onAuthRevoked = onAuthRevoked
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

    public var isDetached: Bool {
        sessionLock.lock()
        defer { sessionLock.unlock() }
        return detached
    }

    /// Detaches this client from active session ownership, clearing callbacks, refusing future
    /// session store mutations, and cancelling in-flight URLSession tasks.
    public func detach(invalidateSession: Bool = true) {
        sessionLock.lock()
        let alreadyDetached = detached
        detached = true
        onAuthRevoked = nil
        sessionLock.unlock()
        guard !alreadyDetached else { return }
        if invalidateSession && ownsSession {
            urlSession.invalidateAndCancel()
        } else {
            urlSession.getAllTasks { tasks in
                for task in tasks {
                    task.cancel()
                }
            }
        }
    }

    @discardableResult
    internal func storeUpdatedSession(
        _ updated: PairedSession,
        expectedBaseURL: String,
        expectedDeviceID: String?
    ) -> Bool {
        sessionLock.lock()
        if detached {
            sessionLock.unlock()
            return false
        }
        pairedSession = updated
        sessionLock.unlock()
        guard let sessionStore else { return true }
        return (try? sessionStore.saveIfMatching(
            updated,
            expectedBaseURL: expectedBaseURL,
            expectedDeviceID: expectedDeviceID
        )) ?? false
    }

    public func setOnAuthRevoked(_ handler: (@Sendable () async -> Void)?) {
        sessionLock.lock()
        onAuthRevoked = detached ? nil : handler
        sessionLock.unlock()
    }

    internal func authRevokedHandler() -> (@Sendable () async -> Void)? {
        sessionLock.lock()
        defer { sessionLock.unlock() }
        return detached ? nil : onAuthRevoked
    }

    internal func claimRevocationIfNeeded(hasLegacyCookie: Bool) -> Bool {
        sessionLock.lock()
        defer { sessionLock.unlock() }
        guard !detached, !hasRevokedSession else { return false }
        guard hasLegacyCookie || sessionStore != nil || onAuthRevoked != nil else { return false }
        hasRevokedSession = true
        return true
    }

    @discardableResult
    internal func clearStoredSession(
        expectedBaseURL: String? = nil,
        expectedDeviceID: String? = nil,
        expectedDeviceToken: String? = nil
    ) -> Bool {
        sessionLock.lock()
        let wasDetached = detached
        let targetBase = expectedBaseURL ?? pairedSession.baseURL.absoluteString
        let targetDeviceID = expectedDeviceID ?? pairedSession.deviceID
        let targetToken = expectedDeviceToken ?? pairedSession.deviceToken
        sessionLock.unlock()
        guard !wasDetached else { return false }
        if let sessionStore {
            let cleared = (try? sessionStore.clearIfMatching(
                baseURL: targetBase,
                deviceID: targetDeviceID,
                expectedDeviceToken: targetToken
            )) ?? false
            if !cleared && sessionStore.load() != nil {
                return false
            }
        }
        clearInMemoryCredentials()
        return true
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
            throw TonaAPIError.decode(statusCode: http.statusCode, response: http, data: data)
        }
        let cookie = extractCookie(from: http, url: usedEndpoint) ?? ""
        let decoded = try? JSONDecoder().decode(PairExchangeResponse.self, from: data)
        guard Self.isValidPairingConfirmation(cookie: cookie, response: http, decoded: decoded) else {
            throw PairingURLError.unverifiedSession
        }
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
        let (data, http) = try await sendRaw(req)
        if (200...299).contains(http.statusCode) {
            if Self.isValidSessionVerification(response: http, data: data) {
                return true
            }
            throw PairingURLError.unverifiedSession
        }
        if TonaAPIError.isServerAuthRevocation(statusCode: http.statusCode, response: http, data: data) {
            return false
        }
        try ensureSuccess(http: http, data: data)
        return false
    }

    public static let signOutTimeoutInterval: TimeInterval = 4.0

    public func signOut() async throws {
        _ = adoptLatestMatchingSessionFromStore(allowWhenDetached: true)
        var activeSession = currentSession
        var didRefresh = false
        let deviceID = activeSession.deviceID?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !deviceID.isEmpty {
            let (status, refreshed) = try await sendSignOutDelete(
                path: "/api/devices/\(escapePath(deviceID))",
                session: activeSession
            )
            if let refreshed {
                activeSession = refreshed
                didRefresh = true
            }
            if status != 404 && status != 405 {
                return
            }
        }
        var req = makeRequest(path: "/api/session", method: "DELETE", session: activeSession)
        req.timeoutInterval = Self.signOutTimeoutInterval
        _ = try await sendSignOutDelete(request: req, session: activeSession, allowRefresh: !didRefresh)
    }

    public func revokeAllSessions() async throws -> Int {
        struct RevokeResp: Decodable { let revoked: Int }
        _ = adoptLatestMatchingSessionFromStore(allowWhenDetached: true)
        var req = try makeJSONRequest(path: "/api/sessions/revoke-all", method: "POST", body: EmptyBody())
        req.timeoutInterval = Self.signOutTimeoutInterval
        let (data, http) = try await sendRaw(
            req, allowAuthRetry: true, allowWhenDetached: true, authRefreshTimeoutInterval: Self.signOutTimeoutInterval
        )
        try ensureSuccess(http: http, data: data)
        return try decoder.decode(RevokeResp.self, from: data).revoked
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

    internal func makeRequest(
        path: String, method: String, queryItems: [URLQueryItem] = [], session: PairedSession? = nil
    ) -> URLRequest {
        let activeSession = session ?? currentSession
        let url: URL
        if var components = URLComponents(url: activeSession.baseURL, resolvingAgainstBaseURL: false) {
            components.percentEncodedPath = path
            if !queryItems.isEmpty {
                components.queryItems = queryItems
                // URLQueryItem leaves "+" literal, but the Go server decodes it as a space.
                components.percentEncodedQuery = components.percentEncodedQuery?
                    .replacingOccurrences(of: "+", with: "%2B")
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

    internal func sendRaw(
        _ request: URLRequest,
        allowAuthRetry: Bool = true,
        allowWhenDetached: Bool = false,
        authRefreshTimeoutInterval: TimeInterval? = nil
    ) async throws -> (Data, HTTPURLResponse) {
        if !allowWhenDetached && isDetached {
            throw CancellationError()
        }
        let (data, response) = try await urlSession.data(for: request)
        if !allowWhenDetached && isDetached {
            throw CancellationError()
        }
        guard let http = response as? HTTPURLResponse else {
            throw TonaAPIError(
                statusCode: 0,
                code: "network",
                message: L10n.t("error.api.invalidResponse", language: L10n.systemDefault())
            )
        }
        if allowAuthRetry && TonaAPIError.isServerAuthRevocation(statusCode: http.statusCode, response: http, data: data) {
            return try await retryAfterAuthRevocation(
                request: request,
                data: data,
                http: http,
                allowWhenDetached: allowWhenDetached,
                timeoutInterval: authRefreshTimeoutInterval
            )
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
            throw TonaAPIError.decode(statusCode: http.statusCode, response: http, data: data)
        }
    }

    internal func escapePath(_ segment: String) -> String {
        Self.escapePathSegment(segment)
    }

    internal func applyAuthHeaders(to request: inout URLRequest, session: PairedSession) {
        if let deviceToken = session.deviceToken, !deviceToken.isEmpty {
            request.setValue("Bearer \(deviceToken)", forHTTPHeaderField: "Authorization")
        }
        if !session.cookieHeader.isEmpty {
            request.setValue(session.cookieHeader, forHTTPHeaderField: "Cookie")
        }
    }
}

private struct EmptyBody: Encodable {}
