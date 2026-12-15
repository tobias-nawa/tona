// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Outcome of a silent `/api/auth` device-token refresh attempt following HTTP 401.
internal enum AuthRefreshOutcome: Sendable {
    case refreshed(PairedSession)
    case revoked
    case transientFailure(Error)
    case detached
}

/// Coalesces concurrent 401 silent-refresh requests onto a single in-flight `/api/auth` Task.
internal actor AuthRefreshCoordinator {
    private var inFlightTask: Task<AuthRefreshOutcome, Never>?

    func refresh(
        using operation: @escaping @Sendable () async -> AuthRefreshOutcome
    ) async -> AuthRefreshOutcome {
        if let existing = inFlightTask {
            return await existing.value
        }
        let task = Task {
            await operation()
        }
        inFlightTask = task
        let result = await task.value
        inFlightTask = nil
        return result
    }
}

extension TonaHTTPClient {
    internal static func isValidPairingConfirmation(
        cookie: String,
        response: HTTPURLResponse,
        decoded: PairExchangeResponse?
    ) -> Bool {
        if !cookie.isEmpty {
            return true
        }
        guard TonaAPIError.isJSONContentType(in: response) else {
            return false
        }
        let hasDeviceToken = !(decoded?.deviceToken?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        return hasDeviceToken || decoded?.ok == true
    }

    internal static func isValidSessionVerification(
        response: HTTPURLResponse,
        data: Data
    ) -> Bool {
        if response.statusCode == 204 {
            let hasContentType = response.value(forHTTPHeaderField: "Content-Type") != nil
            return data.isEmpty && (!hasContentType || TonaAPIError.isJSONContentType(in: response))
        }
        guard TonaAPIError.isJSONContentType(in: response) else {
            return false
        }
        return (try? JSONSerialization.jsonObject(with: data)) is [String: Any]
    }

    internal func verifySessionForTokenlessPairing() async throws -> Bool {
        let req = makeRequest(path: "/api/session", method: "GET")
        let (data, http) = try await sendRaw(req)
        guard (200...299).contains(http.statusCode) else {
            return false
        }
        guard Self.isValidSessionVerification(response: http, data: data) else {
            return false
        }
        if http.statusCode != 204 {
            return true
        }
        return await confirmJSONHostEndpoint()
    }

    private func confirmJSONHostEndpoint() async -> Bool {
        for path in ["/api/devices/info", "/api/models"] {
            let req = makeRequest(path: path, method: "GET")
            guard let (data, http) = try? await sendRaw(req, allowAuthRetry: false) else {
                return false
            }
            if (200...299).contains(http.statusCode) {
                return TonaAPIError.isJSONContentType(in: http)
                    && (try? JSONSerialization.jsonObject(with: data)) is [String: Any]
            }
            if http.statusCode != 404 && http.statusCode != 405 {
                return false
            }
        }
        return false
    }

    internal func clearInMemoryCredentials() {
        sessionLock.lock()
        pairedSession = PairedSession(
            serverName: pairedSession.serverName,
            baseURL: pairedSession.baseURL,
            cookieHeader: "",
            transport: pairedSession.transport,
            pairedAt: pairedSession.pairedAt,
            deviceToken: nil,
            deviceID: nil,
            deviceName: pairedSession.deviceName
        )
        sessionLock.unlock()
    }

    internal func adoptExternalSession(_ updated: PairedSession) -> Bool {
        sessionLock.lock()
        defer { sessionLock.unlock() }
        guard !detached else { return false }
        pairedSession = updated
        return true
    }

    internal func reloadNewerSessionFromStore(
        matching snapshot: PairedSession,
        failedCookie: String,
        failedAuthorization: String?
    ) -> PairedSession? {
        guard let stored = sessionStore?.load(),
              sessionIdentityMatches(
                  stored,
                  expectedBaseURL: snapshot.baseURL.absoluteString,
                  expectedDeviceID: snapshot.deviceID
              ) else {
            return nil
        }
        let storedAuth = stored.deviceToken.flatMap { $0.isEmpty ? nil : "Bearer \($0)" }
        let hasNewerCookie = !stored.cookieHeader.isEmpty && stored.cookieHeader != failedCookie
        let hasNewerToken = storedAuth != nil && storedAuth != failedAuthorization
        guard hasNewerCookie || hasNewerToken else {
            return nil
        }
        return adoptExternalSession(stored) ? stored : nil
    }

    internal func attemptSilentDeviceTokenRefresh(
        failedCookie: String,
        failedAuthorization: String?
    ) async -> AuthRefreshOutcome {
        guard !isDetached else { return .detached }
        return await refreshCoordinator.refresh { [weak self] in
            guard let self, !self.isDetached else { return .detached }
            let latest = self.currentSession
            let latestAuth = latest.deviceToken.flatMap { $0.isEmpty ? nil : "Bearer \($0)" }
            if (!latest.cookieHeader.isEmpty && latest.cookieHeader != failedCookie)
                || (latestAuth != nil && latestAuth != failedAuthorization) {
                return .refreshed(latest)
            }
            if let fromStore = self.reloadNewerSessionFromStore(
                matching: latest,
                failedCookie: failedCookie,
                failedAuthorization: failedAuthorization
            ) {
                return .refreshed(fromStore)
            }
            return await self.performDeviceTokenRefresh(snapshot: latest)
        }
    }

    private func performDeviceTokenRefresh(snapshot: PairedSession) async -> AuthRefreshOutcome {
        guard !isDetached else { return .detached }
        let expectedBase = snapshot.baseURL.absoluteString
        let expectedDevice = snapshot.deviceID
        guard let deviceToken = snapshot.deviceToken, !deviceToken.isEmpty else {
            // Legacy cookie-only or tokenless open-LAN sessions cannot refresh after 401;
            // revoke at most once when this client owns a stored session or revocation callback.
            return await handleVerifiedRevocation(
                hasLegacyCookie: !snapshot.cookieHeader.isEmpty,
                expectedBase: expectedBase,
                expectedDevice: expectedDevice,
                expectedDeviceToken: nil
            )
        }
        let endpoint = snapshot.baseURL.appendingPathComponent("api/auth")
        var body: [String: String] = [
            "token": deviceToken,
            "platform": "ios",
        ]
        if let deviceName = snapshot.deviceName, !deviceName.isEmpty {
            body["device_name"] = deviceName
        }
        let data: Data
        let http: HTTPURLResponse
        let usedURL: URL
        do {
            (data, http, usedURL) = try await Self.postPairingRequest(
                endpoint: endpoint,
                origin: origin,
                body: body,
                urlSession: urlSession
            )
        } catch {
            return isDetached ? .detached : .transientFailure(error)
        }
        guard !isDetached else { return .detached }
        if TonaAPIError.isServerAuthRevocation(statusCode: http.statusCode, response: http, data: data) {
            if let fromStore = reloadNewerSessionFromStore(
                matching: snapshot,
                failedCookie: snapshot.cookieHeader,
                failedAuthorization: "Bearer \(deviceToken)"
            ) {
                return .refreshed(fromStore)
            }
            return await handleVerifiedRevocation(
                hasLegacyCookie: true,
                expectedBase: expectedBase,
                expectedDevice: expectedDevice,
                expectedDeviceToken: deviceToken
            )
        }
        guard (200...299).contains(http.statusCode) else {
            return .transientFailure(
                TonaAPIError.decode(statusCode: http.statusCode, response: http, data: data)
            )
        }
        let newCookie = Self.extractCookie(from: http, url: usedURL)
        let decoded = try? JSONDecoder().decode(PairExchangeResponse.self, from: data)
        guard Self.isValidPairingConfirmation(cookie: newCookie ?? "", response: http, decoded: decoded) else {
            return .transientFailure(PairingURLError.unverifiedSession)
        }
        let updated = snapshot.updatingCredentials(
            cookieHeader: newCookie,
            deviceToken: decoded?.deviceToken,
            deviceID: decoded?.deviceID
        )
        let stored = storeUpdatedSession(
            updated,
            expectedBaseURL: expectedBase,
            expectedDeviceID: expectedDevice
        )
        if isDetached || !stored {
            return .detached
        }
        return .refreshed(updated)
    }

    private func handleVerifiedRevocation(
        hasLegacyCookie: Bool,
        expectedBase: String,
        expectedDevice: String?,
        expectedDeviceToken: String?
    ) async -> AuthRefreshOutcome {
        guard !isDetached else { return .detached }
        let cleared = clearStoredSession(
            expectedBaseURL: expectedBase,
            expectedDeviceID: expectedDevice,
            expectedDeviceToken: expectedDeviceToken
        )
        guard cleared else {
            if let stored = sessionStore?.load(),
               sessionIdentityMatches(stored, expectedBaseURL: expectedBase, expectedDeviceID: expectedDevice),
               stored.deviceToken != expectedDeviceToken,
               adoptExternalSession(stored) {
                return .refreshed(stored)
            }
            return .detached
        }
        if claimRevocationIfNeeded(hasLegacyCookie: hasLegacyCookie),
           !isDetached,
           let handler = authRevokedHandler() {
            await handler()
        }
        return isDetached ? .detached : .revoked
    }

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
