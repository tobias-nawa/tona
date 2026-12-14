// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Coalesces concurrent 401 silent-refresh requests onto a single in-flight `/api/auth` Task.
internal actor AuthRefreshCoordinator {
    private var inFlightTask: Task<PairedSession?, Never>?

    func refresh(
        using operation: @escaping @Sendable () async -> PairedSession?
    ) async -> PairedSession? {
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
    internal func attemptSilentDeviceTokenRefresh(
        failedCookie: String,
        failedAuthorization: String?
    ) async -> PairedSession? {
        guard !isDetached else { return nil }
        return await refreshCoordinator.refresh { [weak self] in
            guard let self, !self.isDetached else { return nil }
            let latest = self.currentSession
            let latestAuth = latest.deviceToken.flatMap { $0.isEmpty ? nil : "Bearer \($0)" }
            if (!latest.cookieHeader.isEmpty && latest.cookieHeader != failedCookie)
                || (latestAuth != nil && latestAuth != failedAuthorization) {
                return latest
            }
            return await self.performDeviceTokenRefresh(snapshot: latest)
        }
    }

    private func performDeviceTokenRefresh(snapshot: PairedSession) async -> PairedSession? {
        guard !isDetached else { return nil }
        let expectedBase = snapshot.baseURL.absoluteString
        let expectedDevice = snapshot.deviceID
        guard let deviceToken = snapshot.deviceToken, !deviceToken.isEmpty else {
            // Legacy cookie-only session: a 401 cannot be refreshed, so revoke once and clear stored credentials.
            if !snapshot.cookieHeader.isEmpty {
                let cleared = clearStoredSession(expectedBaseURL: expectedBase, expectedDeviceID: expectedDevice)
                if cleared, !isDetached, let handler = authRevokedHandler() {
                    await handler()
                }
            }
            return nil
        }
        let endpoint = snapshot.baseURL.appendingPathComponent("api/auth")
        var body: [String: String] = [
            "token": deviceToken,
            "platform": "ios",
        ]
        if let deviceName = snapshot.deviceName, !deviceName.isEmpty {
            body["device_name"] = deviceName
        }
        guard let (data, http, usedURL) = try? await Self.postPairingRequest(
            endpoint: endpoint,
            origin: origin,
            body: body,
            urlSession: urlSession
        ) else {
            return nil
        }
        guard !isDetached else { return nil }
        if http.statusCode == 401 || http.statusCode == 403 {
            let cleared = clearStoredSession(expectedBaseURL: expectedBase, expectedDeviceID: expectedDevice)
            if cleared, !isDetached, let handler = authRevokedHandler() {
                await handler()
            }
            return nil
        }
        guard (200...299).contains(http.statusCode) else {
            return nil
        }
        let newCookie = Self.extractCookie(from: http, url: usedURL)
        let decoded = try? JSONDecoder().decode(PairExchangeResponse.self, from: data)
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
        return stored ? updated : nil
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
