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
        await refreshCoordinator.refresh { [weak self] in
            guard let self else { return nil }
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
        guard let deviceToken = snapshot.deviceToken, !deviceToken.isEmpty else {
            // Legacy cookie-only session: a 401 cannot be refreshed, so revoke once and clear stored credentials.
            if !snapshot.cookieHeader.isEmpty {
                clearStoredSession()
                if let handler = authRevokedHandler() {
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
        if http.statusCode == 401 || http.statusCode == 403 {
            clearStoredSession()
            if let handler = authRevokedHandler() {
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
        storeUpdatedSession(updated)
        return updated
    }
}
