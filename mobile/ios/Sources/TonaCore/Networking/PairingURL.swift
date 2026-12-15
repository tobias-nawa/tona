// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

public struct ParsedPairingLink: Equatable, Sendable {
    public let baseURL: URL
    public let token: String?
    public let origin: String
    public let transport: ServerTransport

    public init(baseURL: URL, token: String?, origin: String, transport: ServerTransport) {
        self.baseURL = baseURL
        self.token = token
        self.origin = origin
        self.transport = transport
    }
}

public struct PendingPairingRequest: Equatable, Identifiable, Sendable {
    public let id: String
    public let rawURL: String
    public let parsed: ParsedPairingLink
    public let replacesExistingHost: String?

    public init(
        id: String = UUIDv7.generate(),
        rawURL: String,
        parsed: ParsedPairingLink,
        replacesExistingHost: String? = nil
    ) {
        self.id = id
        self.rawURL = rawURL
        self.parsed = parsed
        self.replacesExistingHost = replacesExistingHost
    }

    public var targetHost: String {
        guard let host = parsed.baseURL.host else { return parsed.baseURL.absoluteString }
        if let port = parsed.baseURL.port, port != 80, port != 443 {
            return "\(host):\(port)"
        }
        return host
    }

    public var targetScheme: String {
        (parsed.baseURL.scheme ?? "http").uppercased()
    }
}

/// Tracks a staged deep-link pairing request across alert dismissal where `isPresented.set(false)`
/// can clear the slot synchronously before the confirm action's async task executes.
public struct PendingPairingSlot: Equatable, Sendable {
    public private(set) var pending: PendingPairingRequest?

    public init(pending: PendingPairingRequest? = nil) {
        self.pending = pending
    }

    public mutating func stage(_ request: PendingPairingRequest) {
        pending = request
    }

    public mutating func cancel() {
        pending = nil
    }

    public mutating func consume(matchingID id: String? = nil) -> PendingPairingRequest? {
        guard let request = pending else { return nil }
        if let id, request.id != id { return nil }
        pending = nil
        return request
    }

    public mutating func confirm(captured: PendingPairingRequest? = nil) -> PendingPairingRequest? {
        if let captured {
            _ = consume(matchingID: captured.id)
            return captured
        }
        return consume()
    }
}

public enum PairingURLError: Error, Equatable, LocalizedError, Sendable {
    case emptyInput
    case invalidURL
    case unsupportedScheme
    case missingHost
    case publicHTTPBlocked
    case invalidToken
    case missingToken
    case appLocked
    case unverifiedSession

    public var errorDescription: String? {
        let lang = L10n.systemDefault()
        switch self {
        case .emptyInput: return L10n.t("error.pairing.emptyInput", language: lang)
        case .invalidURL: return L10n.t("error.pairing.invalidURL", language: lang)
        case .unsupportedScheme: return L10n.t("error.pairing.unsupportedScheme", language: lang)
        case .missingHost: return L10n.t("error.pairing.missingHost", language: lang)
        case .publicHTTPBlocked: return L10n.t("error.pairing.publicHTTPBlocked", language: lang)
        case .invalidToken: return L10n.t("error.pairing.invalidToken", language: lang)
        case .missingToken: return L10n.t("error.pairing.missingToken", language: lang)
        case .appLocked: return L10n.t("error.pairing.appLocked", language: lang)
        case .unverifiedSession: return L10n.t("error.pairing.unverifiedSession", language: lang)
        }
    }
}

public enum RevokeAllOutcome: Equatable, Sendable {
    case revoked(Int)
    case failed(String)
}

/// Security policy guarding deep-link pairing and preventing unverified tokenless session persistence.
public enum PairingPolicy: Sendable {
    public static func stageDeepLink(
        _ rawURL: String,
        isLocked: Bool,
        existingSession: PairedSession?
    ) throws -> PendingPairingRequest {
        guard !isLocked else {
            throw PairingURLError.appLocked
        }
        let parsed = try PairingURLParser.parse(rawURL)
        guard let token = parsed.token, !token.isEmpty else {
            throw PairingURLError.missingToken
        }
        let existingHost: String? = existingSession.map { session in
            let host = session.baseURL.host ?? session.serverName
            if let port = session.baseURL.port, port != 80, port != 443 {
                return "\(host):\(port)"
            }
            return host
        }
        return PendingPairingRequest(
            rawURL: rawURL,
            parsed: parsed,
            replacesExistingHost: existingHost
        )
    }

    public static func verifyPairing(
        rawURL: String,
        serverName: String? = nil,
        deviceName: String? = nil,
        urlSession: URLSession? = nil
    ) async throws -> PairedSession {
        let parsed = try PairingURLParser.parse(rawURL)
        if let token = parsed.token, !token.isEmpty {
            return try await TonaHTTPClient.pair(
                link: parsed,
                serverName: serverName,
                deviceName: deviceName,
                urlSession: urlSession
            )
        }

        // Reject unverified tokenless manual URLs unless the host confirms a valid Tona JSON session.
        let candidate = PairedSession(
            serverName: serverName?.isEmpty == false ? serverName! : (parsed.baseURL.host ?? "Tona Host"),
            baseURL: parsed.baseURL,
            cookieHeader: "",
            transport: parsed.transport
        )
        let probeClient = TonaHTTPClient(pairedSession: candidate, urlSession: urlSession)
        let verified = (try? await probeClient.verifySessionForTokenlessPairing()) ?? false
        guard verified else {
            throw PairingURLError.unverifiedSession
        }
        return candidate
    }

    public static func pairVerified(
        rawURL: String,
        serverName: String? = nil,
        deviceName: String? = nil,
        sessionStore: SessionStoreProtocol,
        urlSession: URLSession? = nil
    ) async throws -> PairedSession {
        let session = try await verifyPairing(
            rawURL: rawURL,
            serverName: serverName,
            deviceName: deviceName,
            urlSession: urlSession
        )
        try sessionStore.save(session)
        return session
    }

    /// Returns true when pairing must wipe cached offline state and outbox operations.
    /// Keeps the existing store only when re-authenticating against the same normalized host origin.
    public static func shouldResetOfflineStore(
        wasDemoMode: Bool,
        previousBaseURL: URL?,
        newBaseURL: URL
    ) -> Bool {
        if wasDemoMode {
            return true
        }
        guard let previousBaseURL else {
            return true
        }
        let prevOrigin = PairingURLParser.originString(for: previousBaseURL).lowercased()
        let nextOrigin = PairingURLParser.originString(for: newBaseURL).lowercased()
        return prevOrigin != nextOrigin
    }

    public static let signOutRevocationTimeoutNanoseconds: UInt64 = 4_000_000_000

    /// Clears persisted credentials and wipes local offline state before entering Demo mode or
    /// after session revocation so paired workspace data and outbox mutations stay isolated.
    public static func clearSessionAndWorkspace(
        sessionStore: SessionStoreProtocol,
        offlineStore: OfflineWorkspaceStore
    ) async {
        try? sessionStore.clear()
        try? await offlineStore.reset()
    }

    /// Clears persisted credentials and wipes the local offline workspace only when the stored
    /// session still matches the expected host and device identity.
    @discardableResult
    public static func clearSessionAndWorkspaceIfMatching(
        sessionStore: SessionStoreProtocol,
        offlineStore: OfflineWorkspaceStore,
        expectedBaseURL: String,
        expectedDeviceID: String?
    ) async -> Bool {
        let cleared = (try? sessionStore.clearIfMatching(
            baseURL: expectedBaseURL,
            deviceID: expectedDeviceID
        )) ?? false
        if !cleared && sessionStore.load() != nil {
            return false
        }
        try? await offlineStore.reset()
        return true
    }

    /// Awaits server confirmation of `POST /api/sessions/revoke-all` within a bounded timeout.
    public static func confirmRevokeAll(
        outgoingClient: TonaClientProtocol,
        timeoutNanoseconds: UInt64 = signOutRevocationTimeoutNanoseconds
    ) async -> RevokeAllOutcome {
        await withTaskGroup(of: RevokeAllOutcome.self) { group in
            group.addTask {
                do {
                    return .revoked(try await outgoingClient.revokeAllSessions())
                } catch {
                    return .failed(error.localizedDescription)
                }
            }
            group.addTask {
                try? await Task.sleep(nanoseconds: timeoutNanoseconds)
                return .failed(URLError(.timedOut).localizedDescription)
            }
            let first = await group.next() ?? .failed(URLError(.timedOut).localizedDescription)
            group.cancelAll()
            return first
        }
    }

    /// Awaits server confirmation of `POST /api/sessions/revoke-all` within a bounded timeout
    /// before clearing local credentials and offline workspace. Preserves the local session and
    /// workspace whenever revocation fails or times out so callers never confirm a failed revoke.
    public static func revokeAllSessionsWithConfirmation(
        sessionStore: SessionStoreProtocol,
        offlineStore: OfflineWorkspaceStore,
        outgoingClient: TonaClientProtocol,
        timeoutNanoseconds: UInt64 = signOutRevocationTimeoutNanoseconds,
        beforeLocalClear: (@Sendable () async -> Bool)? = nil
    ) async -> RevokeAllOutcome {
        let outcome = await confirmRevokeAll(
            outgoingClient: outgoingClient,
            timeoutNanoseconds: timeoutNanoseconds
        )
        if case .revoked = outcome {
            if let beforeLocalClear, !(await beforeLocalClear()) {
                return outcome
            }
            await clearSessionAndWorkspace(sessionStore: sessionStore, offlineStore: offlineStore)
        }
        return outcome
    }

    /// Returns true when a failed pairing commit must roll back the active session to
    /// unauthenticated onboarding because `beforeCommit` already detached the prior client
    /// and no newer session transition has superseded this attempt.
    public static func shouldRollbackFailedPairingCommit(
        didRunBeforeCommit: Bool,
        isCurrentTransition: Bool
    ) -> Bool {
        didRunBeforeCommit && isCurrentTransition
    }

    /// Returns true when an active non-demo session's persisted credentials have been cleared
    /// (for example by the Share Extension after server revocation) and local cleanup must run,
    /// even if the user currently has "Switch Server" (`OnboardingView`) open.
    public static func shouldRevokeMissingSession(
        isDemoMode: Bool,
        isLocked: Bool,
        isPairing: Bool,
        isUITesting: Bool,
        isStoredSessionMissing: @autoclosure () -> Bool
    ) -> Bool {
        !isDemoMode && !isLocked && !isPairing && !isUITesting && isStoredSessionMissing()
    }

    /// Wipes local credentials and offline workspace immediately, then fires best-effort
    /// server-side revocation in a detached task bounded by `revocationTimeoutNanoseconds`.
    @discardableResult
    public static func signOutLocallyAndRevokeInBackground(
        sessionStore: SessionStoreProtocol,
        offlineStore: OfflineWorkspaceStore,
        outgoingClient: TonaClientProtocol?,
        revokeAll: Bool,
        revocationTimeoutNanoseconds: UInt64 = signOutRevocationTimeoutNanoseconds
    ) async -> Task<Void, Never>? {
        if let httpClient = outgoingClient as? TonaHTTPClient {
            _ = httpClient.adoptLatestMatchingSessionFromStore(from: sessionStore, allowWhenDetached: true)
        }
        await clearSessionAndWorkspace(sessionStore: sessionStore, offlineStore: offlineStore)
        guard let outgoingClient else { return nil }
        return Task.detached(priority: .utility) {
            await withTaskGroup(of: Void.self) { group in
                group.addTask {
                    if revokeAll {
                        _ = try? await outgoingClient.revokeAllSessions()
                    } else {
                        try? await outgoingClient.signOut()
                    }
                }
                group.addTask {
                    try? await Task.sleep(nanoseconds: revocationTimeoutNanoseconds)
                }
                _ = await group.next()
                group.cancelAll()
            }
        }
    }
}

public enum PairingURLParser: Sendable {
    public static func parse(_ rawInput: String) throws -> ParsedPairingLink {
        let trimmed = rawInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw PairingURLError.emptyInput }

        let normalizedInput = unwrapCustomScheme(trimmed)
        let candidate = ensureScheme(normalizedInput)
        guard let components = URLComponents(string: candidate) else {
            throw PairingURLError.invalidURL
        }

        let scheme = (components.scheme ?? "").lowercased()
        guard scheme == "http" || scheme == "https" else {
            throw PairingURLError.unsupportedScheme
        }
        guard let host = components.host, !host.isEmpty else {
            throw PairingURLError.missingHost
        }
        if scheme == "http" && !isPrivateLANHost(host) {
            throw PairingURLError.publicHTTPBlocked
        }

        let token = try extractToken(from: components)
        var baseComponents = URLComponents()
        baseComponents.scheme = scheme
        baseComponents.host = host
        baseComponents.port = components.port

        guard let baseURL = baseComponents.url else {
            throw PairingURLError.invalidURL
        }

        let origin = buildOrigin(scheme: scheme, host: host, port: components.port)
        let transport: ServerTransport = scheme == "https" ? .https : .lan
        return ParsedPairingLink(baseURL: baseURL, token: token, origin: origin, transport: transport)
    }

    public static func originString(for url: URL) -> String {
        let scheme = (url.scheme ?? "http").lowercased()
        let host = url.host ?? "127.0.0.1"
        return buildOrigin(scheme: scheme, host: host, port: url.port)
    }

    public static func extractSessionCookie(from setCookieHeader: String) -> String? {
        // Handle comma-separated Set-Cookie headers while ignoring Expires dates.
        let parts = setCookieHeader.components(separatedBy: ",")
        for part in parts {
            let trimmed = part.trimmingCharacters(in: .whitespaces)
            guard let pair = trimmed.split(separator: ";", maxSplits: 1).first else { continue }
            let cookieKV = pair.trimmingCharacters(in: .whitespaces)
            if cookieKV.hasPrefix("tona_app_") && cookieKV.contains("=") {
                return cookieKV
            }
        }
        return nil
    }

    private static func unwrapCustomScheme(_ input: String) -> String {
        guard input.lowercased().hasPrefix("tona://"),
              let components = URLComponents(string: input),
              let embedded = components.queryItems?.first(where: { $0.name == "url" })?.value,
              !embedded.isEmpty else {
            return input
        }
        return embedded
    }

    private static func ensureScheme(_ input: String) -> String {
        if input.contains("://") { return input }
        return "http://\(input)"
    }

    private static func extractToken(from components: URLComponents) throws -> String? {
        if let fragment = components.fragment, !fragment.isEmpty {
            if let token = parseKeyValue(fragment, key: "token") {
                try validateToken(token)
                return token
            }
        }
        if let queryToken = components.queryItems?.first(where: { $0.name == "token" })?.value,
           !queryToken.isEmpty {
            try validateToken(queryToken)
            return queryToken
        }
        return nil
    }

    private static func parseKeyValue(_ raw: String, key: String) -> String? {
        for pair in raw.split(separator: "&") {
            let parts = pair.split(separator: "=", maxSplits: 1)
            if parts.count == 2 && String(parts[0]) == key {
                return String(parts[1]).removingPercentEncoding ?? String(parts[1])
            }
        }
        return nil
    }

    private static func validateToken(_ token: String) throws {
        guard token.count >= 8 && token.count <= 256 else {
            throw PairingURLError.invalidToken
        }
        let allowed = CharacterSet(charactersIn: "0123456789abcdefABCDEF-_")
        guard token.unicodeScalars.allSatisfy({ allowed.contains($0) }) else {
            throw PairingURLError.invalidToken
        }
    }

    private static func buildOrigin(scheme: String, host: String, port: Int?) -> String {
        let formattedHost = host.contains(":") ? "[\(host)]" : host
        if let port {
            let isDefault = (scheme == "http" && port == 80) || (scheme == "https" && port == 443)
            if !isDefault {
                return "\(scheme)://\(formattedHost):\(port)"
            }
        }
        return "\(scheme)://\(formattedHost)"
    }
}
