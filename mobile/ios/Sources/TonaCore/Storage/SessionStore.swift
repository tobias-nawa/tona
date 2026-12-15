// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(Security)
import Security
#endif

internal func sessionIdentityMatches(
    _ session: PairedSession,
    expectedBaseURL: String,
    expectedDeviceID: String?
) -> Bool {
    let storedOrigin = PairingURLParser.originString(for: session.baseURL).lowercased()
    let expectedOrigin: String
    if let parsed = URL(string: expectedBaseURL) {
        expectedOrigin = PairingURLParser.originString(for: parsed).lowercased()
    } else {
        expectedOrigin = expectedBaseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/")).lowercased()
    }
    guard storedOrigin == expectedOrigin else { return false }
    return session.deviceID == expectedDeviceID
}

internal func sessionCredentialsMatch(
    _ session: PairedSession,
    expectedBaseURL: String,
    expectedDeviceID: String?,
    expectedDeviceToken: String? = nil
) -> Bool {
    guard sessionIdentityMatches(session, expectedBaseURL: expectedBaseURL, expectedDeviceID: expectedDeviceID) else {
        return false
    }
    if let expectedDeviceToken {
        return session.deviceToken == expectedDeviceToken
    }
    return true
}

public protocol SessionStoreProtocol: Sendable {
    func save(_ session: PairedSession) throws
    func load() -> PairedSession?
    func clear() throws
    @discardableResult
    func saveIfMatching(_ updated: PairedSession, expectedBaseURL: String, expectedDeviceID: String?) throws -> Bool
    @discardableResult
    func clearIfMatching(baseURL: String, deviceID: String?) throws -> Bool
    @discardableResult
    func clearIfMatching(baseURL: String, deviceID: String?, expectedDeviceToken: String?) throws -> Bool
}

public extension SessionStoreProtocol {
    @discardableResult
    func saveIfMatching(
        _ updated: PairedSession,
        expectedBaseURL: String,
        expectedDeviceID: String?
    ) throws -> Bool {
        guard let existing = load(),
              sessionIdentityMatches(existing, expectedBaseURL: expectedBaseURL, expectedDeviceID: expectedDeviceID) else {
            return false
        }
        try save(updated)
        return true
    }

    @discardableResult
    func clearIfMatching(baseURL: String, deviceID: String?) throws -> Bool {
        try clearIfMatching(baseURL: baseURL, deviceID: deviceID, expectedDeviceToken: nil)
    }

    @discardableResult
    func clearIfMatching(baseURL: String, deviceID: String?, expectedDeviceToken: String?) throws -> Bool {
        guard let existing = load(),
              sessionCredentialsMatch(
                  existing,
                  expectedBaseURL: baseURL,
                  expectedDeviceID: deviceID,
                  expectedDeviceToken: expectedDeviceToken
              ) else {
            return false
        }
        try clear()
        return true
    }
}

public final class InMemorySessionStore: SessionStoreProtocol, @unchecked Sendable {
    private let lock = NSLock()
    private var current: PairedSession?

    public init(initial: PairedSession? = nil) {
        self.current = initial
    }

    public func save(_ session: PairedSession) throws {
        lock.lock()
        defer { lock.unlock() }
        current = session
    }

    public func load() -> PairedSession? {
        lock.lock()
        defer { lock.unlock() }
        return current
    }

    public func clear() throws {
        lock.lock()
        defer { lock.unlock() }
        current = nil
    }

    @discardableResult
    public func saveIfMatching(
        _ updated: PairedSession,
        expectedBaseURL: String,
        expectedDeviceID: String?
    ) throws -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let existing = current,
              sessionIdentityMatches(existing, expectedBaseURL: expectedBaseURL, expectedDeviceID: expectedDeviceID) else {
            return false
        }
        current = updated
        return true
    }

    @discardableResult
    public func clearIfMatching(baseURL: String, deviceID: String?) throws -> Bool {
        try clearIfMatching(baseURL: baseURL, deviceID: deviceID, expectedDeviceToken: nil)
    }

    @discardableResult
    public func clearIfMatching(baseURL: String, deviceID: String?, expectedDeviceToken: String?) throws -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let existing = current,
              sessionCredentialsMatch(
                  existing,
                  expectedBaseURL: baseURL,
                  expectedDeviceID: deviceID,
                  expectedDeviceToken: expectedDeviceToken
              ) else {
            return false
        }
        current = nil
        return true
    }
}

public enum KeychainAccessGroupPolicy: Sendable {
    public static let infoPlistKey = "TonaKeychainAccessGroup"

    /// Validates an explicit Apple Keychain access group string.
    /// Rejects nil, empty, whitespace-containing, unexpanded build-setting placeholders,
    /// leading dots, or values lacking a 10-character uppercase alphanumeric Apple
    /// AppIdentifierPrefix followed by a dot and non-empty group identifier so
    /// misconfigured Info.plist values never cause `errSecMissingEntitlement` (-34018).
    public static func resolved(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              !trimmed.contains("$("),
              !trimmed.hasPrefix("."),
              !trimmed.contains(where: \.isWhitespace),
              let dotIndex = trimmed.firstIndex(of: ".") else {
            return nil
        }
        let prefix = trimmed[..<dotIndex]
        let suffix = trimmed[trimmed.index(after: dotIndex)...]
        guard prefix.utf8.count == 10, !suffix.isEmpty, suffix.first != "." else {
            return nil
        }
        let validPrefix = prefix.utf8.allSatisfy { byte in
            (byte >= 0x41 && byte <= 0x5A) || (byte >= 0x30 && byte <= 0x39)
        }
        return validPrefix ? trimmed : nil
    }

    public static func resolved(from bundle: Bundle = .main) -> String? {
        let raw = bundle.object(forInfoDictionaryKey: infoPlistKey) as? String
        return resolved(raw)
    }
}

#if canImport(Security)
public enum KeychainStoreError: Error, LocalizedError, Sendable {
    case encodingFailed
    case osStatus(OSStatus)

    public var errorDescription: String? {
        let lang = L10n.systemDefault()
        switch self {
        case .encodingFailed:
            return L10n.t("error.keychain.encodingFailed", language: lang)
        case let .osStatus(code):
            return L10n.t("error.keychain.osStatus", language: lang, args: ["code": String(code)])
        }
    }
}

public final class KeychainSessionStore: SessionStoreProtocol, @unchecked Sendable {
    public static let defaultService = "com.tobiasnawa.tona.mobile.session"
    public static let defaultAccount = "paired-server"
    public static let infoPlistAccessGroupKey = KeychainAccessGroupPolicy.infoPlistKey

    private let lock = NSLock()
    private let service: String
    private let account: String
    private let accessGroup: String?

    public static func resolvedAccessGroup(_ raw: String?) -> String? {
        KeychainAccessGroupPolicy.resolved(raw)
    }

    public static func resolvedAccessGroup(from bundle: Bundle = .main) -> String? {
        KeychainAccessGroupPolicy.resolved(from: bundle)
    }

    public init(
        service: String = KeychainSessionStore.defaultService,
        account: String = KeychainSessionStore.defaultAccount,
        accessGroup: String? = nil
    ) {
        self.service = service
        self.account = account
        self.accessGroup = Self.resolvedAccessGroup(accessGroup)
    }

    public func save(_ session: PairedSession) throws {
        lock.lock()
        defer { lock.unlock() }
        try saveUnlocked(session)
    }

    public func load() -> PairedSession? {
        lock.lock()
        defer { lock.unlock() }
        return loadUnlocked()
    }

    public func clear() throws {
        lock.lock()
        defer { lock.unlock() }
        try clearUnlocked()
    }

    @discardableResult
    public func saveIfMatching(
        _ updated: PairedSession,
        expectedBaseURL: String,
        expectedDeviceID: String?
    ) throws -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let existing = loadUnlocked(),
              sessionIdentityMatches(existing, expectedBaseURL: expectedBaseURL, expectedDeviceID: expectedDeviceID) else {
            return false
        }
        try saveUnlocked(updated)
        return true
    }

    @discardableResult
    public func clearIfMatching(baseURL: String, deviceID: String?) throws -> Bool {
        try clearIfMatching(baseURL: baseURL, deviceID: deviceID, expectedDeviceToken: nil)
    }

    @discardableResult
    public func clearIfMatching(baseURL: String, deviceID: String?, expectedDeviceToken: String?) throws -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let existing = loadUnlocked(),
              sessionCredentialsMatch(
                  existing,
                  expectedBaseURL: baseURL,
                  expectedDeviceID: deviceID,
                  expectedDeviceToken: expectedDeviceToken
              ) else {
            return false
        }
        try clearUnlocked()
        return true
    }

    private func saveUnlocked(_ session: PairedSession) throws {
        guard let data = try? TonaJSONCoding.makeEncoder().encode(session) else {
            throw KeychainStoreError.encodingFailed
        }
        let query = baseQuery()
        let attributesToUpdate: [String: Any] = [
            kSecValueData as String: data,
            kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
        ]
        let updateStatus = SecItemUpdate(query as CFDictionary, attributesToUpdate as CFDictionary)
        if updateStatus == errSecSuccess {
            return
        }
        guard updateStatus == errSecItemNotFound else {
            throw KeychainStoreError.osStatus(updateStatus)
        }
        var addQuery = query
        addQuery[kSecValueData as String] = data
        addQuery[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        let addStatus = SecItemAdd(addQuery as CFDictionary, nil)
        if addStatus == errSecDuplicateItem {
            let retryStatus = SecItemUpdate(query as CFDictionary, attributesToUpdate as CFDictionary)
            guard retryStatus == errSecSuccess else {
                throw KeychainStoreError.osStatus(retryStatus)
            }
            return
        }
        guard addStatus == errSecSuccess else {
            throw KeychainStoreError.osStatus(addStatus)
        }
    }

    private func loadUnlocked() -> PairedSession? {
        var query = baseQuery()
        query[kSecReturnData as String] = kCFBooleanTrue
        query[kSecMatchLimit as String] = kSecMatchLimitOne

        var result: AnyObject?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        guard status == errSecSuccess, let data = result as? Data else {
            return nil
        }
        return try? TonaJSONCoding.makeDecoder().decode(PairedSession.self, from: data)
    }

    private func clearUnlocked() throws {
        let status = SecItemDelete(baseQuery() as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else {
            throw KeychainStoreError.osStatus(status)
        }
    }

    private func baseQuery() -> [String: Any] {
        var query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        if let accessGroup, !accessGroup.isEmpty {
            query[kSecAttrAccessGroup as String] = accessGroup
        }
        return query
    }
}
#endif
