// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(Security)
import Security
#endif

public protocol SessionStoreProtocol: Sendable {
    func save(_ session: PairedSession) throws
    func load() -> PairedSession?
    func clear() throws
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

public final class KeychainSessionStore: SessionStoreProtocol, Sendable {
    public static let defaultService = "com.tobiasnawa.tona.mobile.session"
    public static let defaultAccount = "paired-server"
    public static let infoPlistAccessGroupKey = "TonaKeychainAccessGroup"

    private let service: String
    private let account: String
    private let accessGroup: String?

    public static func resolvedAccessGroup(from bundle: Bundle = .main) -> String? {
        guard let raw = bundle.object(forInfoDictionaryKey: infoPlistAccessGroupKey) as? String else {
            return nil
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("$(") else {
            return nil
        }
        return trimmed
    }

    public init(
        service: String = KeychainSessionStore.defaultService,
        account: String = KeychainSessionStore.defaultAccount,
        accessGroup: String? = nil
    ) {
        self.service = service
        self.account = account
        self.accessGroup = accessGroup
    }

    public func save(_ session: PairedSession) throws {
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

    public func load() -> PairedSession? {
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

    public func clear() throws {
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
