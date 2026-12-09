// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum AppLanguage: String, Codable, CaseIterable, Sendable, Identifiable {
    case en
    case de

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .en: return "English"
        case .de: return "Deutsch"
        }
    }
}

public enum AppAppearance: String, Codable, CaseIterable, Sendable, Identifiable {
    case system
    case light
    case dark

    public var id: String { rawValue }
}

public enum ServerTransport: String, Codable, Sendable {
    case lan = "LAN"
    case https = "HTTPS"
    case demo = "DEMO"
}

public struct ServerEndpoint: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let name: String
    public let baseURL: URL
    public let transport: ServerTransport

    public init(id: String? = nil, name: String, baseURL: URL, transport: ServerTransport) {
        self.id = id ?? baseURL.absoluteString
        self.name = name
        self.baseURL = baseURL
        self.transport = transport
    }

    public var hostDisplay: String {
        guard let host = baseURL.host else { return baseURL.absoluteString }
        if let port = baseURL.port, port != 80, port != 443 {
            return "\(host):\(port)"
        }
        return host
    }
}

public struct PairedSession: Codable, Equatable, Sendable {
    public let serverName: String
    public let baseURL: URL
    public let cookieHeader: String
    public let transport: ServerTransport
    public let pairedAt: Date
    public let deviceToken: String?
    public let deviceID: String?
    public let deviceName: String?

    public init(
        serverName: String,
        baseURL: URL,
        cookieHeader: String,
        transport: ServerTransport,
        pairedAt: Date = Date(),
        deviceToken: String? = nil,
        deviceID: String? = nil,
        deviceName: String? = nil
    ) {
        self.serverName = serverName
        self.baseURL = baseURL
        self.cookieHeader = cookieHeader
        self.transport = transport
        self.pairedAt = pairedAt
        self.deviceToken = deviceToken
        self.deviceID = deviceID
        self.deviceName = deviceName
    }

    public func updatingCredentials(
        cookieHeader: String? = nil,
        deviceToken: String? = nil,
        deviceID: String? = nil
    ) -> PairedSession {
        PairedSession(
            serverName: serverName,
            baseURL: baseURL,
            cookieHeader: cookieHeader ?? self.cookieHeader,
            transport: transport,
            pairedAt: pairedAt,
            deviceToken: deviceToken ?? self.deviceToken,
            deviceID: deviceID ?? self.deviceID,
            deviceName: deviceName
        )
    }
}

public struct DevicesInfo: Codable, Equatable, Sendable {
    public let lanEnabled: Bool
    public let https: Bool
    public let baseURL: String
    public let publicURL: String
    public let activeSessions: Int
    public let apiVersion: Int
    public let minClientAPI: Int
    public let capabilities: [String]
    public let version: String?

    enum CodingKeys: String, CodingKey {
        case lanEnabled = "lan_enabled"
        case https
        case baseURL = "base_url"
        case publicURL = "public_url"
        case activeSessions = "active_sessions"
        case apiVersion = "api_version"
        case minClientAPI = "min_client_api"
        case capabilities
        case version
    }

    public init(
        lanEnabled: Bool,
        https: Bool,
        baseURL: String,
        publicURL: String = "",
        activeSessions: Int = 1,
        apiVersion: Int = 0,
        minClientAPI: Int = 0,
        capabilities: [String] = [],
        version: String? = nil
    ) {
        self.lanEnabled = lanEnabled
        self.https = https
        self.baseURL = baseURL
        self.publicURL = publicURL
        self.activeSessions = activeSessions
        self.apiVersion = apiVersion
        self.minClientAPI = minClientAPI
        self.capabilities = capabilities
        self.version = version
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.lanEnabled = try container.decodeIfPresent(Bool.self, forKey: .lanEnabled) ?? false
        self.https = try container.decodeIfPresent(Bool.self, forKey: .https) ?? false
        self.baseURL = try container.decodeIfPresent(String.self, forKey: .baseURL) ?? ""
        self.publicURL = try container.decodeIfPresent(String.self, forKey: .publicURL) ?? ""
        self.activeSessions = try container.decodeIfPresent(Int.self, forKey: .activeSessions) ?? 0
        self.apiVersion = try container.decodeIfPresent(Int.self, forKey: .apiVersion) ?? 0
        self.minClientAPI = try container.decodeIfPresent(Int.self, forKey: .minClientAPI) ?? 0
        self.capabilities = try container.decodeIfPresent([String].self, forKey: .capabilities) ?? []
        self.version = try container.decodeIfPresent(String.self, forKey: .version)
    }

    public var compatibilityInfo: ServerCompatibilityInfo {
        ServerCompatibilityInfo(
            apiVersion: apiVersion,
            minClientAPI: minClientAPI,
            capabilities: Set(capabilities),
            serverVersion: version
        )
    }
}

public struct ModelInfo: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let name: String
    public let state: String

    public init(id: String, name: String, state: String = "installed") {
        self.id = id
        self.name = name
        self.state = state
    }

    public var isLoaded: Bool {
        state == "loaded"
    }
}
