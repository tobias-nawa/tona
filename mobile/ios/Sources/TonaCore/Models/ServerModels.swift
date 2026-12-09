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

    public init(
        serverName: String,
        baseURL: URL,
        cookieHeader: String,
        transport: ServerTransport,
        pairedAt: Date = Date()
    ) {
        self.serverName = serverName
        self.baseURL = baseURL
        self.cookieHeader = cookieHeader
        self.transport = transport
        self.pairedAt = pairedAt
    }
}

public struct DevicesInfo: Codable, Equatable, Sendable {
    public let lanEnabled: Bool
    public let https: Bool
    public let baseURL: String
    public let publicURL: String
    public let activeSessions: Int

    enum CodingKeys: String, CodingKey {
        case lanEnabled = "lan_enabled"
        case https
        case baseURL = "base_url"
        case publicURL = "public_url"
        case activeSessions = "active_sessions"
    }

    public init(
        lanEnabled: Bool,
        https: Bool,
        baseURL: String,
        publicURL: String = "",
        activeSessions: Int = 1
    ) {
        self.lanEnabled = lanEnabled
        self.https = https
        self.baseURL = baseURL
        self.publicURL = publicURL
        self.activeSessions = activeSessions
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
