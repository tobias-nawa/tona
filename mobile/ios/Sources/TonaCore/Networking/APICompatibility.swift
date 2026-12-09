// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Structured version and capability metadata advertised by `GET /api/devices/info`.
public struct ServerCompatibilityInfo: Codable, Equatable, Sendable {
    public let apiVersion: Int
    public let minClientAPI: Int
    public let capabilities: Set<String>
    public let serverVersion: String?

    enum CodingKeys: String, CodingKey {
        case apiVersion = "api_version"
        case minClientAPI = "min_client_api"
        case capabilities
        case serverVersion = "version"
    }

    public init(
        apiVersion: Int = 0,
        minClientAPI: Int = 0,
        capabilities: Set<String> = [],
        serverVersion: String? = nil
    ) {
        self.apiVersion = apiVersion
        self.minClientAPI = minClientAPI
        self.capabilities = capabilities
        self.serverVersion = serverVersion
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.apiVersion = try container.decodeIfPresent(Int.self, forKey: .apiVersion) ?? 0
        self.minClientAPI = try container.decodeIfPresent(Int.self, forKey: .minClientAPI) ?? 0
        let capList = try container.decodeIfPresent([String].self, forKey: .capabilities) ?? []
        self.capabilities = Set(capList)
        self.serverVersion = try container.decodeIfPresent(String.self, forKey: .serverVersion)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(apiVersion, forKey: .apiVersion)
        try container.encode(minClientAPI, forKey: .minClientAPI)
        try container.encode(Array(capabilities).sorted(), forKey: .capabilities)
        try container.encodeIfPresent(serverVersion, forKey: .serverVersion)
    }
}

/// Outcome of comparing this mobile app's API contract against a connected `tona-app` host.
public enum CompatibilityStatus: Equatable, Sendable {
    case compatible
    case degraded(missingCapabilities: Set<String>)
    case serverUpdateRequired(serverVersion: String?, serverAPI: Int)
    case appUpdateRequired(minClientAPI: Int)
}

/// Evaluates forward/backward compatibility and capability degradation between iOS and `tona-app`.
public enum APICompatibility: Sendable {
    public static let clientAPIVersion = 1
    public static let minServerAPIVersion = 1
    public static let expectedCapabilities: Set<String> = [
        "sync_v1",
        "device_tokens_v1",
    ]

    public static func evaluateCompatibility(
        server: ServerCompatibilityInfo,
        clientVersion: Int = APICompatibility.clientAPIVersion,
        minServerVersion: Int = APICompatibility.minServerAPIVersion,
        expectedCapabilities: Set<String> = APICompatibility.expectedCapabilities
    ) -> CompatibilityStatus {
        if server.minClientAPI > clientVersion {
            return .appUpdateRequired(minClientAPI: server.minClientAPI)
        }
        if server.apiVersion < minServerVersion {
            return .serverUpdateRequired(serverVersion: server.serverVersion, serverAPI: server.apiVersion)
        }
        let missing = expectedCapabilities.subtracting(server.capabilities)
        if !missing.isEmpty {
            return .degraded(missingCapabilities: missing)
        }
        return .compatible
    }
}
