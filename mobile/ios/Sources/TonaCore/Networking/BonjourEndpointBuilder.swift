// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// Builds a validated `ServerEndpoint` from a resolved Bonjour SRV record (hostName, port, TXT).
public enum BonjourEndpointBuilder: Sendable {
    public static func makeEndpoint(
        name: String,
        domain: String,
        hostName: String?,
        port: Int,
        txtRecord: [String: String] = [:]
    ) -> ServerEndpoint? {
        guard port > 0 && port <= 65535 else { return nil }
        guard let rawHost = hostName?.trimmingCharacters(in: .whitespacesAndNewlines), !rawHost.isEmpty else {
            return nil
        }
        let cleanHost = rawHost.hasSuffix(".") ? String(rawHost.dropLast()) : rawHost
        guard !cleanHost.isEmpty else { return nil }

        let scheme = resolveScheme(from: txtRecord)
        var components = URLComponents()
        components.scheme = scheme
        components.host = cleanHost
        components.port = port
        guard let url = components.url else { return nil }

        let cleanDomain = domain.hasSuffix(".") ? String(domain.dropLast()) : domain
        let transport: ServerTransport = scheme == "https" ? .https : .lan
        return ServerEndpoint(
            id: "\(name)-\(cleanDomain)-\(cleanHost)-\(port)",
            name: name,
            baseURL: url,
            transport: transport
        )
    }

    public static func parseTXTRecord(_ raw: [String: Data]) -> [String: String] {
        var parsed: [String: String] = [:]
        for (key, value) in raw {
            if let text = String(data: value, encoding: .utf8) {
                parsed[key.lowercased()] = text
            }
        }
        return parsed
    }

    private static func resolveScheme(from txt: [String: String]) -> String {
        if let scheme = txt["scheme"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           scheme == "https" || scheme == "http" {
            return scheme
        }
        if let tls = txt["tls"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           tls == "1" || tls == "true" {
            return "https"
        }
        return "http"
    }
}
