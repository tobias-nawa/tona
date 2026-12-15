// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

extension PairingURLParser {
    /// Returns true only for loopback, private LAN, Tailscale CGNAT, or local mDNS/LAN hosts
    /// where cleartext HTTP is permitted. Public hosts require HTTPS.
    public static func isPrivateLANHost(_ rawHost: String) -> Bool {
        var cleaned = rawHost.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if cleaned.hasPrefix("[") && cleaned.hasSuffix("]") && cleaned.count >= 2 {
            cleaned = String(cleaned.dropFirst().dropLast())
        }
        if let pct = cleaned.firstIndex(of: "%") {
            cleaned = String(cleaned[..<pct])
        }
        while cleaned.hasSuffix(".") {
            cleaned.removeLast()
        }
        guard !cleaned.isEmpty else { return false }
        if cleaned == "localhost" || cleaned == "::1" {
            return true
        }
        if !cleaned.hasPrefix(".") && hasLocalDomainSuffix(cleaned) {
            return true
        }
        if isPrivateIPv6(cleaned) {
            return true
        }
        return isPrivateIPv4(cleaned)
    }

    private static func hasLocalDomainSuffix(_ host: String) -> Bool {
        let suffixes = [".local", ".lan", ".home.arpa"]
        for suffix in suffixes where host.hasSuffix(suffix) && host.count > suffix.count {
            return true
        }
        return false
    }

    private static func isPrivateIPv6(_ host: String) -> Bool {
        guard let colon = host.firstIndex(of: ":") else { return false }
        let firstGroup = String(host[..<colon])
        let rest = host[host.index(after: colon)...]
        guard firstGroup.count == 4, !rest.isEmpty else { return false }
        let isHex: (Character) -> Bool = { ch in
            (ch >= "0" && ch <= "9") || (ch >= "a" && ch <= "f")
        }
        guard firstGroup.allSatisfy(isHex),
              rest.allSatisfy({ isHex($0) || $0 == ":" }) else {
            return false
        }
        // RFC 4193 ULA (fc00::/7) and RFC 4291 link-local (fe80::/10).
        if firstGroup.hasPrefix("fc") || firstGroup.hasPrefix("fd") {
            return true
        }
        if firstGroup.hasPrefix("fe") {
            let third = firstGroup[firstGroup.index(firstGroup.startIndex, offsetBy: 2)]
            return third == "8" || third == "9" || third == "a" || third == "b"
        }
        return false
    }

    private static func isPrivateIPv4(_ host: String) -> Bool {
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return false }
        var octets: [Int] = []
        octets.reserveCapacity(4)
        for part in parts {
            guard !part.isEmpty, part.count <= 3 else { return false }
            // Reject leading-zero octets (e.g. 010.8.8.8) that POSIX/BSD resolvers interpret as octal.
            guard part.count == 1 || !part.hasPrefix("0") else { return false }
            guard part.allSatisfy({ $0 >= "0" && $0 <= "9" }) else { return false }
            guard let value = Int(part), (0...255).contains(value) else { return false }
            octets.append(value)
        }
        let a = octets[0]
        let b = octets[1]
        return a == 10
            || a == 127
            || (a == 192 && b == 168)
            || (a == 172 && (16...31).contains(b))
            || (a == 100 && (64...127).contains(b))
    }
}
