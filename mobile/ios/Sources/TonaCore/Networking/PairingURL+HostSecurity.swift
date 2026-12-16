// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

extension PairingURLParser {
    /// Returns true only for loopback, private LAN, Tailscale CGNAT, or local mDNS (.local) hosts
    /// where cleartext HTTP is permitted. Public hosts require HTTPS.
    public static func isPrivateLANHost(_ rawHost: String) -> Bool {
        var cleaned = rawHost.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let wasBracketed = cleaned.hasPrefix("[") && cleaned.hasSuffix("]") && cleaned.count >= 2
        if wasBracketed {
            cleaned = String(cleaned.dropFirst().dropLast())
        }
        if let pct = cleaned.firstIndex(of: "%") {
            let addr = String(cleaned[..<pct])
            let zone = cleaned[cleaned.index(after: pct)...]
            // RFC 6874 zone identifiers apply only to IPv6 literals with unreserved zone characters.
            guard addr.contains(":"), isValidIPv6ZoneID(zone) else {
                return false
            }
            return addr == "::1" || isPrivateIPv6(addr)
        }
        if wasBracketed {
            return cleaned == "::1" || isPrivateIPv6(cleaned)
        }
        while cleaned.hasSuffix(".") {
            cleaned.removeLast()
        }
        guard !cleaned.isEmpty else { return false }
        if cleaned == "localhost" || cleaned == "::1" {
            return true
        }
        if !cleaned.hasPrefix(".") && !cleaned.contains(":") && hasLocalDomainSuffix(cleaned) {
            return true
        }
        if isPrivateIPv6(cleaned) {
            return true
        }
        return isPrivateIPv4(cleaned)
    }

    private static func isValidIPv6ZoneID(_ zone: Substring) -> Bool {
        guard !zone.isEmpty else { return false }
        return zone.unicodeScalars.allSatisfy { scalar in
            let v = scalar.value
            return (v >= 0x30 && v <= 0x39)
                || (v >= 0x41 && v <= 0x5A)
                || (v >= 0x61 && v <= 0x7A)
                || v == 0x2D
                || v == 0x2E
                || v == 0x5F
                || v == 0x7E
        }
    }

    /// Hostname suffixes accepted for cleartext HTTP. Each must be covered by the ATS config in both Info.plist files
    /// (`NSAllowsLocalNetworking` covers `.local` and unqualified names); a test parses the plists to keep them in step.
    internal static let cleartextHostSuffixes = [".local"]

    private static func hasLocalDomainSuffix(_ host: String) -> Bool {
        cleartextHostSuffixes.contains { host.hasSuffix($0) && host.count > $0.count }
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
