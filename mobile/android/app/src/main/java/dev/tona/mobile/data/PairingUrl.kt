// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import java.net.URI

data class ParsedPairingUrl(
    val baseUrl: String,
    val host: String,
    val port: Int?,
    val isHttps: Boolean,
    val token: String?,
) {
    val hostLabel: String
        get() = if (port != null) "$host:$port" else host

    val transport: String
        get() = if (isHttps) "HTTPS" else "LAN"
}

sealed interface PairingParseResult {
    data class Valid(val value: ParsedPairingUrl) : PairingParseResult

    data class Invalid(val reason: String) : PairingParseResult
}

object PairingUrl {
    private val HEX_TOKEN = Regex("^[0-9a-fA-F]{16,128}$")
    private val IPV4 = Regex("^(\\d{1,3})\\.(\\d{1,3})\\.(\\d{1,3})\\.(\\d{1,3})$")
    // RFC 4193 ULA (fc00::/7) and RFC 4291 link-local (fe80::/10) require a full 4-hex-digit first group.
    private val IPV6_ULA = Regex("^f[cd][0-9a-f]{2}:[0-9a-f:]+$")
    private val IPV6_LINK_LOCAL = Regex("^fe[89ab][0-9a-f]:[0-9a-f:]+$")

    fun parse(rawInput: String, requireToken: Boolean = false): PairingParseResult {
        val trimmed = rawInput.trim()
        if (trimmed.isEmpty()) {
            return PairingParseResult.Invalid("Server URL is empty.")
        }
        val normalized = if ("://" in trimmed) trimmed else "http://$trimmed"
        val uri = try {
            URI(normalized)
        } catch (_: Exception) {
            return PairingParseResult.Invalid("Malformed server URL.")
        }
        val scheme = uri.scheme?.lowercase() ?: ""
        if (scheme != "http" && scheme != "https") {
            return PairingParseResult.Invalid("Only http and https URLs are supported.")
        }
        val host = uri.host?.lowercase()?.trimEnd('.')
            ?: return PairingParseResult.Invalid("Server host is missing.")
        val isHttps = scheme == "https"
        if (!isHttps && !isPrivateLanHost(host)) {
            return PairingParseResult.Invalid(
                "Cleartext HTTP is only allowed on private LAN addresses. Use HTTPS for public hosts.",
            )
        }
        val port = normalizePort(scheme, uri.port)
        val token = extractToken(uri.rawFragment)
        if (requireToken && token == null) {
            return PairingParseResult.Invalid("QR code is missing a valid pairing token.")
        }
        if (uri.rawFragment != null && uri.rawFragment.contains("token=") && token == null) {
            return PairingParseResult.Invalid("Pairing token format is invalid.")
        }
        val portPart = if (port != null) ":$port" else ""
        val baseUrl = "$scheme://$host$portPart"
        return PairingParseResult.Valid(
            ParsedPairingUrl(
                baseUrl = baseUrl,
                host = host,
                port = port,
                isHttps = isHttps,
                token = token,
            ),
        )
    }

    fun isPrivateLanHost(rawHost: String): Boolean {
        val cleaned = rawHost.trim().lowercase().trim('[', ']').substringBefore('%').trimEnd('.')
        if (cleaned == "localhost" || cleaned == "::1") return true
        if (cleaned.endsWith(".local") || cleaned.endsWith(".lan") || cleaned.endsWith(".home.arpa")) {
            return true
        }
        if (IPV6_ULA.matches(cleaned) || IPV6_LINK_LOCAL.matches(cleaned)) {
            return true
        }
        return isPrivateIpv4(cleaned)
    }

    private fun isPrivateIpv4(host: String): Boolean {
        val match = IPV4.matchEntire(host) ?: return false
        val octets = match.groupValues.drop(1).mapNotNull { it.toIntOrNull() }
        if (octets.size != 4 || octets.any { it !in 0..255 }) return false
        val a = octets[0]
        val b = octets[1]
        return a == 10 ||
            a == 127 ||
            (a == 192 && b == 168) ||
            (a == 172 && b in 16..31) ||
            (a == 100 && b in 64..127)
    }

    private fun normalizePort(scheme: String, rawPort: Int): Int? {
        if (rawPort !in 1..65535) return null
        val isDefault = (scheme == "http" && rawPort == 80) || (scheme == "https" && rawPort == 443)
        return if (isDefault) null else rawPort
    }

    private fun extractToken(rawFragment: String?): String? {
        if (rawFragment.isNullOrBlank()) return null
        for (part in rawFragment.split('&')) {
            val eq = part.indexOf('=')
            if (eq <= 0) continue
            val key = part.substring(0, eq).trim()
            val value = part.substring(eq + 1).trim()
            if (key == "token" && HEX_TOKEN.matches(value)) {
                return value
            }
        }
        return null
    }
}
