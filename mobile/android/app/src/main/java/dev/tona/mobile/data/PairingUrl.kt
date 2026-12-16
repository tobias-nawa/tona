// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.annotation.StringRes
import dev.tona.mobile.R
import java.net.InetAddress
import java.net.URI
import java.util.Locale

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

enum class PairingError(@get:StringRes val messageResId: Int) {
    EMPTY_URL(R.string.error_pairing_empty_url),
    MALFORMED_URL(R.string.error_pairing_malformed_url),
    UNSUPPORTED_SCHEME(R.string.error_pairing_unsupported_scheme),
    MISSING_HOST(R.string.error_pairing_missing_host),
    PUBLIC_HTTP_BLOCKED(R.string.error_pairing_public_http_blocked),
    MISSING_TOKEN(R.string.error_pairing_missing_token),
    INVALID_TOKEN(R.string.error_pairing_invalid_token),
}

sealed interface PairingParseResult {
    data class Valid(val value: ParsedPairingUrl) : PairingParseResult

    data class Invalid(
        val error: PairingError,
        val reason: String = error.name,
    ) : PairingParseResult
}

object PairingUrl {
    private val HEX_TOKEN = Regex("^[0-9a-fA-F]{16,128}$")
    private val IPV4 = Regex("^(\\d{1,3})\\.(\\d{1,3})\\.(\\d{1,3})\\.(\\d{1,3})$")
    // RFC 4193 ULA (fc00::/7) and RFC 4291 link-local (fe80::/10) require a full 4-hex-digit first group.
    private val IPV6_ULA = Regex("^f[cd][0-9a-f]{2}:[0-9a-f:]+$")
    private val IPV6_LINK_LOCAL = Regex("^fe[89ab][0-9a-f]:[0-9a-f:]+$")
    // RFC 6874 unreserved characters allowed in an IPv6 scope zone identifier.
    private val IPV6_ZONE_ID = Regex("^[a-z0-9._~-]+$")

    fun parse(rawInput: String, requireToken: Boolean = false): PairingParseResult {
        val trimmed = rawInput.trim()
        if (trimmed.isEmpty()) {
            return PairingParseResult.Invalid(PairingError.EMPTY_URL)
        }
        val normalized = if ("://" in trimmed) trimmed else "http://$trimmed"
        val uri = try {
            URI(normalized)
        } catch (_: Exception) {
            return PairingParseResult.Invalid(PairingError.MALFORMED_URL)
        }
        val scheme = uri.scheme?.lowercase(Locale.ROOT) ?: ""
        if (scheme != "http" && scheme != "https") {
            return PairingParseResult.Invalid(PairingError.UNSUPPORTED_SCHEME)
        }
        val host = uri.host?.lowercase(Locale.ROOT)?.trimEnd('.')
            ?: return PairingParseResult.Invalid(PairingError.MISSING_HOST)
        val isHttps = scheme == "https"
        if (!isHttps && !isPrivateLanHost(host)) {
            return PairingParseResult.Invalid(PairingError.PUBLIC_HTTP_BLOCKED)
        }
        val port = normalizePort(scheme, uri.port)
        val token = extractToken(uri.rawFragment)
        if (requireToken && token == null) {
            return PairingParseResult.Invalid(PairingError.MISSING_TOKEN)
        }
        if (uri.rawFragment != null && uri.rawFragment.contains("token=") && token == null) {
            return PairingParseResult.Invalid(PairingError.INVALID_TOKEN)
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
        val trimmed = rawHost.trim().lowercase(Locale.US)
        val bracketed = trimmed.startsWith('[') && trimmed.endsWith(']')
        val unbracketed = if (bracketed) trimmed.substring(1, trimmed.length - 1) else trimmed
        if (unbracketed.isEmpty() || '[' in unbracketed || ']' in unbracketed) return false
        if (bracketed && ':' !in unbracketed) return false
        val percentIdx = unbracketed.indexOf('%')
        if (percentIdx >= 0) {
            val addr = stripValidIpv6Zone(unbracketed, percentIdx) ?: return false
            return isPrivateIpv6Literal(addr)
        }
        if (':' in unbracketed) {
            return isPrivateIpv6Literal(unbracketed)
        }
        val cleaned = unbracketed.trimEnd('.')
        if (cleaned == "localhost") return true
        if (cleaned.endsWith(".local") || cleaned.endsWith(".lan") || cleaned.endsWith(".home.arpa")) {
            return true
        }
        return isPrivateIpv4(cleaned)
    }

    private fun stripValidIpv6Zone(host: String, percentIdx: Int): String? {
        val addr = host.substring(0, percentIdx)
        if (':' !in addr) return null
        val rawZone = host.substring(percentIdx + 1)
        val zone = if (rawZone.startsWith("25")) rawZone.substring(2) else rawZone
        return if (IPV6_ZONE_ID.matches(zone)) addr else null
    }

    private fun isPrivateIpv6Literal(addr: String): Boolean =
        addr == "::1" || IPV6_ULA.matches(addr) || IPV6_LINK_LOCAL.matches(addr)

    fun isPrivateLanAddress(addr: InetAddress): Boolean {
        val bytes = addr.address
        return when (bytes.size) {
            4 -> isPrivateIpv4Bytes(bytes, 0)
            16 -> isPrivateIpv6Bytes(bytes)
            else -> false
        }
    }

    private fun isPrivateIpv4(host: String): Boolean {
        val match = IPV4.matchEntire(host) ?: return false
        val parts = match.groupValues.drop(1)
        if (parts.any { it.length > 1 && it.startsWith('0') }) return false
        val octets = parts.mapNotNull { it.toIntOrNull() }
        if (octets.size != 4 || octets.any { it !in 0..255 }) return false
        return isPrivateIpv4Octets(octets[0], octets[1], allowLinkLocal = false)
    }

    private fun isPrivateIpv4Bytes(bytes: ByteArray, offset: Int): Boolean {
        val a = bytes[offset].toInt() and 0xFF
        val b = bytes[offset + 1].toInt() and 0xFF
        return isPrivateIpv4Octets(a, b, allowLinkLocal = true)
    }

    private fun isPrivateIpv4Octets(a: Int, b: Int, allowLinkLocal: Boolean): Boolean =
        a == 10 ||
            a == 127 ||
            (a == 192 && b == 168) ||
            (a == 172 && b in 16..31) ||
            (a == 100 && b in 64..127) ||
            (allowLinkLocal && a == 169 && b == 254)

    private fun isPrivateIpv6Bytes(bytes: ByteArray): Boolean {
        val isIpv4Mapped = (0 until 10).all { bytes[it] == 0.toByte() } &&
            bytes[10] == 0xFF.toByte() &&
            bytes[11] == 0xFF.toByte()
        if (isIpv4Mapped) return isPrivateIpv4Bytes(bytes, 12)
        val isLoopback = (0 until 15).all { bytes[it] == 0.toByte() } && bytes[15] == 1.toByte()
        if (isLoopback) return true
        val first = bytes[0].toInt() and 0xFF
        val second = bytes[1].toInt() and 0xFF
        val isUla = (first and 0xFE) == 0xFC
        val isLinkLocal = first == 0xFE && (second and 0xC0) == 0x80
        return isUla || isLinkLocal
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
