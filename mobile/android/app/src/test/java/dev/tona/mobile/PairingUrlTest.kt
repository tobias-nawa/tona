// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import dev.tona.mobile.data.PairingParseResult
import dev.tona.mobile.data.PairingUrl
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PairingUrlTest {
    private val sampleToken = "a1b2".repeat(8)

    @Test
    fun parsesLanPairingUrlWithHexToken() {
        val raw = "http://192.168.1.50:8667/#token=$sampleToken"
        val res = PairingUrl.parse(raw, requireToken = true)
        assertTrue(res is PairingParseResult.Valid)
        val parsed = (res as PairingParseResult.Valid).value
        assertEquals("http://192.168.1.50:8667", parsed.baseUrl)
        assertEquals("192.168.1.50", parsed.host)
        assertEquals(8667, parsed.port)
        assertFalse(parsed.isHttps)
        assertEquals("LAN", parsed.transport)
        assertEquals(sampleToken, parsed.token)
    }

    @Test
    fun parsesPublicHttpsPairingUrl() {
        val raw = "https://tona.ts.net/#token=$sampleToken"
        val res = PairingUrl.parse(raw, requireToken = true)
        assertTrue(res is PairingParseResult.Valid)
        val parsed = (res as PairingParseResult.Valid).value
        assertEquals("https://tona.ts.net", parsed.baseUrl)
        assertTrue(parsed.isHttps)
        assertEquals("HTTPS", parsed.transport)
        assertNull(parsed.port)
    }

    @Test
    fun rejectsCleartextHttpForPublicHost() {
        val res = PairingUrl.parse("http://example.com:8667/#token=$sampleToken")
        assertTrue(res is PairingParseResult.Invalid)
    }

    @Test
    fun rejectsMissingTokenWhenRequired() {
        val res = PairingUrl.parse("http://192.168.1.50:8667/", requireToken = true)
        assertTrue(res is PairingParseResult.Invalid)
    }

    @Test
    fun rejectsMalformedTokenFormat() {
        val res = PairingUrl.parse("http://192.168.1.50:8667/#token=not-hex!")
        assertTrue(res is PairingParseResult.Invalid)
    }

    @Test
    fun recognizesPrivateLanRangesAndLoopback() {
        assertTrue(PairingUrl.isPrivateLanHost("192.168.178.42"))
        assertTrue(PairingUrl.isPrivateLanHost("10.0.0.5"))
        assertTrue(PairingUrl.isPrivateLanHost("172.16.4.8"))
        assertTrue(PairingUrl.isPrivateLanHost("127.0.0.1"))
        assertTrue(PairingUrl.isPrivateLanHost("localhost"))
        assertTrue(PairingUrl.isPrivateLanHost("workstation.local"))
        assertFalse(PairingUrl.isPrivateLanHost("172.32.0.1"))
        assertFalse(PairingUrl.isPrivateLanHost("8.8.8.8"))
        assertFalse(PairingUrl.isPrivateLanHost("example.com"))
    }
}
