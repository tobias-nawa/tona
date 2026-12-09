// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.security

import android.content.SharedPreferences
import androidx.biometric.BiometricManager
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.BiometricPolicy
import dev.tona.mobile.data.PairingUrl
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareUriValidator
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.net.InetSocketAddress

class AndroidSecurityAuditTest {

    // TONA-2026-12-A2-002: Reject file:// URIs, own-app authorities, and oversized share streams.
    @Test
    fun shareUriValidatorRejectsFileUrisOwnAuthorityAndOversizedStreams() {
        val ownPkg = "com.tobiasnawa.tona.mobile"
        assertFalse(ShareUriValidator.isAllowedUri("file", "", ownPkg))
        assertFalse(ShareUriValidator.isAllowedUri("file", null, ownPkg))
        assertFalse(ShareUriValidator.isAllowedUri("http", "example.com", ownPkg))
        assertFalse(ShareUriValidator.isAllowedUri("content", ownPkg, ownPkg))
        assertFalse(ShareUriValidator.isAllowedUri("content", "$ownPkg.fileprovider", ownPkg))
        assertFalse(ShareUriValidator.isAllowedUri("content", "", ownPkg))
        assertTrue(ShareUriValidator.isAllowedUri("content", "com.android.providers.downloads.documents", ownPkg))

        val okBytes = ShareUriValidator.readBoundedBytes(ByteArrayInputStream(ByteArray(1024)), maxBytes = 1024L)
        assertNotNull(okBytes)
        assertEquals(1024, okBytes!!.size)

        val oversized = ShareUriValidator.readBoundedBytes(ByteArrayInputStream(ByteArray(1025)), maxBytes = 1024L)
        assertNull("Oversized stream must return null instead of reading unbounded bytes", oversized)
    }

    // TONA-2026-12-A2-005: Strict IPv6 ULA/link-local parsing & refuse HTTP redirects (no cookie leak).
    @Test
    fun ipv6UlaCheckRejectsShortPrefixPublicAddresses() {
        assertFalse("fc::1 is 00fc::1 (public), not fc00::/7", PairingUrl.isPrivateLanHost("fc::1"))
        assertFalse("fd::1 is 00fd::1 (public), not fc00::/7", PairingUrl.isPrivateLanHost("fd::1"))
        assertFalse("fe8::1 is not fe80::/10", PairingUrl.isPrivateLanHost("fe8::1"))
        assertTrue(PairingUrl.isPrivateLanHost("fc00::1"))
        assertTrue(PairingUrl.isPrivateLanHost("fd12:3456:789a::1"))
        assertTrue(PairingUrl.isPrivateLanHost("fe80::1%wlan0"))
    }

    @Test
    fun clientRefusesHttpRedirectAndNeverForwardsCookie() = runTest {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/models") { ex ->
            ex.responseHeaders.add("Location", "http://example.com/steal")
            ex.sendResponseHeaders(302, -1)
            ex.close()
        }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_session=secret")
            val err = runCatching { client.listModels() }.exceptionOrNull()
            assertTrue("Expected redirect to throw TonaApiException, got $err", err is TonaApiException)
            assertEquals(302, (err as TonaApiException).code)
        } finally {
            server.stop(0)
        }
    }

    // TONA-2026-12-A2-006: Fail closed when EncryptedSharedPreferences / Keystore is unavailable.
    @Test
    fun sessionStoreNeverPersistsCookieToPlaintextPrefsOnKeystoreFailure() {
        val uiPrefs = InMemorySharedPreferences()
        val store = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = true)

        assertTrue(store.keystoreUnavailable)
        val persisted = store.saveSession(
            StoredSession("Workstation", "http://192.168.1.50:8667", "tona_session=topsecret", "LAN"),
        )
        assertFalse("saveSession must return false when Keystore is unavailable", persisted)
        assertEquals("tona_session=topsecret", store.loadSession()?.cookieHeader)
        assertTrue("Plaintext UI prefs must NEVER contain session_cookie", uiPrefs.all.isEmpty())

        // Simulating app restart with a fresh SessionStore instance: cookie is gone (in-memory only).
        val restarted = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = true)
        assertNull(restarted.loadSession())
    }

    // TONA-2026-12-A2-007: Biometric policy fails closed on hardware unavailability.
    @Test
    fun biometricPolicyOnlyAutoUnlocksWhenNotEnrolled() {
        assertTrue(BiometricPolicy.shouldAutoUnlock(BiometricManager.BIOMETRIC_ERROR_NONE_ENROLLED))
        assertFalse(BiometricPolicy.shouldAutoUnlock(BiometricManager.BIOMETRIC_ERROR_HW_UNAVAILABLE))
        assertFalse(BiometricPolicy.shouldAutoUnlock(BiometricManager.BIOMETRIC_ERROR_NO_HARDWARE))
        assertFalse(BiometricPolicy.shouldAutoUnlock(BiometricManager.BIOMETRIC_ERROR_SECURITY_UPDATE_REQUIRED))
        assertTrue(BiometricPolicy.canPrompt(BiometricManager.BIOMETRIC_SUCCESS))
        assertFalse(BiometricPolicy.canPrompt(BiometricManager.BIOMETRIC_ERROR_HW_UNAVAILABLE))
    }

    // TONA-2026-12-A2-009: Strict HttpUrl path-segment encoding prevents traversal and query injection.
    @Test
    fun clientStrictlyEncodesDynamicPathSegments() {
        val client = TonaClient("http://192.168.1.50:8667")
        val url = client.apiUrl("api", "chats", "../admin?x=1#frag", "messages")
        assertEquals("/api/chats/..%2Fadmin%3Fx=1%23frag/messages", url.encodedPath)
        assertEquals(listOf("api", "chats", "../admin?x=1#frag", "messages"), url.pathSegments)
        assertNull(url.encodedQuery)
        assertNull(url.fragment)
    }

    private class InMemorySharedPreferences : SharedPreferences {
        private val data = linkedMapOf<String, Any?>()

        override fun getAll(): MutableMap<String, *> = data.toMutableMap()

        override fun getString(key: String?, defValue: String?): String? = data[key] as? String ?: defValue

        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? = defValues

        override fun getInt(key: String?, defValue: Int): Int = data[key] as? Int ?: defValue

        override fun getLong(key: String?, defValue: Long): Long = data[key] as? Long ?: defValue

        override fun getFloat(key: String?, defValue: Float): Float = data[key] as? Float ?: defValue

        override fun getBoolean(key: String?, defValue: Boolean): Boolean = data[key] as? Boolean ?: defValue

        override fun contains(key: String?): Boolean = key in data

        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            private val pending = linkedMapOf<String, Any?>()
            private val removed = linkedSetOf<String>()

            override fun putString(key: String?, value: String?) = apply { if (key != null) pending[key] = value }

            override fun putStringSet(key: String?, values: MutableSet<String>?) = this

            override fun putInt(key: String?, value: Int) = apply { if (key != null) pending[key] = value }

            override fun putLong(key: String?, value: Long) = apply { if (key != null) pending[key] = value }

            override fun putFloat(key: String?, value: Float) = apply { if (key != null) pending[key] = value }

            override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) pending[key] = value }

            override fun remove(key: String?) = apply { if (key != null) removed.add(key) }

            override fun clear() = apply { data.clear() }

            override fun commit(): Boolean {
                apply()
                return true
            }

            override fun apply() {
                removed.forEach { data.remove(it) }
                data.putAll(pending)
            }
        }

        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit

        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
    }
}
