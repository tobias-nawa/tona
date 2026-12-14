// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.content.SharedPreferences
import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import javax.crypto.KeyGenerator

class ApiCompatibilityTest {

    @Test
    fun sameVersionWithFullCapabilitiesIsCompatible() {
        val info = ServerInfo(
            apiVersion = 1,
            minClientApi = 1,
            capabilities = setOf("sync_v1", "device_tokens_v1", "backup_v1"),
            version = "0.9.5",
        )
        assertEquals(CompatibilityState.Compatible, ApiCompatibility.evaluateServerCompatibility(info))
    }

    @Test
    fun newerServerWithCompatibleMinClientApiIsForwardCompatible() {
        val info = ServerInfo(
            apiVersion = 3,
            minClientApi = 1,
            capabilities = setOf("sync_v1", "device_tokens_v1", "backup_v1", "future_v2"),
            version = "1.4.0",
        )
        assertEquals(CompatibilityState.Compatible, ApiCompatibility.evaluateServerCompatibility(info))
    }

    @Test
    fun legacyServerRequiresUpdateAndMissingCapabilitiesDegrade() {
        val legacyInfo = ServerInfo.fromJson(TonaJsonMappers.parseObject("""{"version":"0.8.0"}"""))
        val legacyState = ApiCompatibility.evaluateServerCompatibility(legacyInfo)
        assertEquals(
            CompatibilityState.ServerUpdateRequired(serverVersion = "0.8.0", serverApi = 0),
            legacyState,
        )

        val partialInfo = ServerInfo(
            apiVersion = 1,
            minClientApi = 1,
            capabilities = setOf(ApiCompatibility.CAP_DEVICE_TOKENS_V1),
            version = "0.9.1",
        )
        val partialState = ApiCompatibility.evaluateServerCompatibility(partialInfo)
        assertTrue(partialState is CompatibilityState.Degraded)
        assertEquals(
            setOf(ApiCompatibility.CAP_SYNC_V1),
            (partialState as CompatibilityState.Degraded).missingCapabilities,
        )
    }

    @Test
    fun serverRequiringNewerClientReturnsAppUpdateRequired() {
        val info = ServerInfo(
            apiVersion = 2,
            minClientApi = 2,
            capabilities = setOf("sync_v1", "device_tokens_v1"),
            version = "2.0.0",
        )
        val state = ApiCompatibility.evaluateServerCompatibility(info, clientApiVersion = 1)
        assertEquals(CompatibilityState.AppUpdateRequired(minClientApi = 2, serverVersion = "2.0.0"), state)
    }

    @Test
    fun clientRequiringNewerServerReturnsServerUpdateRequired() {
        val info = ServerInfo(
            apiVersion = 1,
            minClientApi = 1,
            capabilities = setOf("sync_v1", "device_tokens_v1"),
            version = "0.9.0",
        )
        val state = ApiCompatibility.evaluateServerCompatibility(
            info = info,
            clientApiVersion = 2,
            minServerApiVersion = 2,
        )
        assertEquals(CompatibilityState.ServerUpdateRequired(serverVersion = "0.9.0", serverApi = 1), state)
    }

    @Test
    fun sessionStorePersistsAndRestoresDeviceTokenAndIdInSecurePrefsOnly() {
        val securePrefs = MapSharedPreferences()
        val uiPrefs = MapSharedPreferences()
        val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
        val cipher = AesGcmSessionCipher.forTestKey(key)
        val store = SessionStore(securePrefs = securePrefs, uiPrefs = uiPrefs, cipher = cipher, keystoreUnavailable = false)

        val saved = store.saveSession(
            StoredSession(
                serverName = "Studio PC",
                baseUrl = "http://192.168.1.50:8667",
                cookieHeader = "",
                transport = "LAN",
                deviceToken = "tona_dev_abc123",
                deviceId = "dev-01",
            ),
        )
        assertTrue(saved)
        assertTrue("UI prefs must never hold device_token", uiPrefs.all.isEmpty())
        val rawStored = securePrefs.getString(SessionStore.KEY_SESSION_BLOB, null).orEmpty()
        assertTrue("Stored session must use versioned encrypted envelope", rawStored.startsWith("v1:"))
        assertFalse("Ciphertext must never expose plaintext device_token", rawStored.contains("tona_dev_abc123"))

        val reloaded = SessionStore(
            securePrefs = securePrefs,
            uiPrefs = uiPrefs,
            cipher = cipher,
            keystoreUnavailable = false,
        ).loadSession()
        assertEquals("tona_dev_abc123", reloaded?.deviceToken)
        assertEquals("dev-01", reloaded?.deviceId)
        assertEquals("Studio PC", reloaded?.serverName)
    }

    @Test
    fun pairingExchangePersistsDeviceTokenAndAutoReauthRecoversAfterServerRestart() = runTest {
        val modelsCalls = AtomicInteger(0)
        val authCalls = AtomicInteger(0)
        val sawBearerHeader = AtomicBoolean(false)
        val refreshed = AtomicBoolean(false)

        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/pair/exchange") { ex ->
            val body = ex.requestBody.readBytes().toString(Charsets.UTF_8)
            assertTrue(body.contains("\"platform\":\"android\""))
            val resp = """{"ok":true,"device_id":"dev-42","device_token":"tona_dev_secret42","device_name":"Pixel","platform":"android"}"""
            ex.responseHeaders.add("Set-Cookie", "tona_session=cookie_v1; Path=/; HttpOnly")
            ex.sendResponseHeaders(200, resp.length.toLong())
            ex.responseBody.use { it.write(resp.toByteArray()) }
        }
        server.createContext("/api/devices/info") { ex ->
            val resp = """{"api_version":1,"min_client_api":1,"capabilities":["sync_v1","device_tokens_v1","backup_v1"],"version":"0.9.5"}"""
            ex.sendResponseHeaders(200, resp.length.toLong())
            ex.responseBody.use { it.write(resp.toByteArray()) }
        }
        server.createContext("/api/models") { ex ->
            if (ex.requestHeaders.getFirst("Authorization") == "Bearer tona_dev_secret42") {
                sawBearerHeader.set(true)
            }
            if (modelsCalls.incrementAndGet() == 1) {
                // Simulate expired cookie after PC reboot -> 401 triggers silent /api/auth re-auth.
                ex.sendResponseHeaders(401, -1)
                ex.close()
                return@createContext
            }
            val resp = """{"models":[{"id":"ornith","name":"Ornith 1.5","state":"loaded"}]}"""
            ex.sendResponseHeaders(200, resp.length.toLong())
            ex.responseBody.use { it.write(resp.toByteArray()) }
        }
        server.createContext("/api/auth") { ex ->
            val body = ex.requestBody.readBytes().toString(Charsets.UTF_8)
            assertTrue(body.contains("tona_dev_secret42"))
            authCalls.incrementAndGet()
            val resp = """{"ok":true,"device_id":"dev-42","device_token":"tona_dev_secret42"}"""
            ex.responseHeaders.add("Set-Cookie", "tona_session=cookie_v2; Path=/; HttpOnly")
            ex.sendResponseHeaders(200, resp.length.toLong())
            ex.responseBody.use { it.write(resp.toByteArray()) }
        }
        server.start()
        try {
            val client = TonaClient(
                baseUrl = "http://127.0.0.1:${server.address.port}",
                onSessionRefreshed = { refreshed.set(true) },
            )
            val pair = client.exchangePairingToken("pair_hex_token_1234", deviceName = "Galaxy A16")
            assertEquals("tona_dev_secret42", pair.deviceToken)
            assertEquals("dev-42", pair.deviceId)
            assertEquals("tona_session=cookie_v1", pair.cookieHeader)

            val info = client.fetchServerInfo()
            assertEquals(CompatibilityState.Compatible, ApiCompatibility.evaluateServerCompatibility(info))

            val models = client.listModels()
            assertEquals(1, models.size)
            assertTrue("Expected Authorization: Bearer device_token header", sawBearerHeader.get())
            assertEquals(1, authCalls.get())
            assertEquals(2, modelsCalls.get())
            assertTrue(refreshed.get())
            assertEquals("tona_session=cookie_v2", client.currentCookie())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun revokedDeviceTokenClearsAuthAndInvokesRevokedCallback() = runTest {
        val revokedCalled = AtomicBoolean(false)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/models") { ex ->
            ex.sendResponseHeaders(401, -1)
            ex.close()
        }
        server.createContext("/api/auth") { ex ->
            val body = """{"error":"bad_token","message":"This device has been revoked."}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(401, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val client = TonaClient(
                baseUrl = "http://127.0.0.1:${server.address.port}",
                cookieHeader = "tona_session=old",
                deviceToken = "tona_dev_revoked",
                deviceId = "dev-99",
                onAuthRevoked = { revokedCalled.set(true) },
            )
            val err = runCatching { client.listModels() }.exceptionOrNull()
            assertTrue(err is TonaApiException)
            assertEquals(401, (err as TonaApiException).code)
            assertTrue(revokedCalled.get())
            assertNull(client.currentDeviceToken())
            assertEquals("", client.currentCookie())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun legacyServerWithoutPairExchangeFallsBackToApiSession() = runTest {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/pair/exchange") { ex ->
            ex.sendResponseHeaders(404, -1)
            ex.close()
        }
        server.createContext("/api/session") { ex ->
            ex.responseHeaders.add("Set-Cookie", "tona_session=legacy_cookie; Path=/; HttpOnly")
            val resp = """{"ok":true}"""
            ex.sendResponseHeaders(200, resp.length.toLong())
            ex.responseBody.use { it.write(resp.toByteArray()) }
        }
        server.createContext("/api/devices/info") { ex ->
            ex.sendResponseHeaders(404, -1)
            ex.close()
        }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val pair = client.exchangePairingToken("legacy_pair_token")
            assertEquals("tona_session=legacy_cookie", pair.cookieHeader)
            assertNull(pair.deviceToken)

            val compat = ApiCompatibility.evaluateServerCompatibility(client.fetchServerInfo())
            assertEquals(
                CompatibilityState.ServerUpdateRequired(serverVersion = "", serverApi = 0),
                compat,
            )
        } finally {
            server.stop(0)
        }
    }

    private class MapSharedPreferences : SharedPreferences {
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
