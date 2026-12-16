// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.app.Application
import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.R
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import javax.crypto.KeyGenerator

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class StaleSessionRevokeTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private val scopes = mutableListOf<CoroutineScope>()
    private val revoked = CopyOnWriteArrayList<StoredSession>()

    @After
    fun tearDown() = runBlocking {
        StaleSessionRevoker.revokeOverrideForTest = null
        TonaRemoteActions.pairingProbeClientForTest = null
        scopes.forEach { it.coroutineContext[Job]?.cancelAndJoin() }
        scopes.clear()
    }

    private fun session(base: String, id: String?, token: String? = "tok-$id") =
        StoredSession("Home", base, "", "LAN", deviceToken = token, deviceId = id)

    @Test
    fun needsRevokeCoversPairOverPairOtherServerAndTokenlessCases() {
        val old = session("http://192.168.1.5:8667", "dev-1")
        assertTrue("pair over pair on the same server", StaleSessionRevoker.needsRevoke(old, session(old.baseUrl, "dev-2")))
        assertTrue("other server", StaleSessionRevoker.needsRevoke(old, session("http://192.168.1.6:8667", "dev-1")))
        assertTrue("demo or clear", StaleSessionRevoker.needsRevoke(old, null))
        assertFalse("same credential", StaleSessionRevoker.needsRevoke(old, session("http://192.168.1.5:8667/", "dev-1")))
        assertFalse("nothing stored", StaleSessionRevoker.needsRevoke(null, session(old.baseUrl, "dev-2")))
        assertFalse("tokenless LAN session", StaleSessionRevoker.needsRevoke(session(old.baseUrl, null, null), null))
        assertTrue("legacy cookie session", StaleSessionRevoker.needsRevoke(StoredSession("H", old.baseUrl, "c=1", "LAN"), null))
    }

    private fun pairingConfig(url: String): TonaRemoteActions.PairingConfig {
        val info = (PairingUrl.parse(url, requireToken = false) as PairingParseResult.Valid).value
        return TonaRemoteActions.PairingConfig(info, null, "hint", "keystore", "failed") { n, h -> "$n $h" }
    }

    private fun engine() = SyncEngine(
        OfflineWorkspaceStore(tempFolder.newFolder("ws_${System.nanoTime()}")),
        StaticConnectivityObserver(false),
        ioDispatcher = Dispatchers.Unconfined,
    )

    private fun newStore(): SessionStore {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val sec = app.getSharedPreferences("stale_sec_${System.nanoTime()}", Context.MODE_PRIVATE)
        val ui = app.getSharedPreferences("stale_${System.nanoTime()}", Context.MODE_PRIVATE)
        val cipher = AesGcmSessionCipher.forTestKey(KeyGenerator.getInstance("AES").apply { init(256) }.generateKey())
        return SessionStore(sec, ui, cipher, keystoreUnavailable = false, ioDispatcher = Dispatchers.Unconfined)
    }

    @Test
    fun pairingOverAnExistingSessionRevokesTheOldTokenOnTheOldServer() = runBlocking {
        val deletes = CopyOnWriteArrayList<String>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/session") { ex ->
            val bytes = "{}".toByteArray()
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.createContext("/api/devices") { ex ->
            deletes += "${ex.requestMethod} ${ex.requestURI.path} ${ex.requestHeaders.getFirst("Authorization")}"
            ex.sendResponseHeaders(204, -1)
            ex.close()
        }
        server.start()
        try {
            val url = "http://127.0.0.1:${server.address.port}"
            TonaRemoteActions.pairingProbeClientForTest = { TonaClient(url) }
            val store = newStore()
            assertTrue(store.saveSession(session(url, "dev-old")))
            val client = TonaRemoteActions.completePairing(pairingConfig(url), store, engine(), MutableStateFlow(TonaUiState()))
            assertTrue(client != null)
            assertEquals(listOf("DELETE /api/devices/dev-old Bearer tok-dev-old"), deletes.toList())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun pairingToAnotherServerRevokesTheSessionOfTheFirstOne() = runBlocking {
        StaleSessionRevoker.revokeOverrideForTest = { revoked += it }
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/session") { ex ->
            ex.sendResponseHeaders(200, 2)
            ex.responseBody.use { it.write("{}".toByteArray()) }
        }
        server.start()
        try {
            val url = "http://127.0.0.1:${server.address.port}"
            TonaRemoteActions.pairingProbeClientForTest = { TonaClient(url) }
            val store = newStore()
            val old = session("http://192.168.1.50:8667", "dev-a")
            assertTrue(store.saveSession(old))
            TonaRemoteActions.completePairing(pairingConfig(url), store, engine(), MutableStateFlow(TonaUiState()))
            assertEquals(listOf(old), revoked.toList())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun enteringDemoModeRevokesTheStoredSessionAndClearsIt() {
        StaleSessionRevoker.revokeOverrideForTest = { revoked += it }
        val app = ApplicationProvider.getApplicationContext<Application>()
        val store = newStore()
        val old = session("http://192.168.1.50:8667", "dev-demo")
        assertTrue(store.saveSession(old))
        val engine = SyncEngine(OfflineWorkspaceStore(tempFolder.newFolder("ws_demo")), StaticConnectivityObserver(true))
        val state = MutableStateFlow(TonaUiState(isInitializing = false, showOnboarding = true))
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        scopes += scope
        val host = SessionHost(
            scope = scope, state = state, streamingText = MutableStateFlow(""), docPreview = MutableStateFlow(null),
            stringProvider = { app.getString(it) },
            pairedBannerOf = { n, h -> app.getString(R.string.paired_banner, n, h) },
        )
        val auth = AuthCoordinator(host, store, engine, false, { flowOf(emptyList()) })
        auth.enterOfflineDemo()
        val deadline = System.nanoTime() + 5_000_000_000L
        while (revoked.isEmpty() && System.nanoTime() < deadline) Thread.sleep(10L)
        assertEquals(listOf(old), revoked.toList())
        assertNull(store.loadSession())
    }

    @Test
    fun everyPathThatReplacesOrClearsTheStoredSessionGoesThroughTheRevokeHelper() {
        var dir: File? = File(System.getProperty("user.dir") ?: ".").canonicalFile
        while (dir != null && !File(dir, "app/src/main/java/dev/tona/mobile/data").isDirectory) dir = dir.parentFile
        val root = File(requireNotNull(dir) { "main sources not found" }, "app/src/main/java")
        val callPattern = Regex("""\.(saveSessionAsync|clearSessionAsync|saveSession|clearSession)\(""")
        // Files whose session writes are not user-initiated transitions: SessionStore itself, and wipes that
        // react to a server that already revoked the token.
        val exempt = setOf("SessionStore.kt", "ShareBatchUploader.kt")
        val offenders = root.walkTopDown().filter { it.extension == "kt" && it.name !in exempt }
            .filter { callPattern.containsMatchIn(it.readText()) }
            .filterNot { it.readText().contains("StaleSessionRevoker") || it.name == "TonaRemoteActions.kt" && it.readText().contains("revokeStale") }
            .map { it.name }.toList()
        assertTrue("Session overwrite or clear without StaleSessionRevoker in: $offenders", offenders.isEmpty())
    }
}
