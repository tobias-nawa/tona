// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AesGcmSessionCipher
import dev.tona.mobile.data.MAX_ERROR_BODY_BYTES
import dev.tona.mobile.data.OfflineQueueOutcome
import dev.tona.mobile.data.PairingParseResult
import dev.tona.mobile.data.PairingUrl
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import javax.crypto.KeyGenerator

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1235HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @After
    fun tearDown() {
        TonaRemoteActions.pairingProbeClientForTest = null
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private fun newEncryptedStore(tag: String): Triple<SessionStore, android.content.SharedPreferences, AesGcmSessionCipher> {
        val sec = app().getSharedPreferences("${tag}_sec_${System.nanoTime()}", Context.MODE_PRIVATE)
        val ui = app().getSharedPreferences("${tag}_ui_${System.nanoTime()}", Context.MODE_PRIVATE)
        val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
        val cipher = AesGcmSessionCipher.forTestKey(key)
        val store = SessionStore(sec, ui, cipher, keystoreUnavailable = false, ioDispatcher = Dispatchers.Unconfined)
        return Triple(store, sec, cipher)
    }

    private fun send(ex: HttpExchange, code: Int, contentType: String?, body: String) {
        if (contentType != null) ex.responseHeaders.add("Content-Type", contentType)
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    private fun pairingConfig(rawUrl: String): TonaRemoteActions.PairingConfig {
        val info = (PairingUrl.parse(rawUrl, requireToken = false) as PairingParseResult.Valid).value
        return TonaRemoteActions.PairingConfig(
            info = info,
            displayName = null,
            qrHint = "Scan QR code to pair",
            keystoreNotice = "Keystore unavailable",
            connectionFailed = "Connection failed",
            pairedBannerOf = { n, h -> "$n $h" },
        )
    }

    @Test
    fun pairWithHostRejectsTokenlessPairingOnNonPrivateHttpsAndAllowsPrivateLan() = runBlocking {
        val mode = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/session") { ex ->
            if (mode.get() == 1) {
                ex.responseHeaders.add("Set-Cookie", "tona_app_8667=https-cookie; Path=/; HttpOnly")
            }
            send(ex, 200, "application/json", "{}")
        }
        server.start()
        try {
            val localUrl = "http://127.0.0.1:${server.address.port}"
            TonaRemoteActions.pairingProbeClientForTest = { TonaClient(localUrl) }
            val (store, secPrefs, cipher) = newEncryptedStore("a1235_pair")
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("ws_pair"), 0L),
                StaticConnectivityObserver(false),
                ioDispatcher = Dispatchers.Unconfined,
            )
            engine.upsertTodo("Keep unsynced item", "today", "Today", "General")

            for (publicUrl in listOf("https://tona.ts.net", "https://example.com")) {
                val cfg = pairingConfig(publicUrl)
                val pairErr = TonaRemoteActions.pairWithHost(cfg, store, MutableStateFlow(TonaUiState())).exceptionOrNull()
                assertTrue("Expected TonaApiException for $publicUrl, got $pairErr", pairErr is TonaApiException)
                assertEquals(401, (pairErr as TonaApiException).code)
                assertEquals(cfg.qrHint, pairErr.message)

                val state = MutableStateFlow(TonaUiState())
                val client = TonaRemoteActions.completePairing(cfg, store, engine, state)
                assertNull("Tokenless public HTTPS pairing must not succeed for $publicUrl", client)
                assertEquals(cfg.qrHint, state.value.errorMessage)
                assertNull("No session may be persisted for $publicUrl", store.loadSession())
                assertEquals(1, engine.visibleTodos().size)
            }

            // Public HTTPS with a real session cookie is still permitted.
            mode.set(1)
            val (_, cookieSession) = TonaRemoteActions.pairWithHost(
                pairingConfig("https://tona.ts.net"),
                store,
                MutableStateFlow(TonaUiState()),
            ).getOrThrow()
            assertFalse(cookieSession.tokenlessLan)
            assertEquals("tona_app_8667=https-cookie", cookieSession.cookieHeader)

            // Tokenless pairing remains allowed on private LAN hosts and survives cold start.
            mode.set(0)
            val (_, lanSession) = TonaRemoteActions.pairWithHost(
                pairingConfig("http://192.168.1.5:8080"),
                store,
                MutableStateFlow(TonaUiState()),
            ).getOrThrow()
            assertTrue(lanSession.tokenlessLan)
            assertTrue(store.saveSession(lanSession))
            val uiPrefs = app().getSharedPreferences("a1235_pair_reload_${System.nanoTime()}", Context.MODE_PRIVATE)
            val coldLoaded = SessionStore(secPrefs, uiPrefs, cipher, keystoreUnavailable = false).loadSession()
            assertNotNull("Tokenless LAN session must reload cleanly on cold start", coldLoaded)
            assertTrue(coldLoaded!!.tokenlessLan)

            // Direct probe without test hook against loopback succeeds as private LAN.
            TonaRemoteActions.pairingProbeClientForTest = null
            val (_, loopbackSession) = TonaRemoteActions.pairWithHost(
                pairingConfig(localUrl),
                store,
                MutableStateFlow(TonaUiState()),
            ).getOrThrow()
            assertTrue(loopbackSession.tokenlessLan)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun privateLanParityBetweenPairingUrlAndSessionStore() {
        val privateUrls = listOf(
            "http://192.168.1.5:8080",
            "https://192.168.1.5:8443",
            "http://10.0.0.5:8667",
            "http://172.16.4.8:8667",
            "http://100.64.0.5:8667",
            "http://127.0.0.1:8667",
            "http://localhost:8667",
            "https://tona.local",
            "https://box.lan",
            "https://nas.home.arpa",
            "http://[::1]:8667",
            "https://[fc00::1]:8443",
            "http://[fe80::1]:8667",
        )
        val publicUrls = listOf(
            "https://tona.ts.net",
            "https://example.com",
            "https://8.8.8.8",
            "https://172.32.0.1",
            "https://100.128.0.1",
            "https://[2001:db8::1]",
        )
        for (raw in privateUrls) {
            val parsed = (PairingUrl.parse(raw, requireToken = false) as PairingParseResult.Valid).value
            assertTrue("Expected PairingUrl private LAN for $raw", PairingUrl.isPrivateLanHost(parsed.host))
            assertTrue("Expected SessionStore private LAN for $raw", SessionStore.isPrivateLanBaseUrl(parsed.baseUrl))
        }
        for (raw in publicUrls) {
            val parsed = (PairingUrl.parse(raw, requireToken = false) as PairingParseResult.Valid).value
            assertFalse("Expected PairingUrl non-LAN for $raw", PairingUrl.isPrivateLanHost(parsed.host))
            assertFalse("Expected SessionStore non-LAN for $raw", SessionStore.isPrivateLanBaseUrl(parsed.baseUrl))
        }
    }

    @Test
    fun offlineShareMapOutcomeAndBatchPreserveQueuedCountOnPartialFailure() = runBlocking {
        val graph = TonaAppGraph.get(app())
        val session = StoredSession("Home", "http://127.0.0.1:8667", "tona_app_8667=ok", "LAN", "tok-1", "dev-1")
        graph.sessionStore.saveSession(session)
        graph.syncEngine.setOfflineOverride(true)

        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java).create().start().resume()
        try {
            val activity = controller.get()
            assertEquals(
                ShareBatchResult.Failed(uploadedCount = 1, code = 0, message = ""),
                activity.mapOfflineQueueOutcome(OfflineQueueOutcome.Queued(count = 1), expectedCount = 3),
            )
            assertEquals(
                ShareBatchResult.Failed(uploadedCount = 2, code = 0, message = "Disk full"),
                activity.mapOfflineQueueOutcome(OfflineQueueOutcome.Failed("Disk full", queuedCount = 2), expectedCount = 3),
            )
            assertEquals(
                ShareBatchResult.QueuedRemainder(uploadedCount = 0, queuedCount = 2),
                activity.mapOfflineQueueOutcome(OfflineQueueOutcome.Queued(count = 2), expectedCount = 2),
            )
            assertEquals(
                ShareBatchResult.Failed(uploadedCount = 0, code = 401, message = ""),
                activity.mapOfflineQueueOutcome(OfflineQueueOutcome.SessionMismatch, expectedCount = 2),
            )

            val f1 = tempFolder.newFile("a.pdf").apply { writeBytes(byteArrayOf(1, 2, 3)) }
            val f2 = File(tempFolder.root, "b.pdf") // Missing on first attempt to trigger partial offline failure.
            val f3 = tempFolder.newFile("c.pdf").apply { writeBytes(byteArrayOf(4, 5, 6)) }
            val items = listOf(
                PendingShareItem("a.pdf", "application/pdf", 3L, f1),
                PendingShareItem("b.pdf", "application/pdf", 3L, f2),
                PendingShareItem("c.pdf", "application/pdf", 3L, f3),
            )
            val spool = ShareSpoolViewModel()
            items.forEach { spool.trackFile(it.spooledFile) }
            spool.setExtractedItems(items)

            val firstResult = activity.uploadSharedBatchForTest(graph, session, items)
            assertTrue("Expected partial offline failure, got $firstResult", firstResult is ShareBatchResult.Failed)
            assertEquals(1, (firstResult as ShareBatchResult.Failed).uploadedCount)
            assertEquals(listOf("a.pdf"), graph.syncEngine.snapshot.value.pendingUploads.map { it.filename })

            val (remainder, _) = spool.pruneUploadedItems(firstResult.uploadedCount)
            assertEquals(listOf("b.pdf", "c.pdf"), remainder.map { it.filename })

            // Retry after fixing b.pdf must queue only the remaining items without duplicating a.pdf.
            f2.writeBytes(byteArrayOf(7, 8, 9))
            val retryResult = activity.uploadSharedBatchForTest(graph, session, remainder)
            assertEquals(ShareBatchResult.QueuedRemainder(uploadedCount = 0, queuedCount = 2), retryResult)
            assertEquals(
                listOf("a.pdf", "b.pdf", "c.pdf"),
                graph.syncEngine.snapshot.value.pendingUploads.map { it.filename }.sorted(),
            )
        } finally {
            controller.pause().stop().destroy()
        }
    }

    @Test
    fun sseNon2xxOversizedErrorBodyIsCappedAnd401RetryReplacesHeadersCleanly() = runBlocking {
        val (store, _, _) = newEncryptedStore("a1235_sse_retry")
        val releaseServer = CountDownLatch(1)
        val retryCookies = CopyOnWriteArrayList<String>()
        val retryAuths = CopyOnWriteArrayList<String>()
        val pool = Executors.newCachedThreadPool()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.executor = pool
        val baseUrl = "http://127.0.0.1:${server.address.port}"
        server.createContext("/api/chats/c-big/messages") { ex ->
            ex.responseHeaders.add("Content-Type", "text/plain")
            ex.sendResponseHeaders(502, 0L)
            val chunk = ByteArray(16_384) { 'x'.code.toByte() }
            runCatching {
                ex.responseBody.use { out ->
                    repeat((MAX_ERROR_BODY_BYTES / chunk.size) + 4) {
                        out.write(chunk)
                        out.flush()
                    }
                    releaseServer.await(5, TimeUnit.SECONDS)
                }
            }
        }
        server.createContext("/api/chats/c-retry/messages") { ex ->
            val cookie = ex.requestHeaders.getFirst("Cookie").orEmpty()
            val bearer = ex.requestHeaders.getFirst("Authorization").orEmpty()
            retryCookies += cookie
            retryAuths += bearer
            if (cookie.isEmpty() && bearer == "Bearer tok-fresh") {
                send(ex, 200, "text/event-stream", "event: delta\ndata: {\"text\":\"ok\"}\n\n")
            } else {
                store.saveSession(
                    StoredSession(
                        serverName = "Home",
                        baseUrl = baseUrl,
                        cookieHeader = "",
                        transport = "LAN",
                        deviceToken = "tok-fresh",
                        deviceId = "dev-1",
                    ),
                )
                send(ex, 401, "application/json", """{"error":"signed_out"}""")
            }
        }
        server.start()
        try {
            val errClient = TonaClient(baseUrl, cookieHeader = "tona_app_8667=ok")
            val err = withTimeout(4_000L) {
                runCatching { errClient.streamMessage("c-big", "hello") {} }.exceptionOrNull()
            }
            assertTrue("Expected TonaApiException on 502 SSE error, got $err", err is TonaApiException)
            assertEquals(502, (err as TonaApiException).code)

            store.saveSession(
                StoredSession(
                    serverName = "Home",
                    baseUrl = baseUrl,
                    cookieHeader = "tona_app_8667=stale",
                    transport = "LAN",
                    deviceToken = "tok-old",
                    deviceId = "dev-1",
                ),
            )
            val staleClient = TonaClient(
                baseUrl = baseUrl,
                cookieHeader = "tona_app_8667=stale",
                deviceToken = "tok-old",
                deviceId = "dev-1",
            ).also { it.sessionStore = store }

            val streamed = staleClient.streamMessage("c-retry", "hello") {}
            assertEquals("ok", streamed)
            assertEquals(listOf("tona_app_8667=stale", ""), retryCookies.toList())
            assertEquals(listOf("Bearer tok-old", "Bearer tok-fresh"), retryAuths.toList())
        } finally {
            releaseServer.countDown()
            server.stop(0)
            pool.shutdownNow()
        }
    }
}
