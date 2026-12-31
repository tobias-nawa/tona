// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import android.content.res.Configuration
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.CanvasWidget
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.SseDeltaAccumulator
import dev.tona.mobile.data.SseEvent
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.net.InetSocketAddress
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1007HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @After
    fun tearDown() {
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    private fun localizedContext(locale: Locale): Context {
        val base = ApplicationProvider.getApplicationContext<Application>()
        val cfg = Configuration(base.resources.configuration)
        cfg.setLocale(locale)
        return base.createConfigurationContext(cfg)
    }

    private fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadlineNs = System.nanoTime() + timeoutMs * 1_000_000L
        while (System.nanoTime() < deadlineNs) {
            if (predicate()) return
            Thread.sleep(20L)
        }
        assertTrue("Condition timed out after ${timeoutMs}ms", predicate())
    }

    @Test
    fun signOutWipesLocalCredentialsAndWorkspaceImmediatelyWhenServerHangs() {
        val releaseServer = CountDownLatch(1)
        val deviceDeleteReceived = CountDownLatch(1)
        val revokeAllReceived = CountDownLatch(1)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val pool = Executors.newCachedThreadPool()
        server.executor = pool
        server.createContext("/api/devices/dev-hang") { ex ->
            deviceDeleteReceived.countDown()
            releaseServer.await(20, TimeUnit.SECONDS)
            runCatching {
                ex.sendResponseHeaders(204, -1)
                ex.close()
            }
        }
        server.createContext("/api/sessions/revoke-all") { ex ->
            revokeAllReceived.countDown()
            releaseServer.await(20, TimeUnit.SECONDS)
            runCatching {
                val body = """{"revoked":1}""".toByteArray(Charsets.UTF_8)
                ex.responseHeaders.add("Content-Type", "application/json")
                ex.sendResponseHeaders(200, body.size.toLong())
                ex.responseBody.use { it.write(body) }
            }
        }
        server.start()

        val app = ApplicationProvider.getApplicationContext<Application>()
        val securePrefs = app.getSharedPreferences("audit1007_sec_${System.nanoTime()}", Context.MODE_PRIVATE)
        val uiPrefs = app.getSharedPreferences("audit1007_ui_${System.nanoTime()}", Context.MODE_PRIVATE)
        val store = SessionStore(securePrefs = securePrefs, uiPrefs = uiPrefs, keystoreUnavailable = false)
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("ws_signout_1007"), coalesceDelayMs = 0L)
        val syncEngine = SyncEngine(wsStore, StaticConnectivityObserver(true))
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val state = MutableStateFlow(TonaUiState(showOnboarding = false))
        val host = SessionHost(
            scope = scope,
            state = state,
            streamingText = MutableStateFlow(""),
            docPreview = MutableStateFlow(null),
            stringProvider = app::getString,
            pairedBannerOf = { n, h -> "$n $h" },
        )
        val auth = AuthCoordinator(
            host = host,
            store = store,
            syncEngine = syncEngine,
            enableNsdDiscovery = false,
            discoverServers = { emptyFlow() },
        )

        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            store.saveSession(
                StoredSession(
                    serverName = "Home",
                    baseUrl = baseUrl,
                    cookieHeader = "tona_app_8667=secret",
                    transport = "LAN",
                    deviceToken = "tok-1007",
                    deviceId = "dev-hang",
                ),
            )
            runBlocking { syncEngine.upsertTodo("Private task", "today", "Today", "General") }
            assertNotNull(store.loadSession())
            assertTrue(syncEngine.snapshot.value.todos.isNotEmpty())

            val hangingClient = TonaClient(
                baseUrl = baseUrl,
                cookieHeader = "tona_app_8667=secret",
                deviceToken = "tok-1007",
                deviceId = "dev-hang",
            )
            auth.attachClientForTest(hangingClient)

            val startedNs = System.nanoTime()
            auth.signOut(revokeAll = false)

            // Local credentials, workspace, and UI must clear immediately while server is still hung.
            waitUntil(timeoutMs = 5_000L) {
                state.value.showOnboarding &&
                    store.loadSession() == null &&
                    syncEngine.snapshot.value.todos.isEmpty() &&
                    host.client == null
            }
            val elapsedLocalMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startedNs)
            assertTrue("Local wipe took ${elapsedLocalMs}ms; must not block on network", elapsedLocalMs < 5_000L)
            assertTrue(
                "Best-effort DELETE /api/devices/{id} must still be dispatched in background",
                deviceDeleteReceived.await(5, TimeUnit.SECONDS),
            )

            // Verify revokeRemoteBestEffort bounds hanging revokeAllSessions calls tightly.
            val revokeClient = TonaClient(
                baseUrl = baseUrl,
                cookieHeader = "tona_app_8667=secret",
                deviceToken = "tok-1007",
                deviceId = "dev-hang",
            )
            val revokeStartNs = System.nanoTime()
            runBlocking { TonaRemoteActions.revokeRemoteBestEffort(revokeClient, revokeAll = true, timeoutMs = 1_000L) }
            val revokeElapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - revokeStartNs)
            assertTrue("Bounded revocation took ${revokeElapsedMs}ms", revokeElapsedMs < 5_000L)
            assertTrue("POST /api/sessions/revoke-all should have been sent", revokeAllReceived.await(5, TimeUnit.SECONDS))
        } finally {
            releaseServer.countDown()
            runBlocking { scope.coroutineContext[Job]?.cancelAndJoin() }
            server.stop(0)
            pool.shutdownNow()
        }
    }

    @Test
    fun localizedStringsInSseClientRemoteActionsAndJsonMappersResolveInENAndDE() {
        val en = localizedContext(Locale.ENGLISH)
        val de = localizedContext(Locale.GERMAN)

        // 1. SseDeltaAccumulator fallback error message.
        val sseErrEN = runCatching {
            SseDeltaAccumulator(onDelta = {}, stringProvider = en::getString)
                .accept(SseEvent("error", "{}"))
        }.exceptionOrNull() as? TonaApiException
        val sseErrDE = runCatching {
            SseDeltaAccumulator(onDelta = {}, stringProvider = de::getString)
                .accept(SseEvent("error", "{}"))
        }.exceptionOrNull() as? TonaApiException
        assertEquals("Stream interrupted.", sseErrEN?.message)
        assertEquals("Stream unterbrochen.", sseErrDE?.message)

        // 2. TonaJsonMappers defaults in EN, DE, and no-context fallback.
        val chatJson = TonaJsonMappers.parseObject("""{"chats":[{"id":"c1","title":""}]}""")
        assertEquals("Untitled chat", TonaJsonMappers.parseChatList(chatJson).first().title)
        assertEquals("Untitled chat", TonaJsonMappers.parseChatList(chatJson, en::getString).first().title)
        assertEquals("Unbenannter Chat", TonaJsonMappers.parseChatList(chatJson, de::getString).first().title)

        val detailJson = TonaJsonMappers.parseObject("""{"id":"c1","title":"","messages":[]}""")
        assertEquals("Unbenannter Chat", TonaJsonMappers.parseChatDetail(detailJson, de::getString).title)

        val widgetJson = TonaJsonMappers.parseObject(
            """{"widgets":[{"id":"w1","type":"keypoints","title":"","content":{"points":["Unlabeled bullet"]}}]}""",
        )
        val widgetDefault = TonaJsonMappers.parseCanvasWidgets(widgetJson).first() as CanvasWidget.KeyPoints
        val widgetEN = TonaJsonMappers.parseCanvasWidgets(widgetJson, en::getString).first() as CanvasWidget.KeyPoints
        val widgetDE = TonaJsonMappers.parseCanvasWidgets(widgetJson, de::getString).first() as CanvasWidget.KeyPoints
        assertEquals("Widget", widgetDefault.title)
        assertEquals("Item 1", widgetDefault.rows.first().label)
        assertEquals("Item 1", widgetEN.rows.first().label)
        assertEquals("Punkt 1", widgetDE.rows.first().label)

        // 3. TonaClient 404 transcription error and 503 session refresh error in DE.
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/audio/transcriptions") { ex ->
            ex.sendResponseHeaders(404, -1)
            ex.close()
        }
        server.createContext("/api/audio/transcribe") { ex ->
            ex.sendResponseHeaders(404, -1)
            ex.close()
        }
        server.createContext("/api/models") { ex ->
            ex.sendResponseHeaders(401, -1)
            ex.close()
        }
        server.createContext("/api/auth") { ex ->
            ex.sendResponseHeaders(503, 2)
            ex.responseBody.use { it.write("{}".toByteArray()) }
        }
        server.start()
        try {
            val clientDE = TonaClient(
                baseUrl = "http://127.0.0.1:${server.address.port}",
                cookieHeader = "tona_app_8667=stale",
                deviceToken = "tok-1",
            ).also { it.stringProvider = de::getString }

            val audioErr = runBlocking {
                runCatching { clientDE.transcribeAudio(byteArrayOf(1, 2, 3), "de") }.exceptionOrNull()
            }
            val expectedAudioDE = de.getString(R.string.error_api_transcription_unavailable)
            assertEquals(expectedAudioDE, audioErr?.message)
            assertTrue(expectedAudioDE != en.getString(R.string.error_api_transcription_unavailable))

            val refreshErr = runBlocking {
                runCatching { clientDE.listModels() }.exceptionOrNull()
            }
            val expectedRefreshDE = de.getString(R.string.error_api_session_refresh_http, 503)
            assertEquals(expectedRefreshDE, refreshErr?.message)
            assertTrue(expectedRefreshDE != en.getString(R.string.error_api_session_refresh_http, 503))
        } finally {
            server.stop(0)
        }
    }
}
