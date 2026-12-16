// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import android.content.Intent
import android.content.res.Configuration
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.PairingError
import dev.tona.mobile.data.PairingParseResult
import dev.tona.mobile.data.PairingUrl
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.WorkspaceSnapshot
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
import org.junit.Assert.assertNotEquals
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
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit997HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @After
    fun tearDown() {
        TonaAppGraph.resetForTest()
        val app = ApplicationProvider.getApplicationContext<Application>()
        File(app.cacheDir, OfflineWorkspaceStore.SHARE_SPOOL_DIR).deleteRecursively()
        ShadowLooper.idleMainLooper()
    }

    @Test
    fun offlineWorkspaceStoreFlushPendingAndClearSerializeWithoutDeadlockOrResurrection() {
        val dir = tempFolder.newFolder("store_race_997")
        val store = OfflineWorkspaceStore(baseDir = dir, coalesceDelayMs = 60_000L)
        val exec = Executors.newFixedThreadPool(3)
        try {
            for (round in 0 until 60) {
                val secret = WorkspaceSnapshot(
                    todos = listOf(
                        CachedTodo(
                            id = "todo-$round",
                            title = "Confidential $round",
                            done = false,
                            bucket = "today",
                            listName = "Work",
                            sortKey = "a",
                        ),
                    ),
                )
                store.scheduleSave(secret)
                val barrier = CyclicBarrier(3)
                val f1 = exec.submit {
                    barrier.await(5, TimeUnit.SECONDS)
                    store.flushPending()
                }
                val f2 = exec.submit {
                    barrier.await(5, TimeUnit.SECONDS)
                    store.clear()
                }
                val f3 = exec.submit {
                    barrier.await(5, TimeUnit.SECONDS)
                    store.load()
                }
                f1.get(5, TimeUnit.SECONDS)
                f2.get(5, TimeUnit.SECONDS)
                f3.get(5, TimeUnit.SECONDS)
                // After clear() runs, a subsequent flushPending() must never resurrect a stale snapshot.
                store.clear()
                store.flushPending()
                assertTrue("Store must remain empty after clear + flushPending", store.load().todos.isEmpty())
            }
        } finally {
            exec.shutdownNow()
        }
    }

    @Test
    fun shareReceiverSuppressesConcurrentDoubleExtractionAndCancelsOnClear() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val graph = TonaAppGraph.get(app)
        val session = StoredSession("Studio", "http://127.0.0.1:8667", "tona_app_8667=tok", "LAN", "dev-tok", "dev-1")
        graph.sessionStore.saveSession(session)
        graph.sessionStore.setBiometricEnabled(false)

        val enteredExtract = CountDownLatch(1)
        val releaseExtract = CountDownLatch(1)
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, "Receipt #997 single extraction")
        }
        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java, shareIntent)
        val activity = controller.get()
        activity.beforeExtractForTest = {
            enteredExtract.countDown()
            releaseExtract.await(5, TimeUnit.SECONDS)
        }
        controller.create().start().resume()
        try {
            waitForCondition { enteredExtract.count == 0L }
            // Trigger onResume while the first extraction is still active.
            controller.pause().resume()
            ShadowLooper.idleMainLooper()
            releaseExtract.countDown()

            waitForCondition { activity.spooledItemsForTest.size == 1 }
            assertEquals("Concurrent trigger must not double-extract", 1, activity.extractCountForTest.get())
            val spoolDir = File(app.cacheDir, OfflineWorkspaceStore.SHARE_SPOOL_DIR)
            assertEquals("Only one spooled file must exist", 1, spoolDir.walkTopDown().filter { it.isFile }.toList().size)
        } finally {
            releaseExtract.countDown()
            controller.pause().stop().destroy()
        }

        // Verify auth revocation while extraction is in flight cancels/joins and leaves zero spooled files.
        val enteredSecond = CountDownLatch(1)
        val releaseSecond = CountDownLatch(1)
        val controller2 = Robolectric.buildActivity(ShareReceiverActivity::class.java, shareIntent)
        val activity2 = controller2.get()
        activity2.beforeExtractForTest = {
            enteredSecond.countDown()
            releaseSecond.await(5, TimeUnit.SECONDS)
        }
        controller2.create().start().resume()
        try {
            waitForCondition { enteredSecond.count == 0L }
            graph.sessionStore.clearSession()
            graph.sessionStore.notifyAuthRevoked()
            ShadowLooper.idleMainLooper()
            releaseSecond.countDown()

            val spoolDir = File(app.cacheDir, OfflineWorkspaceStore.SHARE_SPOOL_DIR)
            waitForCondition {
                activity2.currentSessionForTest == null &&
                    activity2.spooledItemsForTest.isEmpty() &&
                    !activity2.isExtractingOrClearingForTest &&
                    spoolDir.walkTopDown().filter { it.isFile }.toList().isEmpty()
            }
            assertEquals("Cancelled extraction must not run extractor after revocation", 0, activity2.extractCountForTest.get())
            assertTrue("Revocation during extraction must wipe spool dir", spoolDir.walkTopDown().filter { it.isFile }.toList().isEmpty())
        } finally {
            releaseSecond.countDown()
            controller2.pause().stop().destroy()
        }
    }

    @Test
    fun shareIntentExtractorCleansUpWhenCancelledMidExtraction() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, "Receipt #997 mid-extraction cancel")
        }
        val spoolVm = dev.tona.mobile.data.ShareSpoolViewModel()
        var activeChecks = 0
        val cancelledItems = ShareIntentExtractor.extractSharedItems(
            context = app,
            spoolViewModel = spoolVm,
            intent = shareIntent,
            isActive = { ++activeChecks <= 2 },
        )
        assertTrue("Mid-extraction cancellation must return empty items", cancelledItems.isEmpty())
        assertTrue("Mid-extraction cancellation must leave zero tracked files", spoolVm.activeFilePaths().isEmpty())
        val spoolDirFinal = File(app.cacheDir, OfflineWorkspaceStore.SHARE_SPOOL_DIR)
        assertTrue("Mid-extraction cancellation must leave spool dir empty", spoolDirFinal.walkTopDown().filter { it.isFile }.toList().isEmpty())
    }

    @Test
    fun localizedPairingClientAndSyncErrorsResolveInEnglishAndGerman() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val enCtx = localizedContext(app, Locale.ENGLISH)
        val deCtx = localizedContext(app, Locale.GERMAN)

        for (err in PairingError.entries) {
            val en = enCtx.getString(err.messageResId)
            val de = deCtx.getString(err.messageResId)
            assertTrue("EN string blank for $err", en.isNotBlank())
            assertTrue("DE string blank for $err", de.isNotBlank())
            assertNotEquals("DE translation must differ from EN for $err", en, de)
        }

        val parsed = PairingUrl.parse("http://example.com:8667/")
        assertTrue(parsed is PairingParseResult.Invalid)
        assertEquals(PairingError.PUBLIC_HTTP_BLOCKED, (parsed as PairingParseResult.Invalid).error)

        // Verify AuthCoordinator resolves PairingError using stringProvider (German).
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
        try {
            val state = MutableStateFlow(TonaUiState())
            val uiPrefs = app.getSharedPreferences("audit997_i18n_${System.nanoTime()}", Context.MODE_PRIVATE)
            val store = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = true)
            val syncEngine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("coord_997")),
                StaticConnectivityObserver(true),
                stringProvider = deCtx::getString,
            )
            val host = SessionHost(
                scope = scope,
                state = state,
                streamingText = MutableStateFlow(""),
                docPreview = MutableStateFlow(null),
                stringProvider = deCtx::getString,
                pairedBannerOf = { n, h -> "$n ($h)" },
            )
            val auth = AuthCoordinator(host, store, syncEngine, enableNsdDiscovery = false, discoverServers = { emptyFlow() })
            auth.pairWithUrl("http://example.com:8667/") {}
            assertEquals(deCtx.getString(R.string.error_pairing_public_http_blocked), state.value.errorMessage)
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
        }

        // Verify TonaClient localized errors for missing session cookie/token and revoked device reauth.
        val server = startAuthErrorServer()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val pairClient = TonaClient(baseUrl).also { it.stringProvider = deCtx::getString }
            val missingEx = runCatching { pairClient.exchangePairingToken("a1b2".repeat(8)) }.exceptionOrNull()
            assertTrue("Expected TonaApiException for missing token", missingEx is TonaApiException)
            val missingApiEx = missingEx as TonaApiException
            assertEquals(R.string.error_api_missing_session_token, missingApiEx.messageResId)
            assertEquals(deCtx.getString(R.string.error_api_missing_session_token), missingApiEx.message)

            val revokedClient = TonaClient(
                baseUrl = baseUrl,
                cookieHeader = "tona_app_8667=stale",
                deviceToken = "revoked-token",
            ).also { it.stringProvider = deCtx::getString }
            val revokedEx = runCatching { revokedClient.fetchServerInfo() }.exceptionOrNull()
            assertTrue("Expected TonaApiException on revoked reauth", revokedEx is TonaApiException)
            val revokedApiEx = revokedEx as TonaApiException
            assertEquals(R.string.error_api_device_revoked, revokedApiEx.messageResId)
            assertEquals(deCtx.getString(R.string.error_api_device_revoked), revokedApiEx.message)
        } finally {
            server.stop(0)
        }

        // Verify SyncEngine localizes oversized (>4 MiB) and blank HTTP 413 quarantine notices.
        val syncStore = OfflineWorkspaceStore(tempFolder.newFolder("sync_i18n_997"))
        val engine = SyncEngine(syncStore, StaticConnectivityObserver(true), stringProvider = deCtx::getString)
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                    throw TonaApiException(413, "")
                }

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                    SyncDeltaResponse(cursor = since, epoch = epoch, reset = false)

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem =
                    error("unused")
            },
        )
        engine.saveNote(
            NoteItem("huge", "notes/huge997.md", "Huge", "Today", versions = emptyList()),
            "x".repeat(4 * 1024 * 1024 + 1024),
            0,
        )
        engine.upsertTodo("Single 413 blank", "today", "", "Ops")
        val status = engine.syncNow()
        val deTooLarge = deCtx.getString(R.string.sync_op_too_large)
        val dePayload413 = deCtx.getString(R.string.sync_payload_too_large)
        assertTrue("Expected German 4 MiB notice, got ${status.rejectedNotices}", status.rejectedNotices.any { it.contains(deTooLarge) })
        assertTrue("Expected German 413 notice, got ${status.rejectedNotices}", status.rejectedNotices.any { it.contains(dePayload413) })
    }

    private fun localizedContext(base: Context, locale: Locale): Context {
        val cfg = Configuration(base.resources.configuration)
        cfg.setLocale(locale)
        return base.createConfigurationContext(cfg)
    }

    private fun startAuthErrorServer(): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/pair/exchange") { ex ->
            val body = """{"ok":true}""".toByteArray()
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.createContext("/api/auth") { ex ->
            val body = """{"error":"bad_token"}""".toByteArray()
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(401, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.createContext("/") { ex ->
            val body = """{"error":"signed_out"}""".toByteArray()
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(401, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        return server
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (System.nanoTime() < deadline) {
            ShadowLooper.idleMainLooper()
            if (predicate()) return
            Thread.sleep(10L)
        }
        ShadowLooper.idleMainLooper()
        assertTrue("Timed out waiting for condition", predicate())
    }
}
