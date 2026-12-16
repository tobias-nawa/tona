// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import android.net.Uri
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AesGcmSessionCipher
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.CanvasWidget
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.KeyPointRow
import dev.tona.mobile.data.PairingParseResult
import dev.tona.mobile.data.PairingUrl
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.ShareUriValidator
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoStep
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaStateReducers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.TodoFieldPatch
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.runBlocking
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
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import javax.crypto.KeyGenerator

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1193HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @After
    fun tearDown() {
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private fun testPrefs(name: String) = app().getSharedPreferences(name, Context.MODE_PRIVATE).apply {
        edit().clear().commit()
    }

    private fun buildEngine(folderName: String, online: Boolean = true): SyncEngine = SyncEngine(
        OfflineWorkspaceStore(tempFolder.newFolder(folderName), coalesceDelayMs = 0L),
        StaticConnectivityObserver(online),
        ioDispatcher = Dispatchers.Unconfined,
    )

    @Test
    fun crossActivityRotatingDeviceTokenSharesMutexAndNeverSelfRevokes() = runBlocking {
        val authCalls = AtomicInteger(0)
        val server = startRotatingTokenServer(authCalls)
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val initial = StoredSession("Mac", baseUrl, "tona_app_8667=cookie-1", "LAN", "tok-1", "dev-1")
            val store = SessionStore(null, testPrefs("a1193_f1_${System.nanoTime()}"), keystoreUnavailable = true)
            store.saveSession(initial)
            val engine = buildEngine("a1193_f1_ws")
            engine.seedWorkspace(listOf(TodoItem("t1", "Keep", false, "today", "", "General")), emptyList(), emptyList(), emptyList())
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))
            val revokedCount = AtomicInteger(0)
            val mainClient = TonaRemoteActions.buildClient(initial, store, state, engine) { revokedCount.incrementAndGet() }
            val shareClient = ShareBatchUploader.buildClient(initial, store, engine) { revokedCount.incrementAndGet() }
            val sampleFile = tempFolder.newFile("share.pdf").apply { writeBytes(byteArrayOf(1, 2, 3)) }

            awaitAll(
                async(Dispatchers.IO) { mainClient.listModels() },
                async(Dispatchers.IO) { shareClient.uploadDocumentFile("share.pdf", sampleFile) },
            )

            assertEquals("Concurrent clients must share one /api/auth rotation", 1, authCalls.get())
            assertEquals(0, revokedCount.get())
            assertEquals("tok-2", store.loadSession()?.deviceToken)
            assertEquals("tona_app_8667=cookie-2", store.loadSession()?.cookieHeader)
            assertEquals(1, engine.visibleTodos().size)
            assertFalse(store.clearSessionIfMatching(baseUrl, "dev-1", expectedDeviceToken = "tok-1"))
            assertNotNull("Stale token must not clear rotated session", store.loadSession())
            assertTrue(store.clearSessionIfMatching(baseUrl, "dev-1", expectedDeviceToken = "tok-2"))
            assertNull(store.loadSession())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun tokenlessLanPairingSurvivesColdStartAndRejectsCaptivePortalHtml() = runBlocking {
        val mode = AtomicInteger(0)
        val server = startCaptiveAndLanServer(mode)
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val portalClient = TonaClient(baseUrl)
            assertFalse("Captive portal 200 HTML must fail checkSession", portalClient.checkSession())
            assertTrue(runCatching { portalClient.exchangePairingToken("a".repeat(32)) }.exceptionOrNull() is TonaApiException)

            mode.set(1)
            val secPrefs = testPrefs("a1193_f2_sec_${System.nanoTime()}")
            val uiPrefs = testPrefs("a1193_f2_ui_${System.nanoTime()}")
            val cipher = AesGcmSessionCipher.forTestKey(KeyGenerator.getInstance("AES").apply { init(256) }.generateKey())
            val store1 = SessionStore(secPrefs, uiPrefs, cipher, keystoreUnavailable = false, ioDispatcher = Dispatchers.Unconfined)
            val info = (PairingUrl.parse(baseUrl, requireToken = false) as PairingParseResult.Valid).value
            val config = TonaRemoteActions.PairingConfig(info, "Studio", "QR", "KS", "Fail") { n, h -> "$n $h" }
            val (_, pairedSession) = TonaRemoteActions.pairWithHost(config, store1, MutableStateFlow(TonaUiState())).getOrThrow()
            assertTrue(pairedSession.tokenlessLan)
            assertTrue(store1.saveSession(pairedSession))

            val store2 = SessionStore(secPrefs, uiPrefs, cipher, keystoreUnavailable = false, ioDispatcher = Dispatchers.Unconfined)
            val reloaded = store2.loadSession()
            assertNotNull("Tokenless LAN session must survive cold start", reloaded)
            assertTrue(reloaded!!.tokenlessLan)

            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("a1193_f2_ws"), coalesceDelayMs = 0L)
            SyncEngine(wsStore, StaticConnectivityObserver(false), ioDispatcher = Dispatchers.Unconfined)
                .upsertTodo("Offline LAN task", "today", "Today", "General")
            val engine2 = SyncEngine(wsStore, StaticConnectivityObserver(false), ioDispatcher = Dispatchers.Unconfined)
            val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
            try {
                val state = MutableStateFlow(TonaUiState())
                val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), app()::getString) { n, h -> "$n $h" }
                AuthCoordinator(host, store2, engine2, false, { emptyFlow() }).startBootstrap {}
                waitForCondition { !state.value.isInitializing }
                assertFalse("Cold start must stay paired", state.value.showOnboarding)
                assertEquals(1, engine2.visibleTodos().size)
            } finally {
                scope.cancel()
            }

            mode.set(2)
            val cookieClient = TonaClient(baseUrl)
            assertTrue(cookieClient.checkSession())
            assertEquals("tona_app_8667=lan-cookie", cookieClient.currentCookie())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun offlineUploadStreamsFromDiskPreservesOnIoErrorAndSpoolsPickedUri() = runBlocking {
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("a1193_f4_ws"), coalesceDelayMs = 0L)
        val engine = SyncEngine(wsStore, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        val src = tempFolder.newFile("big.pdf").apply { writeBytes("PDF-STREAM".toByteArray()) }
        val queued = engine.queueUploadFile("big.pdf", "application/pdf", src)!!
        val blobFile = wsStore.resolveUploadFileForRead(queued.relativeFile)
        assertNotNull(blobFile)
        assertNull(wsStore.resolveUploadFileForRead("../workspace.json"))

        val failFirst = AtomicBoolean(true)
        val streamedSizes = mutableListOf<Long>()
        val streamingTransport = object : SyncTransport {
            override suspend fun pushSync(clientId: String, ops: List<SyncOperation>) = SyncPushResponse(emptyList())
            override suspend fun pullSync(since: Long, epoch: String) = SyncDeltaResponse(cursor = since)
            override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem =
                error("SyncEngine must stream via uploadDocumentFile, not uploadDocument(ByteArray)")

            override suspend fun uploadDocumentFile(filename: String, file: File): DocumentItem {
                if (failFirst.getAndSet(false)) throw IOException("transient I/O error")
                streamedSizes += file.length()
                return DocumentItem("doc-stream", filename, filename, "Inbox", "2026-12-15", "1 pp", 1, "", emptyList())
            }
        }
        engine.attachTransport(streamingTransport)
        engine.syncNow()
        assertEquals("Transient I/O failure must keep pending upload", 1, engine.snapshot.value.pendingUploads.size)
        assertTrue("Transient I/O failure must not delete .bin", blobFile!!.isFile)

        engine.syncNow()
        assertTrue(engine.snapshot.value.pendingUploads.isEmpty())
        assertFalse("Completed upload must delete .bin", blobFile.exists())
        assertEquals(listOf(src.length()), streamedSizes)

        val missing = engine.queueUploadFile("gone.pdf", "application/pdf", src)!!
        assertTrue(wsStore.resolveUploadFileForRead(missing.relativeFile)!!.delete())
        engine.syncNow()
        assertTrue(engine.snapshot.value.pendingUploads.isEmpty())

        val uri = Uri.parse("content://com.external.a1193/doc.pdf")
        shadowOf(app().contentResolver).registerInputStream(uri, ByteArrayInputStream("PICKED".toByteArray()))
        val spooled = ShareUriValidator.spoolPickedUri(app(), uri, "application/pdf")!!
        assertTrue(spooled.tempFile.isFile)
        assertEquals("PICKED", spooled.tempFile.readText())
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, offlineDemo = true))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), app()::getString) { n, h -> "$n $h" }
            val coord = WorkspaceCoordinator(host, engine, onSyncNow = {}, spoolPickedUri = { _, _ -> spooled }, ioDispatcher = Dispatchers.Unconfined)
            coord.handlePickedAttachment(uri, "application/pdf")
            waitForCondition { !spooled.tempFile.exists() }
            assertFalse("Temp spool file must be deleted after handlePickedAttachment", spooled.tempFile.exists())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun mergeChatsPreservingDetailsClearsDeletedWidgetsAndPreservesOnCanvasError() = runBlocking {
        val canvasStatus = AtomicInteger(200)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/chats/c1") { writeJson(it, 200, """{"id":"c1","title":"Chat","messages":[{"role":"user","content":"Hi"}]}""") }
        server.createContext("/api/chats/c1/canvas") { ex ->
            if (canvasStatus.get() == 200) writeJson(ex, 200, """{"widgets":[]}""") else writeJson(ex, 503, """{"error":"busy"}""")
        }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val oldWidget = CanvasWidget.KeyPoints("w1", "Summary", "", listOf(KeyPointRow("A", "1")))
            val existing = listOf(ChatThread("c1", "Chat", "today", "now", listOf(ChatMessage("m1", "user", "Hi")), listOf(oldWidget), messagesLoaded = true))

            val cleared = TonaStateReducers.mergeChatsPreservingDetails(existing, listOf(client.getChat("c1")))
            assertTrue("Authoritative empty canvas must not resurrect deleted widgets", cleared.single().widgets.isEmpty())

            canvasStatus.set(503)
            val failedCanvasChat = client.getChat("c1")
            assertTrue(failedCanvasChat.widgetsLoadFailed)
            assertEquals(listOf(oldWidget), TonaStateReducers.mergeChatsPreservingDetails(existing, listOf(failedCanvasChat)).single().widgets)

            val unhydrated = listOf(ChatThread("c1", "Chat", "today", "now", emptyList(), emptyList(), messagesLoaded = false))
            assertEquals(listOf(oldWidget), TonaStateReducers.mergeChatsPreservingDetails(existing, unhydrated).single().widgets)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun fieldScopedTodoPatchesPreserveRapidBackToBackEdits() = runBlocking {
        val engine = buildEngine("a1193_f8_ws", online = false)
        val initial = TodoItem("t1", "Old", false, "today", "", "General", steps = listOf(TodoStep("S1", false), TodoStep("S2", false)))
        engine.seedWorkspace(listOf(initial), emptyList(), emptyList(), emptyList())

        engine.patchTodoFields("t1", TodoFieldPatch(title = "Updated Title"))
        engine.patchTodoFields("t1", TodoFieldPatch(due = "2026-12-20", bucket = "week"))
        engine.patchTodoFields("t1", TodoFieldPatch(listName = "Work"))
        engine.patchTodoFields("t1", TodoFieldPatch(toggleStepIndex = 0))
        engine.patchTodoFields("t1", TodoFieldPatch(toggleStepIndex = 1))
        engine.patchTodoFields("t1", TodoFieldPatch(appendStepText = "S3"))

        val finalTodo = engine.visibleTodos().single()
        assertEquals("Updated Title", finalTodo.title)
        assertEquals("2026-12-20", finalTodo.due)
        assertEquals("week", finalTodo.bucket)
        assertEquals("Work", finalTodo.listName)
        assertEquals(listOf(TodoStep("S1", true), TodoStep("S2", true), TodoStep("S3", false)), finalTodo.steps)
    }

    @Test
    fun shareReceiverRespectsManualOfflineModeOverride() = runBlocking {
        val uploadRequests = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/documents") { ex ->
            uploadRequests.incrementAndGet()
            writeJson(ex, 200, """{"document":{"id":"d1","title":"Doc","filename":"f.pdf","folder":"Inbox","pages":1}}""")
        }
        server.start()
        val ctrl = Robolectric.buildActivity(ShareReceiverActivity::class.java).setup()
        try {
            val graph = TonaAppGraph.get(app())
            val session = StoredSession("Mac", "http://127.0.0.1:${server.address.port}", "tona_app_8667=ok", "LAN", "tok-1", "dev-1")
            graph.sessionStore.saveSession(session)
            val spooled = tempFolder.newFile("offline.pdf").apply { writeBytes(byteArrayOf(7, 8, 9)) }
            val item = PendingShareItem("offline.pdf", "application/pdf", spooled.length(), spooled)

            graph.syncEngine.setOfflineOverride(false)
            assertEquals(ShareBatchResult.AllUploaded, ctrl.get().uploadSharedBatchForTest(graph, session, listOf(item)))
            assertEquals(1, uploadRequests.get())

            graph.syncEngine.setOfflineOverride(true)
            val result = ctrl.get().uploadSharedBatchForTest(graph, session, listOf(item))
            assertEquals(1, uploadRequests.get())
            assertEquals(ShareBatchResult.QueuedRemainder(uploadedCount = 0, queuedCount = 1), result)
            assertEquals(1, graph.syncEngine.snapshot.value.pendingUploads.size)
        } finally {
            ctrl.pause().stop().destroy()
            server.stop(0)
        }
    }

    @Test
    fun revokeAllSessionsAwaitsHttp2xxEvenInManualOfflineModeAndPreservesStateOnFailure() = runBlocking {
        val statusCode = AtomicInteger(503)
        val calls = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/sessions/revoke-all") { ex ->
            calls.incrementAndGet()
            val code = statusCode.get()
            writeJson(ex, code, if (code == 200) """{"revoked":2}""" else """{"error":"unavailable"}""")
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val store = SessionStore(null, testPrefs("a1193_f10_${System.nanoTime()}"), keystoreUnavailable = true, ioDispatcher = Dispatchers.Unconfined)
            val session = StoredSession("Mac", baseUrl, "tona_app_8667=ok", "LAN", "tok-1", "dev-1")
            store.saveSession(session)
            val engine = buildEngine("a1193_f10_ws", online = true)
            engine.upsertTodo("Keep until revoked", "today", "Today", "General")
            engine.setOfflineOverride(true)
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), app()::getString) { n, h -> "$n $h" }
            val auth = AuthCoordinator(host, store, engine, false, { emptyFlow() })
            val client = TonaClient(baseUrl, session.cookieHeader, session.deviceToken, session.deviceId)
            auth.attachClientForTest(client)

            auth.signOut(revokeAll = true)
            waitForCondition { calls.get() == 1 && !state.value.isBusy && state.value.errorMessage != null }
            assertFalse("Failed revoke-all must not navigate to onboarding", state.value.showOnboarding)
            assertNull("Failed revoke-all must not show success banner", state.value.statusBanner)
            assertNotNull("Failed revoke-all must keep stored session", store.loadSession())
            assertEquals(1, engine.visibleTodos().size)
            assertEquals("tok-1", client.currentDeviceToken())

            statusCode.set(200)
            auth.signOut(revokeAll = true)
            waitForCondition { calls.get() == 2 && state.value.showOnboarding && store.loadSession() == null }
            assertTrue(engine.visibleTodos().isEmpty())
            assertEquals(app().getString(R.string.signed_out_all_banner), state.value.statusBanner)
        } finally {
            scope.cancel()
            server.stop(0)
        }
    }

    private fun startRotatingTokenServer(authCalls: AtomicInteger): HttpServer {
        val bothHit401 = CountDownLatch(2)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
            executor = Executors.newCachedThreadPool()
        }
        server.createContext("/api/models") { ex ->
            if (ex.requestHeaders.getFirst("Authorization") == "Bearer tok-2") {
                writeJson(ex, 200, """{"models":[{"id":"m1","name":"Qwen","loaded":true}]}""")
            } else {
                bothHit401.countDown()
                bothHit401.await(3, TimeUnit.SECONDS)
                writeJson(ex, 401, """{"error":"signed_out"}""")
            }
        }
        server.createContext("/api/documents") { ex ->
            if (ex.requestHeaders.getFirst("Authorization") == "Bearer tok-2") {
                writeJson(ex, 200, """{"document":{"id":"d1","title":"Doc","filename":"a.pdf","folder":"Inbox","pages":1}}""")
            } else {
                bothHit401.countDown()
                bothHit401.await(3, TimeUnit.SECONDS)
                writeJson(ex, 401, """{"error":"signed_out"}""")
            }
        }
        server.createContext("/api/auth") { ex ->
            val body = ex.requestBody.readBytes().toString(Charsets.UTF_8)
            if (authCalls.incrementAndGet() == 1 && body.contains("tok-1")) {
                ex.responseHeaders.add("Set-Cookie", "tona_app_8667=cookie-2; Path=/; HttpOnly")
                writeJson(ex, 200, """{"device_token":"tok-2","device_id":"dev-1"}""")
            } else {
                writeJson(ex, 401, """{"error":"bad_token"}""")
            }
        }
        return server.apply { start() }
    }

    private fun startCaptiveAndLanServer(mode: AtomicInteger): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/session") { ex ->
            when (mode.get()) {
                0 -> {
                    ex.responseHeaders.add("Content-Type", "text/html; charset=utf-8")
                    ex.responseHeaders.add("Set-Cookie", "JSESSIONID=portal-trap; Path=/")
                    writeRaw(ex, 200, "<html><body>Airport Wi-Fi Login</body></html>")
                }
                1 -> {
                    ex.sendResponseHeaders(204, -1)
                    ex.close()
                }
                else -> {
                    ex.responseHeaders.add("Set-Cookie", "tona_app_8667=lan-cookie; Path=/; HttpOnly")
                    writeJson(ex, 200, """{"ok":true}""")
                }
            }
        }
        server.createContext("/api/pair/exchange") { ex ->
            ex.responseHeaders.add("Content-Type", "text/html")
            ex.responseHeaders.add("Set-Cookie", "JSESSIONID=portal-trap; Path=/")
            writeRaw(ex, 200, "<html>Portal</html>")
        }
        return server.apply { start() }
    }

    private fun writeJson(ex: HttpExchange, code: Int, body: String) {
        ex.responseHeaders.add("Content-Type", "application/json")
        writeRaw(ex, code, body)
    }

    private fun writeRaw(ex: HttpExchange, code: Int, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Condition not satisfied within $timeoutMs ms")
            ShadowLooper.idleMainLooper()
            Thread.sleep(15L)
        }
        ShadowLooper.idleMainLooper()
    }
}
