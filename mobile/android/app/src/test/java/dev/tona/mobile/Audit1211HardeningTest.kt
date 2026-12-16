// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.OfflineQueueOutcome
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.ServerProfile
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaRemoteDetailActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.CachedNoteVersion
import dev.tona.mobile.sync.NoteSaveRequest
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMutations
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
import org.junit.Assert.assertFalse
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
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1211HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @After
    fun tearDown() {
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private fun newStore(tag: String): SessionStore {
        val sec = app().getSharedPreferences("${tag}_sec_${System.nanoTime()}", Context.MODE_PRIVATE)
        val ui = app().getSharedPreferences("${tag}_ui_${System.nanoTime()}", Context.MODE_PRIVATE)
        return SessionStore(securePrefs = sec, uiPrefs = ui, keystoreUnavailable = false)
    }

    private fun send(ex: HttpExchange, code: Int, contentType: String?, body: String) {
        if (contentType != null) ex.responseHeaders.add("Content-Type", contentType)
        val bytes = body.toByteArray(Charsets.UTF_8)
        if (code == 204) {
            ex.sendResponseHeaders(204, -1)
            ex.close()
        } else {
            ex.sendResponseHeaders(code, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
    }

    @Test
    fun captivePortalHtmlAndMalformedJsonThrowAcrossClientEndpoints(): Unit = runBlocking {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val html = "<html><body>Sign in to Wi-Fi</body></html>"
        server.createContext("/api/sync") { ex -> send(ex, 200, "text/html; charset=utf-8", html) }
        server.createContext("/api/devices/info") { ex -> send(ex, 200, "text/html", html) }
        server.createContext("/api/documents") { ex -> send(ex, 200, "application/json", "not-json") }
        server.createContext("/api/audio/transcriptions") { ex -> send(ex, 200, "text/html", html) }
        server.createContext("/api/audio/transcribe") { ex -> send(ex, 200, "application/json", "") }
        server.createContext("/api/models/use") { ex -> send(ex, 204, null, "") }
        server.createContext("/api/todos/t1/toggle") { ex -> send(ex, 200, "application/json", "") }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            assertTrue(runCatching { client.pullSync(0L) }.exceptionOrNull() is TonaApiException)
            assertTrue(runCatching { client.fetchServerInfo() }.exceptionOrNull() is TonaApiException)
            assertTrue(runCatching { client.uploadDocument("doc.pdf", byteArrayOf(1, 2)) }.exceptionOrNull() is TonaApiException)
            assertTrue(runCatching { client.transcribeAudio(byteArrayOf(1, 2), "en") }.exceptionOrNull() is TonaApiException)
            client.selectModel("coder")
            client.toggleTodo("t1")
            Unit
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun emptyJsonNotePagePreservesCacheAndBlankIdChatIsRejected() = runBlocking {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/notes/page") { ex -> send(ex, 200, "application/json", "{}") }
        server.createContext("/api/chats") { ex -> send(ex, 200, "application/json", """{"title":"No id"}""") }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val engine = SyncEngine(OfflineWorkspaceStore(tempFolder.newFolder("ws_f1"), 0L), StaticConnectivityObserver(true))
            val existing = NoteItem(
                id = "ops/plan.md",
                path = "ops/plan.md",
                title = "Plan",
                updated = "Today",
                rev = "r1",
                syncRev = 2L,
                versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "Important cached body", loaded = true)),
            )
            engine.seedWorkspace(emptyList(), listOf(existing), emptyList(), emptyList())
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(existing)))

            assertTrue(runCatching { client.loadNoteDetail(existing) }.exceptionOrNull() is TonaApiException)
            TonaRemoteDetailActions.loadNoteDetailAndCache(client, engine, existing, state)
            assertEquals("Important cached body", state.value.notes.single().versions.single().body)
            assertEquals("Important cached body", engine.visibleNotes().single().versions.single().body)

            assertTrue(runCatching { client.createChat("Test") }.exceptionOrNull() is TonaApiException)
            TonaRemoteDetailActions.streamLiveMessage(client, engine, "Hello", state, MutableStateFlow(""))
            assertTrue(state.value.chats.isEmpty())
            assertNull(state.value.activeChatId)
            assertNotNull(state.value.errorMessage)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun localScopeUploadCompletesWithoutRetryAndMalformedPayloadsThrowApiError() = runBlocking {
        val mode = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/documents") { ex ->
            when (mode.get()) {
                0 -> send(ex, 200, "application/json", """{"document":{"id":"d-local","scope":"local","title":"Secret"}}""")
                else -> send(ex, 200, "application/json", """{"document":{"title":"Missing id"}}""")
            }
        }
        server.createContext("/api/todos") { ex -> send(ex, 200, "application/json", """{"title":"Missing id"}""") }
        server.createContext("/api/sync/push") { ex -> send(ex, 200, "application/json", """{"results":[],"server_cursor":1}""") }
        server.createContext("/api/sync") { ex -> send(ex, 200, "application/json", """{"cursor":1,"epoch":"e1"}""") }
        server.start()
        try {
            val wsDir = tempFolder.newFolder("ws_f2")
            val wsStore = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)

            val queued = engine.queueUpload("private.pdf", "application/pdf", byteArrayOf(1, 2, 3))
            assertNotNull(queued)
            val blobBefore = wsStore.resolveUploadFileForRead(queued!!.relativeFile)
            assertNotNull(blobBefore)

            val status = engine.syncNow()
            assertEquals(0, status.pendingUploadsCount)
            assertTrue(engine.visibleDocuments().isEmpty())
            assertNull(wsStore.resolveUploadFileForRead(queued.relativeFile))

            val state = MutableStateFlow(TonaUiState(showOnboarding = false))
            TonaRemoteDetailActions.uploadOrQueueDocument(client, engine, state, "private2.pdf", "application/pdf", byteArrayOf(4), "Queued")
            assertTrue(engine.snapshot.value.pendingUploads.isEmpty())
            assertTrue(state.value.documents.isEmpty())

            mode.set(1)
            val uploadErr = runCatching { client.uploadDocument("bad.pdf", byteArrayOf(5)) }.exceptionOrNull()
            assertTrue("Expected TonaApiException, got $uploadErr", uploadErr is TonaApiException)
            val todoErr = runCatching { client.createTodo("Buy milk", "today") }.exceptionOrNull()
            assertTrue("Expected TonaApiException, got $todoErr", todoErr is TonaApiException)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun signOutSyncsRotatedTokenRefreshesOn401AndDeletesServerDeviceWithoutRepersisting() {
        val authCalls = AtomicInteger(0)
        val deleteAuthHeaders = CopyOnWriteArrayList<String>()
        val deleteCookies = CopyOnWriteArrayList<String>()
        val deletedLatch = CountDownLatch(1)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/devices/dev-42") { ex ->
            val cookie = ex.requestHeaders.getFirst("Cookie").orEmpty()
            val bearer = ex.requestHeaders.getFirst("Authorization").orEmpty()
            deleteCookies += cookie
            deleteAuthHeaders += bearer
            if (cookie == "tona_app_8667=fresh-cookie") {
                send(ex, 204, null, "")
                deletedLatch.countDown()
            } else {
                send(ex, 401, "application/json", """{"error":"expired"}""")
            }
        }
        server.createContext("/api/auth") { ex ->
            authCalls.incrementAndGet()
            val body = ex.requestBody.readBytes().toString(Charsets.UTF_8)
            if (body.contains("tok-rotated-2")) {
                ex.responseHeaders.add("Set-Cookie", "tona_app_8667=fresh-cookie; HttpOnly; Path=/")
                send(ex, 200, "application/json", """{"device_token":"tok-rotated-3","device_id":"dev-42"}""")
            } else {
                send(ex, 401, "application/json", """{"error":"bad_token"}""")
            }
        }
        server.start()
        val store = newStore("a1211_signout")
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            store.saveSession(
                StoredSession(
                    serverName = "Home",
                    baseUrl = baseUrl,
                    cookieHeader = "tona_app_8667=expired-cookie",
                    transport = "LAN",
                    deviceToken = "tok-rotated-2",
                    deviceId = "dev-42",
                ),
            )
            val staleClient = TonaClient(
                baseUrl = baseUrl,
                cookieHeader = "tona_app_8667=old-cookie",
                deviceToken = "tok-old-1",
                deviceId = "dev-42",
            ).also { it.sessionStore = store }
            val engine = SyncEngine(OfflineWorkspaceStore(tempFolder.newFolder("ws_f3"), 0L), StaticConnectivityObserver(true))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, server = ServerProfile("Home", baseUrl, "127.0.0.1", "LAN")))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), app()::getString) { n, h -> "$n $h" }
            val auth = AuthCoordinator(host, store, engine, enableNsdDiscovery = false, discoverServers = { emptyFlow() })
            auth.attachClientForTest(staleClient)

            auth.signOut(revokeAll = false)
            assertTrue("Expected retried DELETE /api/devices/dev-42 to succeed", deletedLatch.await(4, TimeUnit.SECONDS))
            assertEquals(1, authCalls.get())
            assertEquals(2, deleteCookies.size)
            assertEquals("tona_app_8667=fresh-cookie", deleteCookies.last())
            assertEquals("Bearer tok-rotated-3", deleteAuthHeaders.last())
            assertNull("Sign-out refresh must not re-persist session to SessionStore", store.loadSession())
        } finally {
            runBlocking { scope.coroutineContext[Job]?.cancelAndJoin() }
            server.stop(0)
        }
    }

    @Test
    fun tokenlessLanSessionFiresAuthRevokedOnceAndUnpairedProbeDoesNot() = runBlocking {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/models") { ex ->
            send(ex, 401, "application/json", """{"error":"signed_out"}""")
        }
        server.start()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val revokedCount = AtomicInteger(0)
            val tokenlessClient = TonaClient(
                baseUrl = baseUrl,
                onAuthRevoked = { revokedCount.incrementAndGet() },
            ).also { it.tokenlessLan = true }

            assertTrue(runCatching { tokenlessClient.listModels() }.isFailure)
            assertTrue(runCatching { tokenlessClient.listModels() }.isFailure)
            assertEquals("Paired tokenlessLan client must fire onAuthRevoked exactly once", 1, revokedCount.get())

            val probeRevoked = AtomicInteger(0)
            val unpairedProbe = TonaClient(baseUrl = baseUrl, onAuthRevoked = { probeRevoked.incrementAndGet() })
            assertTrue(runCatching { unpairedProbe.listModels() }.isFailure)
            assertEquals("Unpaired probe client must not fire onAuthRevoked", 0, probeRevoked.get())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun saveNoteTargetsCurrentVersionEvenWithStaleCallerVersionIndex() {
        val note = NoteItem(
            id = "ops/runbook.md",
            path = "ops/runbook.md",
            title = "Runbook",
            updated = "Today",
            rev = "r3",
            syncRev = 3L,
            versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "v3 body", loaded = true)),
        )
        val cached = CachedNote(
            id = "ops/runbook.md",
            path = "ops/runbook.md",
            title = "Runbook",
            content = "v3 body",
            syncRev = 3L,
            contentRev = "r3",
            versions = listOf(
                CachedNoteVersion("v1", "v1 · 2026-04-01", "Original v1", loaded = true),
                CachedNoteVersion("v2", "v2 · 2026-04-02", "Historical v2", loaded = true),
                CachedNoteVersion("current", CachedNote.LABEL_CURRENT, "v3 body", loaded = true),
            ),
            bodyLoaded = true,
        )
        val snap = WorkspaceSnapshot(notes = listOf(cached))

        val saved = SyncMutations.saveNote(snap, NoteSaveRequest(note, "Updated v4 body", versionIndex = 0), now = 5_000L)
        val updatedVersions = saved.notes.single().versions
        assertEquals("Original v1", updatedVersions[0].body)
        assertEquals("Historical v2", updatedVersions[1].body)
        assertEquals("Updated v4 body", updatedVersions[2].body)
        assertEquals("current", updatedVersions[2].id)
    }

    @Test
    fun shareSpoolPrunesUploadedPrefixAndBatchReportsPartialQueueProgress() = runBlocking {
        val f1 = tempFolder.newFile("a.pdf").apply { writeBytes(byteArrayOf(1)) }
        val f2 = tempFolder.newFile("b.pdf").apply { writeBytes(byteArrayOf(2)) }
        val f3 = tempFolder.newFile("c.pdf").apply { writeBytes(byteArrayOf(3)) }
        val items = listOf(
            PendingShareItem("a.pdf", "application/pdf", 1L, f1),
            PendingShareItem("b.pdf", "application/pdf", 1L, f2),
            PendingShareItem("c.pdf", "application/pdf", 1L, f3),
        )
        val spool = ShareSpoolViewModel()
        items.forEach { spool.trackFile(it.spooledFile) }
        spool.setExtractedItems(items)

        val (remainder, deletedFiles) = spool.pruneUploadedItems(1)
        assertEquals(listOf("b.pdf", "c.pdf"), remainder.map { it.filename })
        assertEquals(listOf(f1), deletedFiles)
        assertEquals(listOf("b.pdf", "c.pdf"), spool.items.map { it.filename })

        val result = ShareBatchUploader.uploadWithOfflineFallback(
            items = items,
            uploadItem = { item -> if (item.filename != "a.pdf") throw java.io.IOException("offline") },
            queueOffline = { OfflineQueueOutcome.Failed("Disk full", queuedCount = 1) },
        )
        assertTrue(result is ShareBatchResult.Failed)
        assertEquals(2, (result as ShareBatchResult.Failed).uploadedCount)
    }

    @Test
    fun shareRevocationWhileSwitchServerOnboardingOpenClearsStaleStateAndShowsNotice() = runBlocking {
        val store = newStore("a1211_switch_revoke")
        val baseUrl = "http://192.168.1.50:8667"
        store.saveSession(StoredSession("Home", baseUrl, "tona_app_8667=ok", "LAN", "tok-1", "dev-1"))
        val engine = SyncEngine(OfflineWorkspaceStore(tempFolder.newFolder("ws_f8"), 0L), StaticConnectivityObserver(true))
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val state = MutableStateFlow(
                TonaUiState(
                    showOnboarding = false,
                    server = ServerProfile("Home", baseUrl, "192.168.1.50:8667", "LAN"),
                    chats = listOf(ChatThread("c1", "Private chat", "today", "Now", emptyList(), emptyList())),
                ),
            )
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), app()::getString) { n, h -> "$n $h" }
            val auth = AuthCoordinator(host, store, engine, enableNsdDiscovery = false, discoverServers = { emptyFlow() })
            auth.observeRevocations()

            auth.openOnboarding()
            assertTrue(state.value.showOnboarding)
            assertFalse(state.value.authRevoked)

            store.clearSession()
            // The revocation flow has no replay: an event emitted before the collector started on Dispatchers.IO is lost,
            // which happens on a slow runner. Emit again until the state shows it was handled (later events are ignored).
            val deadline = System.currentTimeMillis() + 10_000L
            while (!state.value.authRevoked) {
                if (System.currentTimeMillis() > deadline) error("authRevoked was not set within 10000 ms")
                store.notifyAuthRevoked()
                Thread.sleep(25L)
            }
            assertTrue("Expected authRevoked to be set while switching server", state.value.authRevoked)
            assertTrue("Stale server chats must be wiped on revocation", state.value.chats.isEmpty())
            assertEquals(app().getString(R.string.auth_revoked_notice), state.value.errorMessage)
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }
}
