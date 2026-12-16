// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.content.SharedPreferences
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.OfflineQueueOutcome
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.IOException
import java.lang.reflect.Proxy
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class Audit942HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun shareBatchUploaderDoesNotQueueAuthOrPermanentClientErrorsOffline() = runTest {
        for (code in listOf(400, 401, 403, 413, 415, 422)) {
            val queued = mutableListOf<String>()
            val result = ShareBatchUploader.uploadWithOfflineFallback(
                items = listOf("a.pdf", "b.pdf"),
                uploadItem = { name ->
                    if (name == "b.pdf") throw TonaApiException(code, "HTTP $code rejected")
                },
                queueOffline = {
                    queued.addAll(it)
                    OfflineQueueOutcome.Queued(it.size)
                },
            )
            assertTrue("Expected Failed for HTTP $code, got $result", result is ShareBatchResult.Failed)
            val failed = result as ShareBatchResult.Failed
            assertEquals(1, failed.uploadedCount)
            assertEquals(code, failed.code)
            assertTrue("HTTP $code must never queue offline", queued.isEmpty())
        }
    }

    @Test
    fun shareBatchUploaderQueuesRemainderOnTransientNetworkAndServerErrors() = runTest {
        val queuedNet = mutableListOf<String>()
        val netResult = ShareBatchUploader.uploadWithOfflineFallback(
            items = listOf("one.pdf", "two.pdf", "three.pdf"),
            uploadItem = { name ->
                if (name == "two.pdf") throw IOException("LAN unreachable")
            },
            queueOffline = {
                queuedNet.addAll(it)
                OfflineQueueOutcome.Queued(it.size)
            },
        )
        assertEquals(ShareBatchResult.QueuedRemainder(uploadedCount = 1, queuedCount = 2), netResult)
        assertEquals(listOf("two.pdf", "three.pdf"), queuedNet)

        val queued503 = mutableListOf<String>()
        val serverResult = ShareBatchUploader.uploadWithOfflineFallback(
            items = listOf("one.pdf", "two.pdf"),
            uploadItem = { throw TonaApiException(503, "Service unavailable") },
            queueOffline = {
                queued503.addAll(it)
                OfflineQueueOutcome.Queued(it.size)
            },
        )
        assertEquals(ShareBatchResult.QueuedRemainder(uploadedCount = 0, queuedCount = 2), serverResult)
        assertEquals(listOf("one.pdf", "two.pdf"), queued503)
    }

    @Test
    fun shareClientClearsSessionAndWorkspaceOnAuthRevocation() = runTest {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val body = """{"error":"bad_token"}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(401, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("share_revoke_ws"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            engine.upsertTodo("Private todo", "today", "Today", "Ops")

            val session = StoredSession(
                serverName = "Home",
                baseUrl = "http://127.0.0.1:${server.address.port}",
                cookieHeader = "tona_app_8667=stale",
                transport = "LAN",
                deviceToken = "revoked-dev-token",
                deviceId = "dev-share",
            )
            val sessionStore = SessionStore(securePrefs = null, uiPrefs = dummyPrefs(), keystoreUnavailable = true)
            sessionStore.saveSession(session)

            val revokedCallbackFired = AtomicBoolean(false)
            val client = ShareBatchUploader.buildClient(
                session = session,
                sessionStore = sessionStore,
                syncEngine = engine,
                onRevoked = { revokedCallbackFired.set(true) },
            )
            val tmpFile = tempFolder.newFile("invoice.pdf").apply { writeBytes(byteArrayOf(1, 2, 3)) }
            val queued = mutableListOf<String>()
            val result = ShareBatchUploader.uploadWithOfflineFallback(
                items = listOf("invoice.pdf"),
                uploadItem = { client.uploadDocumentFile("invoice.pdf", tmpFile) },
                queueOffline = {
                    queued.addAll(it)
                    OfflineQueueOutcome.Queued(it.size)
                },
            )

            assertTrue(result is ShareBatchResult.Failed)
            assertEquals(401, (result as ShareBatchResult.Failed).code)
            assertTrue(revokedCallbackFired.get())
            assertTrue("Revoked share must not queue offline", queued.isEmpty())
            assertNull("Revoked session must be cleared", sessionStore.loadSession())
            assertTrue("Workspace must be wiped on share revocation", engine.snapshot.value.todos.isEmpty())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun inFlightSyncPullAfterClearLocalWorkspaceDoesNotRepopulateStore() = runTest {
        val pullStarted = CompletableDeferred<Unit>()
        val allowPullReturn = CompletableDeferred<Unit>()
        val blockingTransport = object : SyncTransport {
            override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                SyncPushResponse(results = emptyList(), serverCursor = 1L)

            override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse {
                pullStarted.complete(Unit)
                allowPullReturn.await()
                return SyncDeltaResponse(
                    cursor = 42L,
                    epoch = "ep-stale",
                    todos = listOf(CachedTodo(id = "stale-1", title = "Stale task after logout", done = false)),
                )
            }

            override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem =
                DocumentItem(
                    id = "d1",
                    title = filename,
                    filename = filename,
                    folder = "Inbox",
                    date = "2026-04-01",
                    amount = "",
                    pages = 1,
                    summary = "",
                    lineItems = emptyList(),
                )
        }

        val dir = tempFolder.newFolder("sync_gen_race")
        val wsStore = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L)
        val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
        engine.attachTransport(blockingTransport)

        val syncDeferred = async(Dispatchers.Default) { engine.syncNow() }
        // runTest skips virtual time; bound the wait on a real-time dispatcher.
        withContext(Dispatchers.Default) { withTimeout(5_000L) { pullStarted.await() } }

        engine.attachTransport(null)
        engine.clearLocalWorkspace()
        allowPullReturn.complete(Unit)
        withContext(Dispatchers.Default) { withTimeout(5_000L) { syncDeferred.await() } }

        assertTrue("In-memory snapshot must stay empty after clear", engine.snapshot.value.todos.isEmpty())
        assertEquals(0L, engine.snapshot.value.syncCursor)
        val reloaded = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L).load()
        assertTrue("Persisted disk store must stay empty after clear", reloaded.todos.isEmpty())
        assertEquals(0L, reloaded.syncCursor)
    }

    @Test
    fun fetchRemoteSnapshotBailsOutAndCancelsSessionOnAuthRevocation() = runTest {
        val serverCalls = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            serverCalls.incrementAndGet()
            val path = ex.requestURI.path
            val (code, json) = when (path) {
                "/api/devices/info" -> 200 to """{"api_version":1,"min_client_api":1,"capabilities":["sync_v1"]}"""
                "/api/models" -> 200 to """{"models":[{"name":"local-qwen","loaded":true}]}"""
                "/api/todos" -> 401 to """{"error":"signed_out"}"""
                "/api/chats" -> 200 to """{"chats":[{"id":"c1","title":"Should not repopulate"}]}"""
                else -> 401 to """{"error":"bad_token"}"""
            }
            val body = json.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(code, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val dir = tempFolder.newFolder("snapshot_revoke_race")
            val wsStore = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, models = emptyList()))
            val host = SessionHost(
                scope = backgroundScope,
                state = state,
                streamingText = MutableStateFlow(""),
                docPreview = MutableStateFlow(null),
                stringProvider = { "" },
                pairedBannerOf = { n, h -> "$n $h" },
            )
            val session = StoredSession(
                serverName = "Home",
                baseUrl = "http://127.0.0.1:${server.address.port}",
                cookieHeader = "tona_app_8667=active",
                transport = "LAN",
                deviceToken = "revoked-token",
                deviceId = "dev-1",
            )
            val sessionStore = SessionStore(securePrefs = null, uiPrefs = dummyPrefs(), keystoreUnavailable = true)
            sessionStore.saveSession(session)

            val client = TonaRemoteActions.buildClient(
                session = session,
                store = sessionStore,
                state = state,
                syncEngine = engine,
                onRevoked = {
                    host.client = null
                    host.cancelSessionJobs()
                },
            )
            host.client = client
            val neverCompletes = CompletableDeferred<Unit>()
            val backgroundSessionJob = host.launchSession { neverCompletes.await() }

            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)

            assertTrue(state.value.authRevoked)
            assertNull("host.client must be nulled on revocation", host.client)
            assertTrue("Active SessionHost jobs must be cancelled on revocation", backgroundSessionJob.isCancelled)
            assertTrue("UI chats must not be repopulated after revocation", state.value.chats.isEmpty())
            assertTrue("UI models must not be repopulated after revocation", state.value.models.isEmpty())
            assertTrue("Disk snapshot chats must stay empty", engine.snapshot.value.chats.isEmpty())
            assertFalse("Busy flag must be cleared", state.value.isBusy)
        } finally {
            server.stop(0)
        }
    }

    private fun dummyPrefs(): SharedPreferences = Proxy.newProxyInstance(
        SharedPreferences::class.java.classLoader,
        arrayOf(SharedPreferences::class.java),
    ) { _, _, _ -> null } as SharedPreferences
}
