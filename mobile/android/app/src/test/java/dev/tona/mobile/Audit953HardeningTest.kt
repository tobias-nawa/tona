// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.content.SharedPreferences
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.CompatibilityState
import dev.tona.mobile.data.DemoRepository
import dev.tona.mobile.data.ModelOption
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.ParsedPairingUrl
import dev.tona.mobile.data.ServerProfile
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaStateReducers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.lang.reflect.Proxy
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class Audit953HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun uploadOrQueueDocumentDoesNotQueueOnAuthRevocationOrPermanentClientErrors() = runTest {
        val statusCode = AtomicInteger(401)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val code = statusCode.get()
            val errorTag = if (code == 401) "bad_token" else "rejected"
            val body = """{"error":"$errorTag","message":"Rejected HTTP $code"}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(code, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val session = StoredSession(
                serverName = "Home",
                baseUrl = baseUrl,
                cookieHeader = "tona_app_8667=cookie",
                transport = "LAN",
                deviceToken = "revoked-token",
                deviceId = "dev-1",
            )
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("upload_revoke"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            val sessionStore = SessionStore(securePrefs = null, uiPrefs = dummyPrefs(), keystoreUnavailable = true)
            sessionStore.saveSession(session)
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))
            val client = TonaRemoteActions.buildClient(session, sessionStore, state, engine)

            statusCode.set(401)
            TonaRemoteActions.uploadOrQueueDocument(
                client,
                engine,
                state,
                "revoked.pdf",
                "application/pdf",
                byteArrayOf(1, 2, 3),
                "Queued",
            )
            assertTrue("401 revocation must set authRevoked", state.value.authRevoked)
            assertTrue("401 revocation must not queue upload", engine.snapshot.value.pendingUploads.isEmpty())

            for (code in listOf(400, 403, 413, 415, 422)) {
                val permStore = OfflineWorkspaceStore(tempFolder.newFolder("upload_perm_$code"), coalesceDelayMs = 0L)
                val permEngine = SyncEngine(permStore, StaticConnectivityObserver(true))
                val permState = MutableStateFlow(TonaUiState(showOnboarding = false))
                val permClient = TonaClient(baseUrl = baseUrl, cookieHeader = "tona_app_8667=cookie")
                statusCode.set(code)

                TonaRemoteActions.uploadOrQueueDocument(
                    permClient,
                    permEngine,
                    permState,
                    "doc-$code.pdf",
                    "application/pdf",
                    byteArrayOf(1, 2, 3),
                    "Queued",
                )
                assertTrue("HTTP $code must not queue upload", permEngine.snapshot.value.pendingUploads.isEmpty())
                assertEquals("Rejected HTTP $code", permState.value.errorMessage)
            }

            val transientStore = OfflineWorkspaceStore(tempFolder.newFolder("upload_503"), coalesceDelayMs = 0L)
            val transientEngine = SyncEngine(transientStore, StaticConnectivityObserver(true))
            val transientState = MutableStateFlow(TonaUiState(showOnboarding = false))
            val transientClient = TonaClient(baseUrl = baseUrl, cookieHeader = "tona_app_8667=cookie")
            statusCode.set(503)
            TonaRemoteActions.uploadOrQueueDocument(
                transientClient,
                transientEngine,
                transientState,
                "transient.pdf",
                "application/pdf",
                byteArrayOf(1, 2, 3),
                "Queued",
            )
            assertEquals("HTTP 503 should still queue offline", 1, transientEngine.snapshot.value.pendingUploads.size)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun sessionTransitionsResetFolderFiltersOfflineOverrideAndWorkspaceState() = runTest {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/pair/exchange") { ex ->
            val body = """{"device_token":"tok-new","device_id":"dev-new"}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.responseHeaders.add("Set-Cookie", "tona_app_8667=fresh; Path=/")
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.createContext("/") { ex ->
            val body = """{"error":"bad_token"}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(401, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val dirtyState = TonaUiState(
                showOnboarding = false,
                selectedDocFolder = "Taxes",
                activeTodoId = "todo-1",
                activeDocId = "doc-1",
                activeNoteId = "note-1",
                canvasOpen = true,
                compatibility = CompatibilityState.ServerUpdateRequired(serverVersion = "0.1", serverApi = 0),
                searchQuery = "invoice",
                isStreaming = true,
                models = listOf(ModelOption("m1", "Custom Model", loaded = true)),
                server = ServerProfile("Old", "http://127.0.0.1:9999", "127.0.0.1:9999", "LAN"),
            )

            // 1. signOutAndClear resets workspace fields and clears manual offline override.
            val signOutEngine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("reset_signout"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
            )
            signOutEngine.setOfflineOverride(true)
            assertFalse(signOutEngine.isOnline())
            val signOutState = MutableStateFlow(dirtyState)
            val store = SessionStore(securePrefs = null, uiPrefs = dummyPrefs(), keystoreUnavailable = true)
            TonaRemoteActions.signOutAndClear(null, false, signOutEngine, store, signOutState, "Signed out")
            assertResetWorkspaceState(signOutState.value, expectEmptyModels = true)
            assertTrue("Manual offline override must reset on sign-out", signOutEngine.isOnline())

            // 2. completePairing onto a new host resets workspace fields and clears manual offline override.
            val pairEngine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("reset_pair"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
            )
            pairEngine.setOfflineOverride(true)
            val pairState = MutableStateFlow(dirtyState)
            val info = ParsedPairingUrl(
                baseUrl = "http://127.0.0.1:${server.address.port}",
                host = "127.0.0.1",
                port = server.address.port,
                isHttps = false,
                token = "pair-token-123",
            )
            val cfg = TonaRemoteActions.PairingConfig(info, "New Host", "QR", "KS", "Fail") { n, h -> "$n $h" }
            val paired = TonaRemoteActions.completePairing(cfg, store, pairEngine, pairState)
            assertNotNull(paired)
            assertResetWorkspaceState(pairState.value, expectEmptyModels = true)
            assertTrue("Manual offline override must reset on pairing", pairEngine.isOnline())

            // 3. onAuthRevoked resets workspace fields and clears manual offline override.
            pairEngine.setOfflineOverride(true)
            pairState.value = dirtyState
            val revokedSession = StoredSession(
                serverName = "New Host",
                baseUrl = "http://127.0.0.1:${server.address.port}",
                cookieHeader = "tona_app_8667=stale",
                transport = "LAN",
                deviceToken = "revoked-token",
                deviceId = "dev-new",
            )
            val revokedClient = TonaRemoteActions.buildClient(revokedSession, store, pairState, pairEngine)
            runCatching { revokedClient.listTodos() }
            assertTrue(pairState.value.authRevoked)
            assertResetWorkspaceState(pairState.value, expectEmptyModels = true)
            assertTrue("Manual offline override must reset on auth revocation", pairEngine.isOnline())

            // 4. applySeededWorkspace (Demo Mode) resets folder/streaming/active IDs while keeping demo models.
            val demoState = MutableStateFlow(dirtyState)
            TonaStateReducers.applySeededWorkspace(
                demoState,
                pairEngine,
                offlineDemo = true,
                server = ServerProfile("Demo", "", "", "Demo"),
            )
            assertResetWorkspaceState(demoState.value, expectEmptyModels = false)
            assertEquals(DemoRepository.demoModels, demoState.value.models)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun streamMessageCancellationImmediatelyAbortsBlockedHttpStream() = runBlocking {
        val releaseServer = CountDownLatch(1)
        val firstChunkReceived = CompletableDeferred<String>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/chats/c-stall/messages") { ex ->
            ex.responseHeaders.add("Content-Type", "text/event-stream")
            ex.sendResponseHeaders(200, 0)
            val out = ex.responseBody
            out.write("event: delta\ndata: {\"text\":\"hello\"}\n\n".toByteArray(Charsets.UTF_8))
            out.flush()
            releaseServer.await(15, TimeUnit.SECONDS)
            runCatching { out.close() }
        }
        server.start()
        try {
            val client = TonaClient(baseUrl = "http://127.0.0.1:${server.address.port}")
            var caughtCancellation = false
            val job = launch(Dispatchers.Default) {
                try {
                    client.streamMessage("c-stall", "hi") { snapshot ->
                        if (snapshot.contains("hello")) firstChunkReceived.complete(snapshot)
                    }
                } catch (_: CancellationException) {
                    caughtCancellation = true
                    throw CancellationException("propagated")
                }
            }
            val received = withTimeout(3_000L) { firstChunkReceived.await() }
            assertEquals("hello", received)

            withTimeout(2_000L) {
                job.cancelAndJoin()
            }
            assertTrue("Cancelling stalled stream must propagate CancellationException", caughtCancellation)
        } finally {
            releaseServer.countDown()
            server.stop(0)
        }
    }

    @Test
    fun switchingOrStartingNewChatCancelsActiveStream() = runBlocking {
        val releaseServer = CountDownLatch(1)
        val streamStarted = CompletableDeferred<Unit>()
        val executor = Executors.newCachedThreadPool()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.executor = executor
        server.createContext("/api/chats/c1/messages") { ex ->
            ex.responseHeaders.add("Content-Type", "text/event-stream")
            ex.sendResponseHeaders(200, 0)
            val out = ex.responseBody
            out.write("event: delta\ndata: {\"text\":\"partial\"}\n\n".toByteArray(Charsets.UTF_8))
            out.flush()
            streamStarted.complete(Unit)
            releaseServer.await(15, TimeUnit.SECONDS)
            runCatching { out.close() }
        }
        server.createContext("/api/chats/c2") { ex ->
            val body = """{"id":"c2","title":"Second","messages":[]}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        val testScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("chat_switch_stream"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
            )
            val chats = listOf(
                ChatThread("c1", "First", "today", "Now", listOf(ChatMessage("m1", "user", "hi")), emptyList()),
                ChatThread("c2", "Second", "today", "Now", emptyList(), emptyList()),
            )
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = chats, activeChatId = "c1"))
            val streamingText = MutableStateFlow("")
            val host = SessionHost(
                scope = testScope,
                state = state,
                streamingText = streamingText,
                docPreview = MutableStateFlow(null),
                stringProvider = { "" },
                pairedBannerOf = { n, h -> "$n $h" },
            )
            host.client = TonaClient(baseUrl = "http://127.0.0.1:${server.address.port}")
            val workspace = WorkspaceCoordinator(host, engine, onSyncNow = {})
            val nav = NavigationCoordinator(host, engine, onCancelStream = { workspace.cancelActiveStream() })

            workspace.sendChatMessage("Stream this")
            withTimeout(3_000L) { streamStarted.await() }
            assertTrue(state.value.isStreaming)

            nav.selectChat("c2")
            assertEquals("c2", state.value.activeChatId)
            assertFalse("Switching chat must clear isStreaming", state.value.isStreaming)
            assertEquals("", streamingText.value)

            nav.startNewChat()
            assertNull(state.value.activeChatId)
            assertFalse(state.value.isStreaming)
            host.cancelSessionJobs()
        } finally {
            releaseServer.countDown()
            testScope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
            executor.shutdownNow()
        }
    }

    private fun assertResetWorkspaceState(state: TonaUiState, expectEmptyModels: Boolean) {
        assertEquals("all", state.selectedDocFolder)
        assertNull(state.activeTodoId)
        assertNull(state.activeDocId)
        assertNull(state.activeNoteId)
        assertFalse(state.canvasOpen)
        assertEquals(CompatibilityState.Unknown, state.compatibility)
        assertEquals("", state.searchQuery)
        assertFalse(state.isStreaming)
        if (expectEmptyModels) {
            assertTrue("Expected empty models after session reset", state.models.isEmpty())
        }
    }

    private fun dummyPrefs(): SharedPreferences = Proxy.newProxyInstance(
        SharedPreferences::class.java.classLoader,
        arrayOf(SharedPreferences::class.java),
    ) { _, _, _ -> null } as SharedPreferences
}
