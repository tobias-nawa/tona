// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.content.SharedPreferences
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.LocalScopeExcludedException
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.ShareUriValidator
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncWireMappers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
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
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class Audit1064HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun shareUriValidatorBlocksUserInfoOwnAuthorityAndInvalidPrefixes() {
        val own = "com.tobiasnawa.tona.mobile"
        assertFalse(ShareUriValidator.isAllowedUri("content", "0@$own", own))
        assertFalse(ShareUriValidator.isAllowedUri("content", "0@$own.fileprovider", own))
        assertFalse(ShareUriValidator.isAllowedUri("content", "10@$own.fileprovider", own))
        assertFalse(ShareUriValidator.isAllowedUri("content", "@$own", own))
        assertFalse(ShareUriValidator.isAllowedUri("content", "@media", own))
        assertFalse(ShareUriValidator.isAllowedUri("content", "foo@media", own))
        assertFalse(ShareUriValidator.isAllowedUri("content", "10@", own))
        assertFalse(ShareUriValidator.isAllowedUri("content", "0@10@media", own))
        assertFalse(ShareUriValidator.isAllowedUri("content", "0@$own:80", own))
        assertFalse(ShareUriValidator.isAllowedUri("content", "$own:80", own))
        assertTrue(ShareUriValidator.isAllowedUri("content", "10@media", own))
        assertTrue(ShareUriValidator.isAllowedUri("content", "0@com.android.providers.downloads.documents", own))
        assertTrue(ShareUriValidator.isAllowedUri("content", "com.android.providers.downloads.documents", own))
    }

    @Test
    fun staleClientRefreshAndRevocationCannotOverwriteOrWipeServerBSession() = runBlocking {
        val serverA = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val refreshMode = AtomicBoolean(true)
        serverA.createContext("/api/auth") { ex ->
            val (code, body, cookie) = if (refreshMode.get()) {
                Triple(200, """{"device_token":"tok-a-rotated","device_id":"dev-a"}""", "tona_app_8667=fresh-a; Path=/")
            } else {
                Triple(401, """{"error":"bad_token"}""", null)
            }
            ex.responseHeaders.add("Content-Type", "application/json")
            if (cookie != null) ex.responseHeaders.add("Set-Cookie", cookie)
            val bytes = body.toByteArray(Charsets.UTF_8)
            ex.sendResponseHeaders(code, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        serverA.createContext("/api/models") { ex ->
            val isRefreshed = ex.requestHeaders.getFirst("Cookie") == "tona_app_8667=fresh-a"
            val code = if (isRefreshed) 200 else 401
            val body = if (isRefreshed) """{"models":[]}""" else """{"error":"expired"}"""
            val bytes = body.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(code, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        serverA.start()
        try {
            val baseA = "http://127.0.0.1:${serverA.address.port}"
            val sessionA = StoredSession("Server A", baseA, "tona_app_8667=old-a", "LAN", "tok-a", "dev-a")
            val sessionB = StoredSession("Server B", "http://127.0.0.1:9999", "tona_app_8667=live-b", "LAN", "tok-b", "dev-b")
            val store = SessionStore(securePrefs = null, uiPrefs = dummyPrefs(), keystoreUnavailable = true)
            store.saveSession(sessionB)

            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("cas_ws"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
            )
            engine.seedWorkspace(
                listOf(TodoItem(id = "todo-b", title = "Server B Task", done = false, due = "", bucket = "today", listName = "General")),
                emptyList(),
                emptyList(),
                emptyList(),
            )
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))

            // 1. Stale Server A refresh must not overwrite Server B in SessionStore.
            val staleAppClient = TonaRemoteActions.buildClient(sessionA, store, state, engine)
            runCatching { staleAppClient.listModels() }
            assertEquals("Server B", store.loadSession()?.serverName)
            assertEquals("tok-b", store.loadSession()?.deviceToken)
            assertEquals("dev-b", store.loadSession()?.deviceId)

            // 2. Stale Server A 401 revocation must not wipe Server B Keystore or SyncEngine.
            refreshMode.set(false)
            val staleRevokeClient = TonaRemoteActions.buildClient(sessionA, store, state, engine)
            runCatching { staleRevokeClient.listModels() }
            assertEquals("Server B", store.loadSession()?.serverName)
            assertFalse(state.value.authRevoked)
            assertEquals(listOf("todo-b"), engine.visibleTodos().map { it.id })

            // 3. Stale ShareBatchUploader client and wipeSessionAndWorkspace must not touch Server B.
            val shareRevokedFired = AtomicBoolean(false)
            val staleShareClient = ShareBatchUploader.buildClient(sessionA, store, engine) { shareRevokedFired.set(true) }
            runCatching { staleShareClient.listModels() }
            ShareBatchUploader.wipeSessionAndWorkspace(store, engine, expectedSession = sessionA) {
                shareRevokedFired.set(true)
            }
            assertFalse(shareRevokedFired.get())
            assertEquals("Server B", store.loadSession()?.serverName)
            assertEquals(listOf("todo-b"), engine.visibleTodos().map { it.id })
        } finally {
            serverA.stop(0)
        }
    }

    @Test
    fun silentDeviceReauthCancelsImmediatelyOnDetachWithoutFiringCallbacks() = runBlocking {
        val authStarted = CompletableDeferred<Unit>()
        val releaseAuth = CountDownLatch(1)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/models") { ex ->
            val bytes = """{"error":"expired"}""".toByteArray(Charsets.UTF_8)
            ex.sendResponseHeaders(401, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.createContext("/api/auth") { ex ->
            authStarted.complete(Unit)
            releaseAuth.await(15, TimeUnit.SECONDS)
            val bytes = """{"device_token":"tok-new","device_id":"dev-1"}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Set-Cookie", "tona_app_8667=new; Path=/")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.start()
        try {
            val refreshedFired = AtomicBoolean(false)
            val revokedFired = AtomicBoolean(false)
            val client = TonaClient(
                baseUrl = "http://127.0.0.1:${server.address.port}",
                cookieHeader = "tona_app_8667=old",
                deviceToken = "tok-old",
                deviceId = "dev-1",
                onSessionRefreshed = { refreshedFired.set(true) },
                onAuthRevoked = { revokedFired.set(true) },
            )
            val outcome = CompletableDeferred<Throwable?>()
            val job = launch(Dispatchers.Default) {
                try {
                    client.listModels()
                    outcome.complete(null)
                } catch (err: Throwable) {
                    outcome.complete(err)
                }
            }
            withTimeout(5_000L) { authStarted.await() }
            client.detach()
            val caught = withTimeout(3_000L) { outcome.await() }
            withTimeout(5_000L) { job.join() }
            assertTrue("Expected CancellationException after detach, got $caught", caught is CancellationException)
            assertFalse("Detached client must not fire onSessionRefreshed", refreshedFired.get())
            assertFalse("Detached client must not fire onAuthRevoked", revokedFired.get())
        } finally {
            releaseAuth.countDown()
            server.stop(0)
        }
    }

    @Test
    fun serverSwitchCancelsInFlightServerAJobsAndBlocksCrossServerContamination() = runBlocking {
        val serverARequestStarted = CompletableDeferred<Unit>()
        val releaseServerA = CountDownLatch(1)
        val serverA = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        serverA.createContext("/") { ex ->
            serverARequestStarted.complete(Unit)
            releaseServerA.await(15, TimeUnit.SECONDS)
            val body = """{"todos":[{"id":"a-1","title":"Server A secret"}]}"""
            val bytes = body.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        val serverB = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        serverB.createContext("/api/pair/exchange") { ex ->
            val bytes = """{"device_token":"tok-b","device_id":"dev-b"}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.responseHeaders.add("Set-Cookie", "tona_app_8667=cookie-b; Path=/")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        serverA.start()
        serverB.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val baseA = "http://127.0.0.1:${serverA.address.port}"
            val baseB = "http://127.0.0.1:${serverB.address.port}"
            val store = SessionStore(securePrefs = null, uiPrefs = dummyPrefs(), keystoreUnavailable = true)
            val sessionA = StoredSession("Server A", baseA, "tona_app_8667=cookie-a", "LAN", "tok-a", "dev-a")
            store.saveSession(sessionA)
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("switch_ws"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
            )
            engine.seedWorkspace(
                listOf(TodoItem(id = "a-old", title = "Old A Task", done = false, due = "", bucket = "today", listName = "General")),
                emptyList(),
                emptyList(),
                emptyList(),
            )
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))
            val host = SessionHost(
                scope = scope,
                state = state,
                streamingText = MutableStateFlow(""),
                docPreview = MutableStateFlow(null),
                stringProvider = { "" },
                pairedBannerOf = { n, h -> "$n $h" },
            )
            val auth = AuthCoordinator(host, store, engine, enableNsdDiscovery = false, discoverServers = { emptyFlow() })
            val clientA = TonaRemoteActions.buildClientForHost(sessionA, host, store, engine) {}
            host.replaceClient(clientA)
            engine.attachTransport(clientA)
            val genA = engine.currentTransportGeneration()

            val inFlightJob = host.launchSession {
                TonaRemoteActions.fetchRemoteSnapshot(clientA, engine, state)
            }
            withTimeout(5_000L) { serverARequestStarted.await() }

            val pairedDone = CompletableDeferred<Unit>()
            val testToken = "a".repeat(16)
            auth.pairWithUrl("$baseB#token=$testToken", displayName = "Server B") {
                pairedDone.complete(Unit)
            }
            withTimeout(5_000L) { pairedDone.await() }
            releaseServerA.countDown()
            withTimeout(5_000L) { inFlightJob.join() }

            assertTrue("In-flight Server A session job must be cancelled on switch", inFlightJob.isCancelled)
            assertTrue("Outgoing Server A client must be detached", clientA.isDetached())
            assertNotNull("Server B client must be active", host.client)
            assertEquals("Server B", store.loadSession()?.serverName)
            assertTrue("Server A cached todos must be cleared on switch", engine.visibleTodos().isEmpty())

            // Direct stale cache writes using Server A's generation must be rejected by SyncEngine.
            val wroteStale = engine.mergeRemoteRefresh(
                todos = listOf(TodoItem(id = "a-late", title = "Late A", done = false, due = "", bucket = "today", listName = "General")),
                notes = emptyList(),
                documents = emptyList(),
                chats = emptyList(),
                expectedGeneration = genA,
            )
            assertFalse("Stale generation mergeRemoteRefresh must be dropped", wroteStale)
            assertTrue(engine.visibleTodos().isEmpty())
        } finally {
            releaseServerA.countDown()
            scope.coroutineContext[Job]?.cancelAndJoin()
            serverA.stop(0)
            serverB.stop(0)
        }
    }

    @Test
    fun localScopeEnforcedAcrossDetailFetchesSyncPullAndMappers() = runBlocking {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/documents/doc-secret") { ex ->
            val bytes = """{"document":{"id":"doc-secret","title":"Salary","orig_name":"salary.pdf","scope":"local"}}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.createContext("/api/notes/page") { ex ->
            val bytes = """{"path":"Private/Diary.md","text":"Top secret","rev":"r2","sync_rev":2,"scope":"local"}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.start()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val client = TonaClient(baseUrl = baseUrl, cookieHeader = "tona_app_8667=ok")
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("local_scope_ws"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
            )
            val cachedDoc = DocumentItem(
                id = "doc-secret",
                title = "Salary",
                filename = "salary.pdf",
                folder = "Inbox",
                date = "2026-01-01",
                amount = "1 pp",
                pages = 1,
                summary = "Confidential",
                lineItems = emptyList(),
            )
            val cachedNote = NoteItem(
                id = "Private/Diary.md",
                path = "Private/Diary.md",
                title = "Diary",
                updated = "recent",
                rev = "r1",
                versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "old", true)),
            )
            engine.seedWorkspace(
                todos = listOf(TodoItem("todo-secret", "Local task", false, "", "today", "General")),
                notes = listOf(cachedNote),
                documents = listOf(cachedDoc),
                chats = listOf(ChatThread("chat-secret", "Private chat", "today", "10:00", emptyList(), emptyList())),
            )
            val state = MutableStateFlow(
                TonaUiState(
                    showOnboarding = false,
                    documents = listOf(cachedDoc),
                    activeDocId = "doc-secret",
                    notes = listOf(cachedNote),
                    activeNoteId = "Private/Diary.md",
                ),
            )

            // 1. Direct document detail fetch rejects scope=local and evicts cached copy.
            assertNull(client.getDocument("doc-secret"))
            TonaRemoteActions.loadDocumentDetailAndCache(client, engine, "doc-secret", state)
            assertTrue(engine.visibleDocuments().isEmpty())
            assertTrue(state.value.documents.isEmpty())
            assertNull(state.value.activeDocId)

            // 2. Direct note detail fetch rejects scope=local and evicts cached copy.
            var threwLocal = false
            try {
                client.loadNoteDetail(cachedNote)
            } catch (_: LocalScopeExcludedException) {
                threwLocal = true
            }
            assertTrue(threwLocal)
            TonaRemoteActions.loadNoteDetailAndCache(client, engine, cachedNote, state)
            assertTrue(engine.visibleNotes().isEmpty())
            assertTrue(state.value.notes.isEmpty())
            assertNull(state.value.activeNoteId)

            // 3. SyncWireMappers turns scope=local items into tombstones that evict cached entities.
            val deltaJson = TonaJsonMappers.parseObject(
                """
                {
                  "protocol_version": 1,
                  "cursor": 5,
                  "epoch": "ep-1",
                  "todos": [
                    {"id": "todo-secret", "title": "Secret", "done": false, "scope": "local"},
                    {"id": "todo-shared", "title": "Shared", "done": false, "scope": "shared"}
                  ],
                  "notes": [
                    {"path": "Private/Diary.md", "rev": 3, "scope": "local"},
                    {"path": "Public/Plan.md", "rev": 1, "scope": "shared"}
                  ],
                  "documents": [
                    {"id": "doc-secret", "title": "Salary", "scope": "local"},
                    {"id": "doc-shared", "title": "Invoice", "orig_name": "inv.pdf", "scope": "shared"}
                  ],
                  "chats": [
                    {"id": "chat-secret", "title": "Private", "scope": "local"},
                    {"id": "chat-shared", "title": "Shared", "scope": "shared"}
                  ]
                }
                """.trimIndent(),
            )
            val delta = SyncWireMappers.parseDeltaResponse(deltaJson)
            assertTrue(delta.documents.first { it.id == "doc-secret" }.deleted)
            assertTrue(delta.notes.first { it.path == "Private/Diary.md" }.deleted)
            assertNotNull(delta.todos.first { it.id == "todo-secret" }.deletedAt)
            assertTrue(delta.chats.first { it.id == "chat-secret" }.deleted)

            // 4. TonaJsonMappers filters local-scope todos, chat list, chat detail messages/citations, and search hits.
            val todos = TonaJsonMappers.parseTodos(
                TonaJsonMappers.parseObject(
                    """{"todos":[{"id":"t1","title":"Private","scope":"local"},{"id":"t2","title":"Public","scope":"shared"}]}""",
                ),
            )
            assertEquals(listOf("t2"), todos.map { it.id })

            val chatDetail = TonaJsonMappers.parseChatDetail(
                TonaJsonMappers.parseObject(
                    """
                    {
                      "id": "c1",
                      "title": "Thread",
                      "messages": [
                        {"role": "user", "content": "Private prompt", "scope": "local"},
                        {
                          "role": "assistant",
                          "content": "Public answer",
                          "citations": [
                            {"id": "doc-local", "title": "Local", "scope": "local"},
                            {"id": "doc-pub", "title": "Public", "scope": "shared"}
                          ]
                        }
                      ]
                    }
                    """.trimIndent(),
                ),
            )
            assertEquals(1, chatDetail.messages.size)
            assertEquals("Public answer", chatDetail.messages.single().text)
            assertEquals(listOf("doc-pub"), chatDetail.messages.single().sources.map { it.docId })
        } finally {
            server.stop(0)
        }
    }

    private fun dummyPrefs(): SharedPreferences = Proxy.newProxyInstance(
        SharedPreferences::class.java.classLoader,
        arrayOf(SharedPreferences::class.java),
    ) { _, _, _ -> null } as SharedPreferences
}
