// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.content.SharedPreferences
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.ParsedPairingUrl
import dev.tona.mobile.data.ServerProfile
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaStateReducers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.CachedChat
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.WorkspaceSnapshot
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.lang.reflect.Proxy
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicBoolean

class Audit866Wave5Test {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun completePairingResetsWorkspaceAndOutboxWhenPreviousBaseUrlIsEmpty() = runTest {
        val server = startLocalServer { path, _ ->
            when (path) {
                "/api/pair/exchange" ->
                    """{"device_token":"tona_dev_1","device_id":"dev-1"}"""
                else -> "{}"
            }
        }
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("pair_empty_prev"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            engine.upsertTodo("Demo leftover task", "today", "Today", "General")
            assertEquals(1, engine.snapshot.value.todos.size)
            assertEquals(1, engine.snapshot.value.outbox.size)

            // Cold-start after demo or revoked session: offlineDemo=false, previousBaseUrl=""
            val state = MutableStateFlow(
                TonaUiState(
                    isInitializing = false,
                    showOnboarding = true,
                    offlineDemo = false,
                    server = ServerProfile("Unpaired", "", "", "LAN"),
                ),
            )
            val dummyPrefs = Proxy.newProxyInstance(
                SharedPreferences::class.java.classLoader,
                arrayOf(SharedPreferences::class.java),
            ) { _, _, _ -> null } as SharedPreferences
            val sessionStore = SessionStore(securePrefs = null, uiPrefs = dummyPrefs, keystoreUnavailable = true)
            val info = ParsedPairingUrl(
                baseUrl = baseUrl,
                host = "127.0.0.1",
                port = server.address.port,
                isHttps = false,
                token = "a1b2".repeat(4),
            )
            val config = TonaRemoteActions.PairingConfig(
                info = info,
                displayName = "Desk",
                qrHint = "Scan QR",
                keystoreNotice = "Memory only",
                connectionFailed = "Failed",
                pairedBannerOf = { n, h -> "$n $h" },
            )
            val client = TonaRemoteActions.completePairing(config, sessionStore, engine, state)
            assertNotNull(client)
            assertTrue("Leftover todos must be wiped on pairing with empty previousBaseUrl", engine.snapshot.value.todos.isEmpty())
            assertTrue("Leftover outbox must be wiped on pairing with empty previousBaseUrl", engine.snapshot.value.outbox.isEmpty())

            // Re-pairing the same host (even with different case) preserves the workspace.
            engine.upsertTodo("Real host task", "today", "Today", "General")
            val sameHostUpper = info.copy(baseUrl = baseUrl.uppercase())
            val sameHostClient = TonaRemoteActions.completePairing(
                config.copy(info = sameHostUpper),
                sessionStore,
                engine,
                state,
            )
            assertNotNull(sameHostClient)
            assertEquals(1, engine.snapshot.value.todos.size)
            assertEquals("Real host task", engine.snapshot.value.todos.single().title)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun loadNoteDetailReversesNewestFirstVersionsAndAppendsCurrent() = runTest {
        val server = startLocalServer { path, _ ->
            when (path) {
                "/api/notes/page" ->
                    """{"path":"ops/plan.md","text":"Current body","rev":"rev-4","sync_rev":4}"""
                "/api/notes/versions" -> """
                    {
                      "versions": [
                        {"id": "300", "time": "2026-04-03T12:00:00Z", "size": 30},
                        {"id": "200", "time": "2026-04-02T12:00:00Z", "size": 20},
                        {"id": "100", "time": "2026-04-01T12:00:00Z", "size": 10}
                      ]
                    }
                """.trimIndent()
                else -> "{}"
            }
        }
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val seed = NoteItem("ops/plan.md", "ops/plan.md", "Plan", "Today", versions = emptyList())
            val detailed = client.loadNoteDetail(seed)

            assertEquals(listOf("100", "200", "300", "current"), detailed.versions.map { it.id })
            assertEquals("v1 · 2026-04-01", detailed.versions[0].label)
            assertEquals("v2 · 2026-04-02", detailed.versions[1].label)
            assertEquals("v3 · 2026-04-03", detailed.versions[2].label)
            assertEquals(CachedNote.LABEL_CURRENT, detailed.versions[3].label)
            assertFalse(detailed.versions[0].loaded)
            assertTrue(detailed.versions[3].loaded)
            assertEquals("Current body", detailed.versions[3].body)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun newChatStreamAndSelectChatHydrationSurviveBackgroundSnapshotMerge() = runTest {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/chats") { ex ->
            val path = ex.requestURI.path
            val method = ex.requestMethod
            if (path == "/api/chats" && method == "POST") {
                respondJson(ex, """{"id":"c-new","title":"Budget Q2","updated":"2026-04-12T10:00:00Z","messages":[]}""")
            } else if (path == "/api/chats/c-new/messages" && method == "POST") {
                val sse = "event: delta\ndata: {\"text\":\"Done\"}\n\nevent: done\ndata: {}\n\n"
                val bytes = sse.toByteArray(Charsets.UTF_8)
                ex.responseHeaders.add("Content-Type", "text/event-stream")
                ex.sendResponseHeaders(200, bytes.size.toLong())
                ex.responseBody.use { it.write(bytes) }
            } else if (path == "/api/chats/c-new/canvas" || path == "/api/chats/c-old/canvas") {
                respondJson(ex, """{"widgets":[]}""")
            } else if (path == "/api/chats/c-new") {
                respondJson(
                    ex,
                    """{"id":"c-new","title":"Budget Q2","updated":"2026-04-12T10:01:00Z","messages":[{"role":"user","content":"Plan Q2"},{"role":"assistant","content":"Done"}]}""",
                )
            } else if (path == "/api/chats/c-old") {
                respondJson(
                    ex,
                    """{"id":"c-old","title":"Old Thread","updated":"2026-04-11T09:00:00Z","messages":[{"role":"user","content":"Hello old"}]}""",
                )
            } else {
                respondJson(ex, "{}")
            }
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("chat_cache_ws"), coalesceDelayMs = 0L)
            wsStore.save(
                WorkspaceSnapshot(
                    syncCursor = 10L,
                    chats = listOf(CachedChat(id = "c-old", title = "Old Thread", updated = "09:00", messages = emptyList())),
                ),
            )
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            engine.ensureLoaded()
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val state = MutableStateFlow(
                TonaUiState(
                    showOnboarding = false,
                    chats = engine.visibleChats(),
                    activeChatId = null,
                ),
            )
            val streamingText = MutableStateFlow("")

            TonaRemoteActions.streamLiveMessage(client, engine, "Plan Q2", state, streamingText)
            assertEquals("c-new", state.value.activeChatId)

            // Trigger an unrelated SyncEngine write so snapshot emits with authoritative cursor.
            engine.upsertTodo("Unrelated todo", "today", "Today", "General")
            val merged = TonaRemoteActions.mergeSnapshotIntoUiState(state.value, engine.snapshot.value, engine)
            val newChat = merged.chats.firstOrNull { it.id == "c-new" }
            assertNotNull("Newly created chat must survive background snapshot emission", newChat)
            assertEquals(2, newChat!!.messages.size)
            assertEquals("Done", newChat.messages[1].text)

            // Hydrating an existing chat via NavigationCoordinator.selectChat must also cache its messages.
            val host = SessionHost(scope, state, streamingText, MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.client = client
            val nav = NavigationCoordinator(host, engine)
            nav.selectChat("c-old")
            waitUntil {
                engine.visibleChats().firstOrNull { it.id == "c-old" }?.messages?.isNotEmpty() == true
            }
            val cachedOld = engine.visibleChats().first { it.id == "c-old" }
            assertEquals(listOf("Hello old"), cachedOld.messages.map { it.text })
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun fetchRemoteSnapshotPreservesActiveChatAndFallsBackWhenDeleted() = runTest {
        val c1 = ChatThread("c1", "First", "today", "10:00", emptyList(), emptyList())
        val c2 = ChatThread("c2", "Second", "today", "09:00", emptyList(), emptyList())
        assertEquals("c2", TonaStateReducers.resolveActiveChatId("c2", listOf(c1, c2), isStreaming = false))
        assertEquals("c1", TonaStateReducers.resolveActiveChatId("c2", listOf(c1), isStreaming = false))
        assertEquals("c-stream", TonaStateReducers.resolveActiveChatId("c-stream", listOf(c1), isStreaming = true))
        assertEquals("c1", TonaStateReducers.resolveActiveChatId(null, listOf(c1, c2), isStreaming = false))

        val includeSecond = AtomicBoolean(true)
        val server = startLocalServer { path, _ ->
            when (path) {
                "/api/devices/info" -> """{"api_version":1,"min_client_api":1,"capabilities":["sync_v1"]}"""
                "/api/sync" -> if (includeSecond.get()) {
                    """{"protocol_version":1,"cursor":2,"epoch":"ep-1","chats":[{"id":"c1","title":"First"},{"id":"c2","title":"Second"}]}"""
                } else {
                    """{"protocol_version":1,"cursor":3,"epoch":"ep-1","chats":[{"id":"c2","deleted":true}]}"""
                }
                "/api/models" -> """{"models":[{"id":"m1","name":"Ornith","state":"loaded"}]}"""
                "/api/chats" -> if (includeSecond.get()) {
                    """{"chats":[{"id":"c1","title":"First"},{"id":"c2","title":"Second"}]}"""
                } else {
                    """{"chats":[{"id":"c1","title":"First"}]}"""
                }
                "/api/chats/c1" -> """{"id":"c1","title":"First","messages":[{"role":"user","content":"Msg 1"}]}"""
                "/api/chats/c2" -> """{"id":"c2","title":"Second","messages":[{"role":"user","content":"Msg 2"}]}"""
                "/api/chats/c1/canvas", "/api/chats/c2/canvas" -> """{"widgets":[]}"""
                "/api/todos" -> """{"todos":[]}"""
                "/api/documents" -> """{"documents":[]}"""
                "/api/notes" -> """{"tree":[]}"""
                else -> "{}"
            }
        }
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("refresh_active_ws"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            engine.attachTransport(client)
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(c1, c2), activeChatId = "c2"))

            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertEquals("Active chat c2 must stay selected across refresh", "c2", state.value.activeChatId)
            assertEquals(listOf("Msg 2"), state.value.activeChat?.messages?.map { it.text })

            includeSecond.set(false)
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertEquals("Deleted active chat must fall back to first chat", "c1", state.value.activeChatId)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun moveTodoUsesVisibleSectionSiblingsAcrossFilteredGroups() = runTest {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("todo_siblings_ws"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(false))
            val t3 = engine.upsertTodo("Today second", "today", "Today", "Work")
            val t2 = engine.upsertTodo("Upcoming interleaved", "week", "Next week", "Work")
            val t1 = engine.upsertTodo("Today first", "today", "Today", "Work")
            // Order is now t1 (today), t2 (week), t3 (today).
            assertEquals(listOf(t1.id, t2.id, t3.id), engine.visibleTodos().map { it.id })

            val state = MutableStateFlow(TonaUiState(showOnboarding = false, todos = engine.visibleTodos()))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            val coordinator = WorkspaceCoordinator(host, engine, onSyncNow = {})

            // Move t3 up within the visible Today section [t1, t3], skipping interleaved week todo t2.
            coordinator.moveTodo(t3.id, moveUp = true, siblingIds = listOf(t1.id, t3.id))
            waitUntil {
                engine.visibleTodos().filter { it.bucket == "today" }.map { it.id } == listOf(t3.id, t1.id)
            }
            assertEquals(listOf(t3.id, t1.id), engine.visibleTodos().filter { it.bucket == "today" }.map { it.id })

            // Move t3 back down within [t3, t1].
            coordinator.moveTodo(t3.id, moveUp = false, siblingIds = listOf(t3.id, t1.id))
            waitUntil {
                engine.visibleTodos().filter { it.bucket == "today" }.map { it.id } == listOf(t1.id, t3.id)
            }
            assertEquals(listOf(t1.id, t3.id), engine.visibleTodos().filter { it.bucket == "today" }.map { it.id })
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }

    private fun respondJson(ex: com.sun.net.httpserver.HttpExchange, json: String) {
        val body = json.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(200, body.size.toLong())
        ex.responseBody.use { it.write(body) }
    }

    private fun startLocalServer(handler: (String, String?) -> String): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex -> respondJson(ex, handler(ex.requestURI.path, ex.requestURI.query)) }
        server.start()
        return server
    }

    private suspend fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!predicate()) {
            assertTrue("Condition timed out", System.currentTimeMillis() < deadline)
            // Real delay: runTest's virtual clock would skip it and spin the CPU while worker threads need it.
            withContext(Dispatchers.Default) { delay(20L) }
        }
    }
}
