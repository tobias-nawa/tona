// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SearchHitItem
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaStateReducers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedChat
import dev.tona.mobile.sync.CachedDocument
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicInteger

class Audit1271HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun writeResponse(ex: HttpExchange, code: Int, contentType: String?, body: String) {
        if (contentType != null) ex.responseHeaders.add("Content-Type", contentType)
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    @Test
    fun revokeAllSessionsRejectsCaptivePortalAndInvalidJsonPayloads() = runBlocking {
        val mode = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/sessions/revoke-all") { ex ->
            when (mode.get()) {
                0 -> writeResponse(ex, 200, "text/html; charset=utf-8", "<html>Portal Login</html>")
                1 -> writeResponse(ex, 200, null, """{"revoked":1}""")
                2 -> writeResponse(ex, 200, "application/json", """{}""")
                3 -> writeResponse(ex, 200, "application/json", """{"revoked":"2"}""")
                4 -> writeResponse(ex, 200, "application/json", """{"revoked":-1}""")
                5 -> writeResponse(ex, 200, "application/json", "not-json")
                6 -> writeResponse(ex, 200, "application/json; charset=utf-8", """{"revoked":2}""")
                else -> writeResponse(ex, 200, "application/vnd.tona+json", """{"revoked":0}""")
            }
        }
        server.start()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val client = TonaClient(baseUrl, cookieHeader = "tona_app_8667=secret", deviceToken = "tok-1", deviceId = "dev-1")

            for (badMode in 0..5) {
                mode.set(badMode)
                assertFalse("Mode $badMode must fail revokeAllSessions", client.revokeAllSessions())
                assertEquals("Mode $badMode must keep device token", "tok-1", client.currentDeviceToken())
                assertEquals("Mode $badMode must keep cookie", "tona_app_8667=secret", client.currentCookie())
            }

            mode.set(6)
            assertTrue("Valid application/json revoked=2 must succeed", client.revokeAllSessions())
            assertNull("Successful revokeAllSessions must clear device token", client.currentDeviceToken())
            assertEquals("Successful revokeAllSessions must clear cookie", "", client.currentCookie())

            val vendorClient = TonaClient(baseUrl, cookieHeader = "tona_app_8667=s2", deviceToken = "tok-2", deviceId = "dev-2")
            mode.set(7)
            assertTrue("Valid *+json revoked=0 must succeed", vendorClient.revokeAllSessions())
            assertNull(vendorClient.currentDeviceToken())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun streamMessageRejectsCaptivePortalAndNonEventStreamContentTypes() = runBlocking {
        val mode = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/chats/c1/messages") { ex ->
            when (mode.get()) {
                0 -> writeResponse(ex, 200, "text/html; charset=utf-8", "<html>Captive Portal</html>")
                1 -> writeResponse(ex, 200, null, "event: delta\ndata: {\"text\":\"hi\"}\n\n")
                2 -> writeResponse(ex, 200, "application/json", """{"ok":true}""")
                else -> writeResponse(ex, 200, "TEXT/EVENT-STREAM; charset=utf-8", "event: delta\ndata: {\"text\":\"Hello\"}\n\n")
            }
        }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            for (badMode in 0..2) {
                mode.set(badMode)
                var sawDelta = false
                val err = runCatching {
                    client.streamMessage("c1", "ping") { sawDelta = true }
                }.exceptionOrNull()
                assertTrue("Mode $badMode must throw TonaApiException", err is TonaApiException)
                assertEquals(200, (err as TonaApiException).code)
                assertFalse("Mode $badMode must not emit deltas", sawDelta)
            }

            mode.set(3)
            val deltas = mutableListOf<String>()
            val result = client.streamMessage("c1", "ping") { deltas.add(it) }
            assertEquals("Hello", result)
            assertEquals(listOf("Hello"), deltas)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun evictReducersAndAuthoritativeSnapshotMergePruneSearchHits() = runBlocking {
        val keepDoc = DocumentItem("d-keep", "Keep Doc", "keep.pdf", "Inbox", "2026-04-01", "1 pp", 1, "sum", emptyList())
        val dropDoc = DocumentItem("d-drop", "Drop Doc", "drop.pdf", "Inbox", "2026-04-01", "1 pp", 1, "sum", emptyList())
        val keepNote = NoteItem("n-keep", "notes/keep.md", "Keep", "now", versions = listOf(NoteVersion("current", "@current", "body", true)))
        val dropNote = NoteItem("n-drop", "notes/drop.md", "Drop", "now", versions = listOf(NoteVersion("current", "@current", "body", true)))
        val keepChat = ChatThread("c-keep", "Keep Chat", "today", "now", emptyList(), emptyList())
        val dropChat = ChatThread("c-drop", "Drop Chat", "today", "now", emptyList(), emptyList())
        val hits = listOf(
            SearchHitItem("document", "d-keep", "Keep Doc", ""),
            SearchHitItem("document", "d-drop", "Drop Doc", ""),
            SearchHitItem("note", "notes/keep.md#intro", "Keep Note", ""),
            SearchHitItem("note", "notes/drop.md#secret", "Drop Note By Path", ""),
            SearchHitItem("note", "n-drop#part2", "Drop Note By Id", ""),
            SearchHitItem("chat", "c-keep", "Keep Chat", ""),
            SearchHitItem("chat", "c-drop", "Drop Chat", ""),
        )
        val initial = TonaUiState(
            showOnboarding = false,
            documents = listOf(keepDoc, dropDoc),
            activeDocId = "d-drop",
            notes = listOf(keepNote, dropNote),
            activeNoteId = "notes/drop.md",
            chats = listOf(keepChat, dropChat),
            activeChatId = "c-drop",
            searchHits = hits,
        )

        val afterDoc = TonaStateReducers.evictDocument(initial, "d-drop")
        assertNull(afterDoc.activeDocId)
        assertTrue(afterDoc.searchHits.none { it.kind == "document" && it.id == "d-drop" })
        assertTrue(afterDoc.searchHits.any { it.kind == "document" && it.id == "d-keep" })

        val afterNote = TonaStateReducers.evictNote(afterDoc, dropNote)
        assertNull(afterNote.activeNoteId)
        assertTrue(afterNote.searchHits.none { it.kind == "note" && (it.id.startsWith("notes/drop.md") || it.id.startsWith("n-drop")) })
        assertTrue(afterNote.searchHits.any { it.kind == "note" && it.id == "notes/keep.md#intro" })

        val afterChat = TonaStateReducers.evictChat(afterNote, "c-drop")
        assertNull(afterChat.activeChatId)
        assertEquals(
            listOf("d-keep", "notes/keep.md#intro", "c-keep"),
            afterChat.searchHits.map { it.id },
        )

        val store = OfflineWorkspaceStore(tempFolder.newFolder("auth_merge_hits"), coalesceDelayMs = 0L)
        val engine = SyncEngine(store, StaticConnectivityObserver(true), clockMs = { 5_000L })
        engine.seedWorkspace(emptyList(), listOf(keepNote), listOf(keepDoc), listOf(keepChat))
        val nonAuth = TonaStateReducers.mergeSnapshotIntoUiState(initial, engine.snapshot.value, engine)
        assertEquals("Non-authoritative snapshot must keep searchHits", hits.size, nonAuth.searchHits.size)

        engine.attachTransport(singleDeltaTransport(keepNote, keepDoc, keepChat))
        engine.syncNow()
        val auth = TonaStateReducers.mergeSnapshotIntoUiState(initial, engine.snapshot.value, engine)
        assertEquals(listOf("d-keep", "notes/keep.md#intro", "c-keep"), auth.searchHits.map { it.id })
        assertNull(auth.activeDocId)
        assertNull(auth.activeNoteId)
        assertEquals("c-keep", auth.activeChatId)
    }

    private suspend fun seedRestFallbackFixture(engine: SyncEngine): Pair<String, MutableStateFlow<TonaUiState>> {
        val keepDoc = DocumentItem("d-keep", "Invoice", "inv.pdf", "Inbox", "2026-04-01", "1 pp", 1, "Detailed summary", emptyList())
        val dropDoc = DocumentItem("d-drop", "Secret", "sec.pdf", "Inbox", "2026-04-01", "1 pp", 1, "Top secret", emptyList())
        val keepNote = NoteItem("notes/keep.md", "notes/keep.md", "Keep", "now", versions = listOf(NoteVersion("current", "@current", "Cached body", true)))
        val dropNote = NoteItem("notes/secret.md", "notes/secret.md", "Secret", "now", versions = listOf(NoteVersion("current", "@current", "Local body", true)))
        val pendingNote = NoteItem("notes/draft.md", "notes/draft.md", "Draft", "now", versions = listOf(NoteVersion("current", "@current", "Unsynced", true)))
        val keepChat = ChatThread("c-keep", "Keep Chat", "today", "now", listOf(ChatMessage("m1", "user", "hi")), emptyList(), messagesLoaded = true)
        val dropChat = ChatThread("c-drop", "Drop Chat", "today", "now", listOf(ChatMessage("m2", "user", "secret")), emptyList(), messagesLoaded = true)
        val keepTodo = TodoItem("t-keep", "Keep task", false, "today", "", "General", sortKey = "A")
        val dropTodo = TodoItem("t-drop", "Deleted task", false, "today", "", "General", sortKey = "B")
        val editTodo = TodoItem("t-edit", "Offline edit", false, "today", "", "General", sortKey = "C")
        engine.seedWorkspace(listOf(keepTodo, dropTodo, editTodo), listOf(keepNote, dropNote, pendingNote), listOf(keepDoc, dropDoc), listOf(keepChat, dropChat))
        val createdOffline = engine.upsertTodo("New offline todo", "today", "", "General")
        engine.toggleTodo("t-edit")
        engine.saveNote(pendingNote, "Unsynced local edit", 0)
        val state = MutableStateFlow(
            TonaUiState(
                showOnboarding = false,
                todos = engine.visibleTodos(),
                activeTodoId = "t-drop",
                notes = engine.visibleNotes(),
                activeNoteId = "notes/secret.md",
                documents = engine.visibleDocuments(),
                activeDocId = "d-drop",
                chats = engine.visibleChats(),
                activeChatId = "c-drop",
                searchHits = listOf(
                    SearchHitItem("note", "notes/keep.md#top", "Keep", ""),
                    SearchHitItem("note", "notes/secret.md#top", "Secret", ""),
                    SearchHitItem("document", "d-keep", "Invoice", ""),
                    SearchHitItem("document", "d-drop", "Secret", ""),
                    SearchHitItem("chat", "c-keep", "Keep Chat", ""),
                    SearchHitItem("chat", "c-drop", "Drop Chat", ""),
                ),
            ),
        )
        return createdOffline.id to state
    }

    @Test
    fun restFallbackEvictsDeletedItemsIncludingEmptyListsWhilePreservingPendingOutbox() = runBlocking {
        val phase = AtomicInteger(1)
        val server = startRestFallbackServer(phase)
        try {
            val dir = tempFolder.newFolder("rest_fallback_evict")
            val store = OfflineWorkspaceStore(dir, coalesceDelayMs = 60_000L)
            val engine = SyncEngine(store, StaticConnectivityObserver(true), clockMs = { 2_000L })
            val (createdOfflineId, state) = seedRestFallbackFixture(engine)
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)

            // Phase 1: REST lists omit deleted/local-scope entries; verify eviction + durable persistence.
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertEquals(setOf("t-keep", "t-edit", createdOfflineId), engine.visibleTodos().map { it.id }.toSet())
            assertTrue(engine.visibleTodos().first { it.id == "t-edit" }.done)
            assertEquals(setOf("notes/keep.md", "notes/draft.md"), engine.visibleNotes().map { it.path }.toSet())
            assertEquals("Cached body", engine.visibleNotes().first { it.path == "notes/keep.md" }.versions.last().body)
            assertEquals("Unsynced local edit", engine.visibleNotes().first { it.path == "notes/draft.md" }.versions.last().body)
            assertEquals(listOf("d-keep"), engine.visibleDocuments().map { it.id })
            assertEquals("Detailed summary", engine.visibleDocuments().single().summary)
            assertEquals(listOf("c-keep"), engine.visibleChats().map { it.id })
            assertNull(state.value.activeTodoId)
            assertNull(state.value.activeNoteId)
            assertNull(state.value.activeDocId)
            assertEquals("c-keep", state.value.activeChatId)
            assertEquals(listOf("notes/keep.md#top", "d-keep", "c-keep"), state.value.searchHits.map { it.id })

            val reloadedPhase1 = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L).load()
            assertTrue("Evicted todo must not survive disk reload", reloadedPhase1.todos.none { it.id == "t-drop" })
            assertTrue("Evicted note must not survive disk reload", reloadedPhase1.notes.none { it.path == "notes/secret.md" })
            assertTrue("Evicted doc must not survive disk reload", reloadedPhase1.documents.none { it.id == "d-drop" })
            assertTrue("Evicted chat must not survive disk reload", reloadedPhase1.chats.none { it.id == "c-drop" })

            // Phase 2: todos/notes/docs return empty lists while /api/chats returns 500.
            phase.set(2)
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertEquals(setOf("t-edit", createdOfflineId), engine.visibleTodos().map { it.id }.toSet())
            assertEquals(listOf("notes/draft.md"), engine.visibleNotes().map { it.path })
            assertTrue(engine.visibleDocuments().isEmpty())
            assertEquals("Failed /api/chats must preserve cached chats", listOf("c-keep"), engine.visibleChats().map { it.id })
            assertEquals(listOf("c-keep"), state.value.chats.map { it.id })
            assertEquals(listOf("c-keep"), state.value.searchHits.map { it.id })

            // Phase 3: /api/chats succeeds with empty list and evicts remaining chat durably.
            phase.set(3)
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertTrue(engine.visibleChats().isEmpty())
            assertTrue(state.value.chats.isEmpty())
            assertNull(state.value.activeChatId)
            assertTrue(state.value.searchHits.isEmpty())
            assertTrue(OfflineWorkspaceStore(dir, coalesceDelayMs = 0L).load().chats.isEmpty())
        } finally {
            server.stop(0)
        }
    }

    private fun singleDeltaTransport(note: NoteItem, doc: DocumentItem, chat: ChatThread): SyncTransport =
        object : SyncTransport {
            override suspend fun pushSync(clientId: String, ops: List<SyncOperation>) = SyncPushResponse(emptyList())
            override suspend fun pullSync(since: Long, epoch: String) = SyncDeltaResponse(
                cursor = 10L,
                epoch = "e1",
                reset = true,
                todos = emptyList(),
                notes = listOf(CachedNote.fromNoteItem(note, 5_000L)),
                documents = listOf(CachedDocument.fromDocumentItem(doc)),
                chats = listOf(CachedChat.fromChatThread(chat)),
            )
            override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem? = null
            override suspend fun uploadDocumentFile(filename: String, file: File): DocumentItem? = null
        }

    private fun startRestFallbackServer(phase: AtomicInteger): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/devices/info") {
            writeResponse(it, 200, "application/json", """{"api_version":1,"min_client_api":1,"capabilities":[]}""")
        }
        server.createContext("/api/models") {
            writeResponse(it, 200, "application/json", """{"models":[]}""")
        }
        server.createContext("/api/todos") {
            val body = if (phase.get() == 1) {
                """{"todos":[{"id":"t-keep","title":"Keep task","done":false,"due_bucket":"today","list_name":"General","sort_key":"A"}]}"""
            } else {
                """{"todos":[]}"""
            }
            writeResponse(it, 200, "application/json", body)
        }
        server.createContext("/api/notes") {
            val body = if (phase.get() == 1) {
                """{"tree":[{"path":"notes/keep.md","name":"Keep","updated":"2026-04-01T10:00:00Z"}]}"""
            } else {
                """{"tree":[]}"""
            }
            writeResponse(it, 200, "application/json", body)
        }
        server.createContext("/api/documents") {
            val body = if (phase.get() == 1) {
                """{"documents":[{"id":"d-keep","title":"Invoice","orig_name":"inv.pdf","folder":"Inbox","page_count":1}]}"""
            } else {
                """{"documents":[]}"""
            }
            writeResponse(it, 200, "application/json", body)
        }
        server.createContext("/api/chats/c-keep/canvas") {
            writeResponse(it, 200, "application/json", """{"widgets":[]}""")
        }
        server.createContext("/api/chats/c-keep") {
            writeResponse(it, 200, "application/json", """{"id":"c-keep","title":"Keep Chat","messages":[{"role":"user","content":"hi"}]}""")
        }
        server.createContext("/api/chats") {
            when (phase.get()) {
                1 -> writeResponse(it, 200, "application/json", """{"chats":[{"id":"c-keep","title":"Keep Chat","updated_at":"2026-04-01T10:00:00Z"}]}""")
                2 -> writeResponse(it, 500, "application/json", """{"error":"transient"}""")
                else -> writeResponse(it, 200, "application/json", """{"chats":[]}""")
            }
        }
        server.start()
        return server
    }
}
