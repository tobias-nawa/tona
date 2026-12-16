// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.DocumentPreviewData
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoStep
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaRemoteDetailActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.SyncWireMappers
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class Audit1076LocalScopeAndStreamTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun localScopeEvictsDocWithoutPreviewFetchAndEvictsHydratedAndStreamedChats() = runBlocking {
        val previewHits = AtomicInteger(0)
        val server = startLocalScopeServer(previewHits)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("f5_http_ws"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)

            val doc = DocumentItem("doc-local", "Tax Return", "tax.pdf", "Finance", "2026-01-01", "2 pp", 2, "Secret", emptyList())
            val chat = ChatThread("chat-local", "Private Chat", "today", "now", emptyList(), emptyList())
            engine.seedWorkspace(emptyList(), emptyList(), listOf(doc), listOf(chat))

            val state = MutableStateFlow(TonaUiState(showOnboarding = false, documents = listOf(doc), chats = listOf(chat), activeChatId = chat.id))
            val docPreview = MutableStateFlow<DocumentPreviewData?>(DocumentPreviewData("doc-local", 1, byteArrayOf(9)))
            val host = SessionHost(scope, state, MutableStateFlow(""), docPreview, { "" }, { a, b -> "$a $b" })
            host.replaceClient(client)

            NavigationCoordinator(host, engine).openDocument("doc-local")
            waitUntil { state.value.activeDocId == null && engine.visibleDocuments().isEmpty() }
            assertEquals("Preview endpoint must not be called for local-scope doc", 0, previewHits.get())
            assertNull("Evicted doc preview must stay null", docPreview.value)

            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertTrue("Local-scope chat must be evicted from engine on hydration", engine.visibleChats().isEmpty())
            assertTrue("Local-scope chat must be evicted from state on hydration", state.value.chats.isEmpty())

            engine.upsertCachedChat(chat)
            state.value = state.value.copy(chats = listOf(chat), activeChatId = chat.id)
            TonaRemoteDetailActions.streamLiveMessage(client, engine, "hello", state, host.streamingText)
            assertTrue("streamLiveMessage must evict local-scope chat from engine", engine.visibleChats().isEmpty())
            assertTrue("streamLiveMessage must evict local-scope chat from state", state.value.chats.isEmpty())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun localScopeTodoAndNoteHardPurgeZeroPlaintextOnDiskEvenWithPendingOutbox() = runBlocking {
        val dir = tempFolder.newFolder("f5_disk_purge_ws")
        val wsStore = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L)
        val engine = SyncEngine(wsStore, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        val secretTodo = TodoItem(
            id = "todo-secret-1",
            title = "ULTRA_SECRET_TODO_TITLE",
            done = false,
            due = "2026-09-19",
            bucket = "week",
            listName = "ULTRA_SECRET_LIST",
            sourceType = "document",
            sourceId = "ULTRA_SECRET_SRC_ID",
            sourceLabel = "ULTRA_SECRET_SRC_LABEL",
            steps = listOf(TodoStep("ULTRA_SECRET_STEP", false)),
        )
        val secretNote = NoteItem(
            id = "Private/SecretDiary.md",
            path = "Private/SecretDiary.md",
            title = "ULTRA_SECRET_NOTE_TITLE",
            updated = "recent",
            versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "ULTRA_SECRET_NOTE_BODY", loaded = true)),
        )
        engine.seedWorkspace(listOf(secretTodo), listOf(secretNote), emptyList(), emptyList())
        engine.patchTodo(secretTodo.copy(title = "ULTRA_SECRET_PENDING_TODO_EDIT"))
        engine.saveNote(secretNote, "ULTRA_SECRET_PENDING_NOTE_EDIT", 0)
        assertEquals(2, engine.snapshot.value.outbox.size)

        val deltaJson = TonaJsonMappers.parseObject(
            """
            {
              "protocol_version": 1,
              "cursor": 9,
              "epoch": "ep-9",
              "todos": [{"id": "todo-secret-1", "scope": "local", "sync_rev": 5}],
              "notes": [{"path": "Private/SecretDiary.md", "scope": "local", "rev": 5}]
            }
            """.trimIndent(),
        )
        val delta = SyncWireMappers.parseDeltaResponse(deltaJson)
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>) = SyncPushResponse(emptyList())
                override suspend fun pullSync(since: Long, epoch: String) = delta
                override suspend fun uploadDocument(filename: String, bytes: ByteArray) = error("unused")
            },
        )
        engine.syncNow()
        engine.flushPendingWrites()

        val rawDisk = File(dir, "workspace.json").readText(Charsets.UTF_8)
        for (secret in listOf(
            "ULTRA_SECRET_TODO_TITLE",
            "ULTRA_SECRET_LIST",
            "ULTRA_SECRET_SRC_ID",
            "ULTRA_SECRET_SRC_LABEL",
            "ULTRA_SECRET_STEP",
            "ULTRA_SECRET_PENDING_TODO_EDIT",
            "ULTRA_SECRET_NOTE_TITLE",
            "ULTRA_SECRET_NOTE_BODY",
            "ULTRA_SECRET_PENDING_NOTE_EDIT",
        )) {
            assertFalse("workspace.json must not retain '$secret'", rawDisk.contains(secret))
        }
        assertTrue("Outbox ops for local-scope entities must be dropped", engine.snapshot.value.outbox.isEmpty())
        assertTrue(engine.visibleTodos().isEmpty())
        assertTrue(engine.visibleNotes().isEmpty())
    }

    @Test
    fun cancelActiveStreamPreservesPartialTextUntilCancellationHandlerRuns() = runBlocking {
        val releaseServer = CountDownLatch(1)
        val chunkSent = CompletableDeferred<Unit>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/chats/c-stream/messages") { ex ->
            ex.responseHeaders.add("Content-Type", "text/event-stream")
            ex.sendResponseHeaders(200, 0)
            val out = ex.responseBody
            out.write("event: delta\ndata: {\"text\":\"Partial reply \"}\n\n".toByteArray(Charsets.UTF_8))
            out.flush()
            chunkSent.complete(Unit)
            releaseServer.await(10, TimeUnit.SECONDS)
            runCatching { out.close() }
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("f10_stream_ws"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
            )
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)
            val chat = ChatThread("c-stream", "Stream chat", "today", "now", emptyList(), emptyList())
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(chat), activeChatId = chat.id))
            val streamingText = MutableStateFlow("")
            val host = SessionHost(scope, state, streamingText, MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.replaceClient(client)
            val workspace = WorkspaceCoordinator(host, engine, onSyncNow = {})

            workspace.sendChatMessage("Tell me something")
            withTimeout(5_000L) { chunkSent.await() }
            waitUntil { streamingText.value == "Partial reply " }

            workspace.cancelActiveStream()
            waitUntil {
                val assistant = state.value.chats.single().messages.lastOrNull { it.role == "assistant" }
                assistant != null && !assistant.streaming && streamingText.value.isEmpty()
            }

            val assistantMsg = state.value.chats.single().messages.last { it.role == "assistant" }
            assertEquals("Partial reply ", assistantMsg.text)
            assertFalse(assistantMsg.streaming)
            assertFalse(state.value.isStreaming)
            assertEquals("", streamingText.value)
        } finally {
            releaseServer.countDown()
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    private fun startLocalScopeServer(previewHits: AtomicInteger): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/documents/doc-local/preview") { ex ->
            previewHits.incrementAndGet()
            val bytes = byteArrayOf(1, 2, 3, 4)
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.createContext("/api/documents/doc-local") { ex ->
            val body = """{"id":"doc-local","title":"Private","scope":"local"}""".toByteArray(Charsets.UTF_8)
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.createContext("/api/chats/chat-local/messages") { ex ->
            ex.responseHeaders.add("Content-Type", "text/event-stream")
            ex.sendResponseHeaders(200, 0)
            ex.responseBody.use { it.write("event: delta\ndata: {\"text\":\"hi\"}\n\n".toByteArray(Charsets.UTF_8)) }
        }
        server.createContext("/api/chats/chat-local") { ex ->
            val body = """{"id":"chat-local","title":"Private","scope":"local"}""".toByteArray(Charsets.UTF_8)
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.createContext("/api/devices/info") { ex ->
            val body = """{"api_version":1,"min_client_api":1,"capabilities":["sync_v1"]}""".toByteArray(Charsets.UTF_8)
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.createContext("/api/models") { ex ->
            val body = """{"models":[]}""".toByteArray(Charsets.UTF_8)
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.createContext("/api/sync") { ex ->
            val body = """{"protocol_version":1,"cursor":1,"epoch":"e1","todos":[],"notes":[],"documents":[],"chats":[]}"""
                .toByteArray(Charsets.UTF_8)
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        return server
    }

    private fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Timed out waiting for condition")
            Thread.sleep(10L)
        }
    }
}
