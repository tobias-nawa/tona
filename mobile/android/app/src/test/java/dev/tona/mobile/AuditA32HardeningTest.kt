// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SseDeltaAccumulator
import dev.tona.mobile.data.SseEvent
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaRemoteDetailActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class AuditA32HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun write(ex: HttpExchange, code: Int, type: String, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", type)
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    private fun newServer(): HttpServer = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).also {
        it.executor = Executors.newCachedThreadPool()
    }

    private fun stop(server: HttpServer) {
        server.stop(0)
        (server.executor as? java.util.concurrent.ExecutorService)?.shutdownNow()
    }

    private fun newEngine(name: String, client: TonaClient?): SyncEngine = SyncEngine(
        OfflineWorkspaceStore(tempFolder.newFolder(name), coalesceDelayMs = 0L),
        StaticConnectivityObserver(true),
        ioDispatcher = Dispatchers.Unconfined,
    ).also { if (client != null) it.attachTransport(client) }

    private fun client(server: HttpServer) =
        TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")

    private fun event(name: String, data: String) = SseEvent(name, data)

    @Test
    fun a32_localScopeDropClearsAlreadyStreamedText() {
        val seen = mutableListOf<String>()
        var dropped = 0
        val acc = SseDeltaAccumulator(onDelta = { seen.add(it) }, onDropped = { dropped++ })
        acc.accept(event("delta", """{"text":"secret"}"""))
        acc.accept(event("delta", """{"scope":"local","text":"x"}"""))
        assertEquals(listOf("secret", ""), seen)
        assertEquals(1, dropped)
        assertEquals("", acc.finish())
    }

    @Test
    fun a32_cancelAfterLocalScopeDropRemovesDraftInsteadOfCommittingPartial() = runBlocking {
        val sendDrop = CountDownLatch(1)
        val hold = CountDownLatch(1)
        val server = newServer()
        server.createContext("/api/chats/c1/messages") { ex ->
            ex.responseHeaders.add("Content-Type", "text/event-stream")
            ex.sendResponseHeaders(200, 0)
            ex.responseBody.use { out ->
                out.write("event: delta\ndata: {\"text\":\"secret\"}\n\n".toByteArray())
                out.flush()
                if (!sendDrop.await(10, TimeUnit.SECONDS)) return@use
                out.write("event: delta\ndata: {\"scope\":\"local\",\"text\":\"x\"}\n\n".toByteArray())
                out.flush()
                hold.await(10, TimeUnit.SECONDS)
            }
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val c = client(server)
            val engine = newEngine("a32_cancel", c)
            val chat = ChatThread("c1", "T", "Today", "now", emptyList(), emptyList(), messagesLoaded = true)
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(chat), activeChatId = "c1"))
            val streamingText = MutableStateFlow("")
            val job = scope.async { TonaRemoteDetailActions.streamLiveMessage(c, engine, "hi", state, streamingText) }
            withTimeout(5_000L) { streamingText.first { it.contains("secret") } }
            sendDrop.countDown()
            withTimeout(5_000L) { streamingText.first { it.isEmpty() } }
            job.cancel()
            runCatching { job.await() }
            val texts = state.value.chats.first().messages.map { it.text }
            assertFalse("Dropped local reply must not be committed: $texts", texts.any { it.contains("secret") })
            assertTrue("Draft assistant message must be removed", state.value.chats.first().messages.none { it.role == "assistant" })
            assertEquals("", streamingText.value)
        } finally {
            sendDrop.countDown()
            hold.countDown()
            scope.coroutineContext[Job]?.cancelAndJoin()
            stop(server)
        }
    }

    @Test
    fun a32_searchHitsForEntriesRemovedDuringRequestAreDropped() = runBlocking {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val server = newServer()
        server.createContext("/api/search") { ex ->
            entered.countDown()
            release.await(5, TimeUnit.SECONDS)
            write(
                ex, 200, "application/json",
                """{"hits":[{"kind":"note","id":"gone.md","title":"Gone"},{"kind":"note","id":"kept.md","title":"Kept"}]}""",
            )
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val c = client(server)
            val engine = newEngine("a32_search", c)
            val gone = NoteItem("gone.md", "gone.md", "Gone", "Today", versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "b", loaded = true)))
            val kept = gone.copy(id = "kept.md", path = "kept.md", title = "Kept")
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, isInitializing = false, notes = listOf(gone, kept)))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a$b" })
            host.client = c
            val ws = WorkspaceCoordinator(host, engine, onSyncNow = {}, searchDebounceMs = 0L)
            ws.updateSearchQuery("note")
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            state.value = state.value.copy(notes = listOf(kept))
            release.countDown()
            val deadline = System.nanoTime() + 5_000_000_000L
            while (state.value.searchHits.isEmpty() && System.nanoTime() < deadline) Thread.sleep(10)
            assertEquals(listOf("kept.md"), state.value.searchHits.map { it.id })
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            stop(server)
        }
    }

    @Test
    fun a32_versionBodyLoadKeepsConcurrentSave() = runBlocking {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val server = newServer()
        server.createContext("/api/notes/version") { ex ->
            entered.countDown()
            release.await(5, TimeUnit.SECONDS)
            write(ex, 200, "application/json", """{"text":"Old body"}""")
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val c = client(server)
            val engine = newEngine("a32_version", c)
            val note = NoteItem(
                "n.md", "n.md", "N", "Today", syncRev = 1L,
                versions = listOf(
                    NoteVersion("v1", "Yesterday", "", loaded = false),
                    NoteVersion("current", CachedNote.LABEL_CURRENT, "Body", loaded = true),
                ),
            )
            engine.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(note)))
            val job = scope.async { TonaRemoteDetailActions.loadNoteVersionBody(c, engine, note, "v1", state) }
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            val saved = note.copy(
                versions = listOf(
                    NoteVersion("v1", "Yesterday", "", loaded = false),
                    NoteVersion("current", CachedNote.LABEL_CURRENT, "Saved meanwhile", loaded = true),
                ),
                pendingSync = true,
            )
            state.value = state.value.copy(notes = listOf(saved))
            release.countDown()
            job.await()
            val live = state.value.notes.single()
            assertEquals("Saved meanwhile", live.versions.first { it.id == "current" }.body)
            assertTrue(live.pendingSync)
            assertEquals("Old body", live.versions.first { it.id == "v1" }.body)
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            stop(server)
        }
    }

    @Test
    fun a32_noteDetailTreatsVersionsNotFoundAsEviction() = runBlocking {
        val server = newServer()
        server.createContext("/api/notes/page") { ex -> write(ex, 200, "application/json", """{"text":"Body","rev":"r1"}""") }
        server.createContext("/api/notes/versions") { ex -> write(ex, 404, "application/json", """{"error":"not found"}""") }
        server.start()
        try {
            val c = client(server)
            val note = NoteItem("n.md", "n.md", "N", "Today", versions = emptyList())
            val err = runCatching { c.loadNoteDetail(note) }.exceptionOrNull()
            assertTrue(err is TonaApiException && err.code == 404)
        } finally {
            stop(server)
        }
    }

    @Test
    fun a32_chatDetailDropsCompactAfterLocalMessageOrAttachment() {
        val root = Json.parseToJsonElement(
            """{"id":"c","title":"T","messages":[
                {"role":"compact","content":"early summary"},
                {"role":"user","content":"hello"},
                {"role":"user","scope":"local","content":"private"},
                {"role":"compact","content":"summary with private"},
                {"role":"assistant","content":"after"},
                {"role":"user","content":"att","attachments":[{"scope":"local","name":"x"}]},
                {"role":"compact","content":"second summary"}
            ]}""",
        ).jsonObject
        val roles = TonaJsonMappers.parseChatDetail(root).messages.map { it.text }
        assertEquals(listOf("early summary", "hello", "after", "att"), roles)
    }

}
