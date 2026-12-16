// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.DocumentPreviewData
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SyncCoordinator
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedChat
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.SyncWireMappers
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.net.InetSocketAddress
import java.time.Instant
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AuditA28HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun writeBytes(ex: HttpExchange, code: Int, contentType: String, bytes: ByteArray) {
        ex.responseHeaders.add("Content-Type", contentType)
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    private fun writeJson(ex: HttpExchange, code: Int, body: String) =
        writeBytes(ex, code, "application/json", body.toByteArray(Charsets.UTF_8))

    private fun startPoolServer(): HttpServer =
        HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
            executor = Executors.newCachedThreadPool()
        }

    private fun stopPoolServer(server: HttpServer) {
        val pool = server.executor as? java.util.concurrent.ExecutorService
        server.stop(0)
        pool?.shutdownNow()
    }

    @Test
    fun chatInvalidationReloadDoesNotCancelInFlightDocumentPreviewFetch(): Unit = runBlocking {
        val previewEntered = CountDownLatch(1)
        val releasePreview = CountDownLatch(1)
        val expectedPreview = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 1, 2, 3)
        val server = startPoolServer()
        server.createContext("/api/documents/doc-1/preview") { ex ->
            previewEntered.countDown()
            assertTrue("Timed out waiting to release preview", releasePreview.await(5, TimeUnit.SECONDS))
            writeBytes(ex, 200, "image/png", expectedPreview)
        }
        server.createContext("/api/documents/doc-1") { ex ->
            writeJson(
                ex,
                200,
                """{"id":"doc-1","title":"Invoice","orig_name":"invoice.pdf","folder":"Finance","page_count":2,"summary":"Paid invoice"}""",
            )
        }
        server.createContext("/api/chats/c1/canvas") { ex -> writeJson(ex, 200, """{"widgets":[]}""") }
        server.createContext("/api/chats/c1") { ex ->
            writeJson(
                ex,
                200,
                """{"id":"c1","title":"Plan","updated":"2026-12-15T14:35:00Z","messages":[{"role":"user","content":"Hydrated chat"}]}""",
            )
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("a28_doc_chat_ws"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
            )
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)
            val chat = ChatThread("c1", "Plan", "today", "14:30", emptyList(), emptyList(), messagesLoaded = false)
            val doc = DocumentItem("doc-1", "Invoice", "invoice.pdf", "Finance", "2026-12-15", "2 pp", 2, "", emptyList())
            engine.seedWorkspace(emptyList(), emptyList(), listOf(doc), listOf(chat))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(chat), activeChatId = "c1", documents = listOf(doc)))
            val docPreview = MutableStateFlow<DocumentPreviewData?>(null)
            val host = SessionHost(scope, state, MutableStateFlow(""), docPreview, { "" }, { a, b -> "$a $b" })
            host.replaceClient(client)
            val nav = NavigationCoordinator(host, engine)

            nav.openDocument("doc-1")
            assertTrue("Document preview request must enter handler", previewEntered.await(5, TimeUnit.SECONDS))

            nav.reloadChatIfInvalidated("c1")
            withTimeout(5_000L) { state.first { it.chats.single().messagesLoaded } }

            releasePreview.countDown()
            val preview = withTimeout(5_000L) { docPreview.first { it?.docId == "doc-1" } }
            assertNotNull(preview)
            assertArrayEquals(expectedPreview, preview!!.bytes)
            assertEquals("Paid invoice", state.value.documents.single().summary)
            assertEquals(listOf("Hydrated chat"), state.value.chats.single().messages.map { it.text })
        } finally {
            releasePreview.countDown()
            scope.coroutineContext[Job]?.cancelAndJoin()
            stopPoolServer(server)
        }
    }

    @Test
    fun chatInvalidationReloadDoesNotCancelInFlightNoteAndVersionLoads(): Unit = runBlocking {
        val noteEntered = CountDownLatch(1)
        val releaseNote = CountDownLatch(1)
        val versionEntered = CountDownLatch(1)
        val releaseVersion = CountDownLatch(1)
        val chatRequests = AtomicInteger(0)
        val server = startPoolServer()
        server.createContext("/api/notes/page") { ex ->
            noteEntered.countDown()
            assertTrue("Timed out waiting to release note page", releaseNote.await(5, TimeUnit.SECONDS))
            writeJson(ex, 200, """{"text":"Loaded plan body","rev":"r2","sync_rev":2}""")
        }
        server.createContext("/api/notes/versions") { ex ->
            writeJson(ex, 200, """{"versions":[{"id":"v1","time":"2026-12-14T10:00:00Z"}]}""")
        }
        server.createContext("/api/notes/version") { ex ->
            versionEntered.countDown()
            assertTrue("Timed out waiting to release note version", releaseVersion.await(5, TimeUnit.SECONDS))
            writeJson(ex, 200, """{"text":"Historical v1 body"}""")
        }
        server.createContext("/api/chats/c1/canvas") { ex -> writeJson(ex, 200, """{"widgets":[]}""") }
        server.createContext("/api/chats/c1") { ex ->
            val n = chatRequests.incrementAndGet()
            writeJson(ex, 200, """{"id":"c1","title":"Plan","updated":"2026-12-15T14:35:00Z","messages":[{"role":"user","content":"Hydrated #$n"}]}""")
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val engine = SyncEngine(OfflineWorkspaceStore(tempFolder.newFolder("a28_note_chat_ws"), 0L), StaticConnectivityObserver(true))
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)
            val chat = ChatThread("c1", "Plan", "today", "14:30", emptyList(), emptyList(), messagesLoaded = false)
            val note = NoteItem("notes/plan.md", "notes/plan.md", "plan.md", "Recent", versions = listOf(NoteVersion("current", "@current", "", false)))
            engine.seedWorkspace(emptyList(), listOf(note), emptyList(), listOf(chat))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(chat), activeChatId = "c1", notes = listOf(note)))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.replaceClient(client)
            val nav = NavigationCoordinator(host, engine)

            nav.openNote("notes/plan.md")
            assertTrue("Note page request must enter handler", noteEntered.await(5, TimeUnit.SECONDS))
            nav.reloadChatIfInvalidated("c1")
            withTimeout(5_000L) { state.first { it.chats.single().messages.firstOrNull()?.text == "Hydrated #1" } }
            releaseNote.countDown()
            withTimeout(5_000L) {
                state.first { cur -> cur.notes.single().versions.any { it.id == "current" && it.loaded && it.body == "Loaded plan body" } }
            }

            nav.loadNoteVersion("notes/plan.md", "v1")
            assertTrue("Note version request must enter handler", versionEntered.await(5, TimeUnit.SECONDS))
            nav.reloadChatIfInvalidated("c1")
            withTimeout(5_000L) { state.first { it.chats.single().messages.firstOrNull()?.text == "Hydrated #2" } }
            releaseVersion.countDown()
            val loadedState = withTimeout(5_000L) {
                state.first { cur -> cur.notes.single().versions.any { it.id == "v1" && it.loaded && it.body == "Historical v1 body" } }
            }
            assertTrue(loadedState.notes.single().versions.any { it.id == "v1" && it.body == "Historical v1 body" })
        } finally {
            releaseNote.countDown()
            releaseVersion.countDown()
            scope.coroutineContext[Job]?.cancelAndJoin()
            stopPoolServer(server)
        }
    }

    @Test
    fun lockedStateSkipsBackgroundChatAndNoteReloads(): Unit = runBlocking {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("a28_locked_ws"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
                ioDispatcher = Dispatchers.Unconfined,
            )
            val chat = ChatThread("c1", "Plan", "today", "14:30", emptyList(), emptyList(), messagesLoaded = false)
            val note = NoteItem(
                id = "notes/plan.md",
                path = "notes/plan.md",
                title = "plan.md",
                updated = "Recent",
                versions = listOf(NoteVersion("current", "@current", "", loaded = false)),
            )
            engine.seedWorkspace(emptyList(), listOf(note), emptyList(), listOf(chat))
            engine.attachTransport(
                object : SyncTransport {
                    override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse = SyncPushResponse(emptyList())

                    override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = SyncDeltaResponse(
                        cursor = 2L,
                        epoch = "e1",
                        chats = listOf(CachedChat(id = "c1", title = "Plan", updated = "14:35", updatedAt = "2026-12-15T14:35:00Z", messagesLoaded = false)),
                    )

                    override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
                },
            )
            val state = MutableStateFlow(
                TonaUiState(
                    showOnboarding = false,
                    isLocked = true,
                    chats = listOf(chat),
                    activeChatId = "c1",
                    notes = listOf(note),
                    activeNoteId = note.id,
                ),
            )
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            val chatReloads = AtomicInteger(0)
            val noteReloads = AtomicInteger(0)
            SyncCoordinator(
                host = host,
                connectivity = StaticConnectivityObserver(true),
                syncEngine = engine,
                onActiveNoteInvalidated = { noteReloads.incrementAndGet() },
                onActiveChatInvalidated = { chatReloads.incrementAndGet() },
            ).observe()

            engine.syncNow()

            assertEquals(0, chatReloads.get())
            assertEquals(0, noteReloads.get())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }

    @Test
    fun hlcDeletedAtTimestampIsPreservedByJsonAndSyncMappers() {
        val hlc = "2026-12-09T10:05:00.000000000Z-dev1"
        val expectedMs = Instant.parse("2026-12-09T10:05:00Z").toEpochMilli()

        val todosRoot = TonaJsonMappers.parseObject(
            """{"todos":[{"id":"t1","title":"Removed","done":false,"deleted_at":"$hlc"}]}""",
        )
        val parsedTodo = TonaJsonMappers.parseTodos(todosRoot).single()
        assertEquals(expectedMs, parsedTodo.deletedAt)

        val deltaRoot = TonaJsonMappers.parseObject(
            """{"protocol_version":1,"cursor":3,"epoch":"e1","todos":[{"id":"t1","title":"Removed","done":false,"deleted_at":"$hlc"}]}""",
        )
        val deltaTodo = SyncWireMappers.parseDeltaResponse(deltaRoot).todos.single()
        assertEquals(expectedMs, deltaTodo.deletedAt)
    }
}
