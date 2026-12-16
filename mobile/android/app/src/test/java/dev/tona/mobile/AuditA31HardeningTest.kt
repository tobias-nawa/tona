// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.ChatFallbackHydrator
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaRemoteDetailActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMerge
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class AuditA31HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun writeResponse(ex: HttpExchange, code: Int, contentType: String, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", contentType)
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    private fun newServer(): HttpServer = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).also {
        it.executor = Executors.newCachedThreadPool()
    }

    private fun stopServer(server: HttpServer) {
        server.stop(0)
        (server.executor as? java.util.concurrent.ExecutorService)?.shutdownNow()
    }

    private fun newEngine(name: String, client: TonaClient): SyncEngine = SyncEngine(
        OfflineWorkspaceStore(tempFolder.newFolder(name), coalesceDelayMs = 0L),
        StaticConnectivityObserver(true),
        ioDispatcher = Dispatchers.Unconfined,
    ).also { it.attachTransport(client) }

    @Test
    fun d7_001_concurrentPullTombstonePreventsResurrectionAcrossNoteDocAndChat() = runBlocking {
        val noteEntered = CountDownLatch(1)
        val noteRelease = CountDownLatch(1)
        val docEntered = CountDownLatch(1)
        val docRelease = CountDownLatch(1)
        val chatEntered = CountDownLatch(1)
        val chatRelease = CountDownLatch(1)
        val deltaBody = AtomicReference("""{"cursor":1,"epoch":"e1","reset":true}""")
        val server = newServer()
        server.createContext("/api/sync") { ex -> writeResponse(ex, 200, "application/json", deltaBody.get()) }
        server.createContext("/api/notes/page") { ex ->
            noteEntered.countDown()
            noteRelease.await(5, TimeUnit.SECONDS)
            writeResponse(ex, 200, "application/json", """{"path":"secret.md","title":"Secret","text":"Stale body","rev":"r5","sync_rev":5,"versions":[]}""")
        }
        server.createContext("/api/documents/d-secret") { ex ->
            docEntered.countDown()
            docRelease.await(5, TimeUnit.SECONDS)
            writeResponse(ex, 200, "application/json", """{"document":{"id":"d-secret","title":"Secret PDF","filename":"secret.pdf","folder":"Inbox","pages":2}}""")
        }
        server.createContext("/api/chats/c-secret") { ex ->
            if (ex.requestURI.path.endsWith("/canvas")) {
                writeResponse(ex, 200, "application/json", """{"widgets":[]}""")
            } else {
                chatEntered.countDown()
                chatRelease.await(5, TimeUnit.SECONDS)
                writeResponse(ex, 200, "application/json", """{"id":"c-secret","title":"Secret Chat","messages":[{"role":"user","content":"Stale msg"}]}""")
            }
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val engine = newEngine("d7001_tombstones", client)
            val note = NoteItem(
                id = "secret.md",
                path = "secret.md",
                title = "Secret",
                updated = "Today",
                versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "Old", loaded = true)),
                rev = "r5",
                syncRev = 5L,
            )
            val doc = DocumentItem("d-secret", "Secret PDF", "secret.pdf", "Inbox", "", "2 pp", 2, "", emptyList())
            val chat = ChatThread("c-secret", "Secret Chat", "today", "09:00", emptyList(), emptyList())
            engine.seedWorkspace(emptyList(), listOf(note), listOf(doc), listOf(chat))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(note), documents = listOf(doc), chats = listOf(chat)))

            val noteJob = scope.async { TonaRemoteDetailActions.loadNoteDetailAndCache(client, engine, note, state) }
            val docJob = scope.async { TonaRemoteDetailActions.loadDocumentDetailAndCache(client, engine, doc.id, state) }
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.replaceClient(client)
            val nav = NavigationCoordinator(host, engine)
            nav.selectChat(chat.id)

            assertTrue(noteEntered.await(5, TimeUnit.SECONDS))
            assertTrue(docEntered.await(5, TimeUnit.SECONDS))
            assertTrue(chatEntered.await(5, TimeUnit.SECONDS))

            val genBeforePull = engine.currentSyncMutationGeneration()
            deltaBody.set(
                """{"cursor":2,"epoch":"e1","reset":false,"notes":[{"path":"secret.md","scope":"local"}],"documents":[{"id":"d-secret","deleted":true}],"chats":[{"id":"c-secret","deleted":true}]}""",
            )
            engine.syncNow()
            assertTrue("syncMutationGeneration must advance on pullDelta", engine.currentSyncMutationGeneration() > genBeforePull)
            state.value = TonaRemoteActions.mergeSnapshotIntoUiState(state.value, engine.snapshot.value, engine)

            noteRelease.countDown()
            docRelease.countDown()
            chatRelease.countDown()
            noteJob.await()
            assertFalse("Stale document detail fetch must return false", docJob.await())
            waitUntil { engine.visibleChats().none { it.id == "c-secret" } }
            Thread.sleep(50L)

            assertTrue("Evicted note must not resurrect in SyncEngine", engine.visibleNotes().none { it.path == "secret.md" })
            assertTrue("Evicted note must not resurrect in UI state", state.value.notes.none { it.path == "secret.md" })
            assertTrue("Evicted doc must not resurrect in SyncEngine", engine.visibleDocuments().none { it.id == "d-secret" })
            assertTrue("Evicted doc must not resurrect in UI state", state.value.documents.none { it.id == "d-secret" })
            assertTrue("Evicted chat must not resurrect in SyncEngine", engine.visibleChats().none { it.id == "c-secret" })
            assertTrue("Evicted chat must not resurrect in UI state", state.value.chats.none { it.id == "c-secret" })
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            stopServer(server)
        }
    }

    @Test
    fun d7_001_concurrentNoteRevBumpPreservesNewerRevAndInvalidatedBody() = runBlocking {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val server = newServer()
        server.createContext("/api/sync") { ex ->
            val body = """{"cursor":10,"epoch":"e1","reset":false,"notes":[{"path":"plan.md","title":"Plan","rev":6}]}"""
            writeResponse(ex, 200, "application/json", body)
        }
        // A missing versions endpoint (404) now counts as eviction, so serve an empty list.
        server.createContext("/api/notes/versions") { ex -> writeResponse(ex, 200, "application/json", """{"versions":[]}""") }
        server.createContext("/api/notes/page") { ex ->
            entered.countDown()
            release.await(5, TimeUnit.SECONDS)
            writeResponse(ex, 200, "application/json", """{"path":"plan.md","title":"Plan","text":"Stale rev 5 body","rev":"r5","sync_rev":5,"versions":[]}""")
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val engine = newEngine("d7001_rev_bump", client)
            val noteV5 = NoteItem(
                id = "plan.md",
                path = "plan.md",
                title = "Plan",
                updated = "Today",
                rev = "r5",
                syncRev = 5L,
                versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "Old v5", loaded = true)),
            )
            engine.seedWorkspace(emptyList(), listOf(noteV5), emptyList(), emptyList())
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(noteV5)))

            val job = scope.async { TonaRemoteDetailActions.loadNoteDetailAndCache(client, engine, noteV5, state) }
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            engine.syncNow()
            state.value = TonaRemoteActions.mergeSnapshotIntoUiState(state.value, engine.snapshot.value, engine)

            val afterPull = engine.snapshot.value.notes.single()
            assertEquals(6L, afterPull.syncRev)
            assertFalse("Delta bump 5 -> 6 must invalidate cached body", afterPull.bodyLoaded)

            release.countDown()
            job.await()

            val finalCached = engine.snapshot.value.notes.single()
            assertEquals(6L, finalCached.syncRev)
            assertFalse("Stale rev 5 detail must not set bodyLoaded=true", finalCached.bodyLoaded)
            assertEquals("", finalCached.content)
            assertEquals(6L, state.value.notes.single().syncRev)
            assertFalse(state.value.notes.single().versions.last().loaded)

            // Direct SyncMerge guard: even without expectedSyncGeneration, mergeNotes rejects rev 5 over rev 6.
            val staleCached = CachedNote.fromNoteItem(noteV5.copy(versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "Rev5", loaded = true))))
            val merged = SyncMerge.mergeNotes(listOf(finalCached), listOf(staleCached), emptySet()).single()
            assertEquals(6L, merged.syncRev)
            assertFalse("mergeSingleNote must preserve invalidated bodyLoaded=false", merged.bodyLoaded)
            assertEquals("", merged.content)
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            stopServer(server)
        }
    }

    @Test
    fun d7_001_loadNoteVersionBodyAbortsWhenEvictedFromState() = runBlocking {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val server = newServer()
        server.createContext("/api/notes/version") { ex ->
            entered.countDown()
            release.await(5, TimeUnit.SECONDS)
            writeResponse(ex, 200, "application/json", """{"text":"Historic local body"}""")
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val engine = newEngine("d7001_version_evict", client)
            val note = NoteItem(
                id = "private.md",
                path = "private.md",
                title = "Private",
                updated = "Today",
                syncRev = 3L,
                versions = listOf(
                    NoteVersion("v1", "Yesterday", "", loaded = false),
                    NoteVersion("current", CachedNote.LABEL_CURRENT, "Body", loaded = true),
                ),
            )
            engine.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(note)))

            val job = scope.async { TonaRemoteDetailActions.loadNoteVersionBody(client, engine, note, "v1", state) }
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            // Evict from state.value.notes (and engine) while version fetch is in flight.
            state.value = state.value.copy(notes = emptyList())
            engine.evictCachedNote(note.path)
            release.countDown()
            job.await()

            assertTrue("Evicted note must stay absent from state", state.value.notes.isEmpty())
            assertTrue("Evicted note must stay absent from SyncEngine", engine.visibleNotes().isEmpty())

            // Even if engine generation did not advance, absence from state.value.notes must abort.
            val stateEmpty = MutableStateFlow(TonaUiState(showOnboarding = false, notes = emptyList()))
            TonaRemoteDetailActions.loadNoteVersionBody(client, engine, note, "v1", stateEmpty)
            assertTrue("Missing note in state must not resurrect into SyncEngine", engine.visibleNotes().isEmpty())
            assertTrue("Missing note in state must not resurrect into UI state", stateEmpty.value.notes.isEmpty())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            stopServer(server)
        }
    }

    @Test
    fun d7_001_reconcileStreamedChatTransientErrorDoesNotResurrectEvictedChat() = runBlocking {
        val streamEntered = CountDownLatch(1)
        val streamRelease = CountDownLatch(1)
        val server = newServer()
        server.createContext("/api/sync") { ex ->
            writeResponse(ex, 200, "application/json", """{"cursor":5,"epoch":"e1","reset":false,"chats":[{"id":"c-stream","deleted":true}]}""")
        }
        server.createContext("/api/chats/c-stream") { ex ->
            if (ex.requestMethod == "POST" && ex.requestURI.path.endsWith("/messages")) {
                streamEntered.countDown()
                streamRelease.await(5, TimeUnit.SECONDS)
                val sse = "event: delta\ndata: {\"text\":\"Partial reply\"}\n\nevent: done\ndata: {}\n\n"
                writeResponse(ex, 200, "text/event-stream", sse)
            } else {
                // Transient 503 during post-stream reconciliation GET.
                writeResponse(ex, 503, "application/json", """{"error":"temporary outage"}""")
            }
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val engine = newEngine("d7001_stream_evict", client)
            val chat = ChatThread(
                id = "c-stream",
                title = "Live Thread",
                group = "today",
                updated = "10:00",
                messages = listOf(ChatMessage("m0", "user", "Hello")),
                widgets = emptyList(),
                messagesLoaded = true,
            )
            engine.seedWorkspace(emptyList(), emptyList(), emptyList(), listOf(chat))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(chat), activeChatId = "c-stream"))

            val streamJob = scope.async {
                TonaRemoteDetailActions.streamLiveMessage(client, engine, "Follow up", state, MutableStateFlow(""))
            }
            assertTrue(streamEntered.await(5, TimeUnit.SECONDS))
            // Concurrent delta pull evicts c-stream while SSE stream is active.
            engine.syncNow()
            state.value = TonaRemoteActions.mergeSnapshotIntoUiState(state.value, engine.snapshot.value, engine)
            assertTrue("While streaming, UI temporarily shields active chat", state.value.chats.any { it.id == "c-stream" })
            assertTrue("SyncEngine must already have evicted c-stream", engine.visibleChats().none { it.id == "c-stream" })

            streamRelease.countDown()
            streamJob.await()

            assertFalse(state.value.isStreaming)
            assertTrue("Transient 503 must not resurrect c-stream in SyncEngine", engine.visibleChats().none { it.id == "c-stream" })
            assertTrue("Evicted chat must be removed from TonaUiState after stream ends", state.value.chats.none { it.id == "c-stream" })
            assertNull("activeChatId must clear when evicted chat is removed", state.value.activeChatId)
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            stopServer(server)
        }
    }

    @Test
    fun d7_002_chatFallbackHydratorPartial503Evicts403AndPreservesRemainingChats() = runBlocking {
        val server = newServer()
        server.createContext("/api/devices/info") { writeResponse(it, 200, "application/json", """{"api_version":1,"min_client_api":1,"capabilities":[]}""") }
        server.createContext("/api/models") { writeResponse(it, 200, "application/json", """{"models":[]}""") }
        server.createContext("/api/todos") { writeResponse(it, 200, "application/json", """{"todos":[]}""") }
        server.createContext("/api/documents") { writeResponse(it, 200, "application/json", """{"documents":[]}""") }
        server.createContext("/api/notes") { writeResponse(it, 200, "application/json", """{"tree":[]}""") }
        server.createContext("/api/chats") { ex ->
            when (ex.requestURI.path) {
                "/api/chats" -> writeResponse(
                    ex,
                    200,
                    "application/json",
                    """{"chats":[{"id":"c-ok","title":"OK"},{"id":"c-local","title":"Local"},{"id":"c-busy","title":"Busy"}]}""",
                )
                "/api/chats/c-ok" -> writeResponse(
                    ex,
                    200,
                    "application/json",
                    """{"id":"c-ok","title":"OK Updated","messages":[{"role":"user","content":"Fresh"}]}""",
                )
                "/api/chats/c-ok/canvas" -> writeResponse(ex, 200, "application/json", """{"widgets":[]}""")
                "/api/chats/c-local" -> writeResponse(ex, 403, "application/json", """{"error":"local scope"}""")
                "/api/chats/c-busy" -> writeResponse(ex, 503, "application/json", """{"error":"busy"}""")
                else -> writeResponse(ex, 404, "application/json", """{"error":"not found"}""")
            }
        }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val engine = newEngine("d7002_partial_503", client)
            val chatOk = ChatThread("c-ok", "OK", "today", "09:00", listOf(ChatMessage("m1", "user", "Old")), emptyList(), messagesLoaded = true)
            val chatLocal = ChatThread("c-local", "Local", "today", "09:00", listOf(ChatMessage("m2", "user", "Secret")), emptyList(), messagesLoaded = true)
            val chatBusy = ChatThread("c-busy", "Busy", "today", "09:00", listOf(ChatMessage("m3", "user", "Keep me")), emptyList(), messagesLoaded = true)
            val chatExtra = ChatThread("c-extra", "Extra Cached", "today", "08:00", listOf(ChatMessage("m4", "user", "Survive")), emptyList(), messagesLoaded = true)
            val seeded = listOf(chatOk, chatLocal, chatBusy, chatExtra)
            engine.seedWorkspace(emptyList(), emptyList(), emptyList(), seeded)
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = seeded, activeChatId = "c-local"))

            // Direct hydrator test: partial 503 must return null while evicting 403 and upserting verified chats.
            val ctx = ChatFallbackHydrator.HydrationContext(
                syncEngine = engine,
                state = state,
                transportGen = engine.currentTransportGeneration(),
                expectedSyncGeneration = engine.currentSyncMutationGeneration(),
                isCurrent = { true },
            )
            val authoritative = ChatFallbackHydrator.loadVerifiedSharedChats(
                client,
                listOf(chatOk, chatLocal, chatBusy),
                ctx,
            )
            assertNull("Partial 503 must return null authoritative chat list", authoritative)
            assertTrue("403 chat must be evicted from SyncEngine", engine.visibleChats().none { it.id == "c-local" })
            assertTrue("403 chat must be evicted from UI state", state.value.chats.none { it.id == "c-local" })
            assertEquals(setOf("c-ok", "c-busy", "c-extra"), engine.visibleChats().map { it.id }.toSet())
            assertEquals(listOf("Fresh"), engine.visibleChats().first { it.id == "c-ok" }.messages.map { it.text })

            // Full REST fallback via fetchRemoteSnapshot must also preserve c-busy and c-extra.
            engine.seedWorkspace(emptyList(), emptyList(), emptyList(), seeded)
            state.value = TonaUiState(showOnboarding = false, chats = seeded, activeChatId = "c-busy")
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertTrue("403 chat must stay evicted after REST fallback", engine.visibleChats().none { it.id == "c-local" })
            assertTrue("403 chat must stay evicted from UI state", state.value.chats.none { it.id == "c-local" })
            assertEquals(setOf("c-ok", "c-busy", "c-extra"), engine.visibleChats().map { it.id }.toSet())
            assertEquals(setOf("c-ok", "c-busy", "c-extra"), state.value.chats.map { it.id }.toSet())
            assertEquals(listOf("Fresh"), state.value.chats.first { it.id == "c-ok" }.messages.map { it.text })
            assertEquals(listOf("Keep me"), state.value.chats.first { it.id == "c-busy" }.messages.map { it.text })
        } finally {
            stopServer(server)
        }
    }

    @Test
    fun d7_001_fetchRemoteSnapshotHydrateAndRestFallbackDropStaleWritesOnConcurrentPull() = runBlocking {
        val getChatEntered = CountDownLatch(1)
        val getChatRelease = CountDownLatch(1)
        val listNotesEntered = CountDownLatch(1)
        val listNotesRelease = CountDownLatch(1)
        val syncMode = AtomicReference("initial")
        val server = newServer()
        server.createContext("/api/devices/info") { ex ->
            val caps = if (syncMode.get() == "rest") "[]" else """["sync_v1"]"""
            writeResponse(ex, 200, "application/json", """{"api_version":1,"min_client_api":1,"capabilities":$caps}""")
        }
        server.createContext("/api/models") { writeResponse(it, 200, "application/json", """{"models":[]}""") }
        server.createContext("/api/sync") { ex ->
            val body = if (syncMode.get() == "initial") {
                """{"cursor":1,"epoch":"e1","reset":true,"chats":[{"id":"c-hyd","title":"Hydrate Me"}]}"""
            } else {
                """{"cursor":2,"epoch":"e1","reset":false,"chats":[{"id":"c-hyd","deleted":true}],"notes":[{"path":"rest-secret.md","scope":"local"}]}"""
            }
            writeResponse(ex, 200, "application/json", body)
        }
        server.createContext("/api/chats") { ex ->
            when (ex.requestURI.path) {
                "/api/chats" -> writeResponse(ex, 200, "application/json", """{"chats":[]}""")
                "/api/chats/c-hyd" -> {
                    getChatEntered.countDown()
                    getChatRelease.await(5, TimeUnit.SECONDS)
                    writeResponse(ex, 200, "application/json", """{"id":"c-hyd","title":"Hydrate Me","messages":[{"role":"user","content":"Stale"}]}""")
                }
                "/api/chats/c-hyd/canvas" -> writeResponse(ex, 200, "application/json", """{"widgets":[]}""")
                else -> writeResponse(ex, 404, "application/json", """{"error":"not found"}""")
            }
        }
        server.createContext("/api/todos") { writeResponse(it, 200, "application/json", """{"todos":[]}""") }
        server.createContext("/api/documents") { writeResponse(it, 200, "application/json", """{"documents":[]}""") }
        server.createContext("/api/notes") { ex ->
            listNotesEntered.countDown()
            listNotesRelease.await(5, TimeUnit.SECONDS)
            writeResponse(ex, 200, "application/json", """{"tree":[{"name":"rest-secret.md","path":"rest-secret.md","type":"file"}]}""")
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val engine = newEngine("d7001_snapshot_races", client)
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))

            val hydrateJob = scope.async { TonaRemoteActions.fetchRemoteSnapshot(client, engine, state) }
            assertTrue(getChatEntered.await(5, TimeUnit.SECONDS))
            syncMode.set("evict")
            engine.syncNow()
            getChatRelease.countDown()
            hydrateJob.await()
            assertTrue("Evicted c-hyd must not resurrect in SyncEngine", engine.visibleChats().none { it.id == "c-hyd" })
            assertTrue("Evicted c-hyd must not resurrect in UI state", state.value.chats.none { it.id == "c-hyd" })

            val secretNote = NoteItem("rest-secret.md", "rest-secret.md", "Secret", "Today", versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "Old", loaded = true)))
            engine.seedWorkspace(emptyList(), listOf(secretNote), emptyList(), emptyList())
            state.value = state.value.copy(notes = listOf(secretNote))
            syncMode.set("rest")
            val fallbackJob = scope.async { TonaRemoteActions.fetchRemoteSnapshot(client, engine, state) }
            assertTrue(listNotesEntered.await(5, TimeUnit.SECONDS))
            engine.syncNow()
            state.value = TonaRemoteActions.mergeSnapshotIntoUiState(state.value, engine.snapshot.value, engine)
            listNotesRelease.countDown()
            fallbackJob.await()
            assertTrue("Stale REST fallback must not resurrect rest-secret.md in SyncEngine", engine.visibleNotes().none { it.path == "rest-secret.md" })
            assertTrue("Stale REST fallback must not resurrect rest-secret.md in UI state", state.value.notes.none { it.path == "rest-secret.md" })
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            stopServer(server)
        }
    }

    private fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!predicate()) {
            if (System.currentTimeMillis() > deadline) error("Condition not satisfied within $timeoutMs ms")
            Thread.sleep(10L)
        }
    }
}
