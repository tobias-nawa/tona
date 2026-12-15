// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.CalcHistoryEntry
import dev.tona.mobile.data.CanvasWidget
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.LocalScopeExcludedException
import dev.tona.mobile.data.LocalScopeFilters
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaRemoteDetailActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.isAllLocalChat
import dev.tona.mobile.sync.CachedChat
import dev.tona.mobile.sync.CachedDocument
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.NoteConflictNotice
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.QuarantinedSyncOp
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPhase
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.WorkspaceSnapshot
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class AuditA29HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun writeJson(ex: HttpExchange, code: Int, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    @Test
    fun d7_1_syncV1UploadFailureWithCompletedPullSkipsRestFallback() = runBlocking {
        val restChatsHits = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/devices/info") { writeJson(it, 200, """{"api_version":1,"min_client_api":1,"capabilities":["sync_v1"]}""") }
        server.createContext("/api/models") { writeJson(it, 200, """{"models":[]}""") }
        server.createContext("/api/documents") { writeJson(it, 503, """{"message":"storage busy"}""") }
        server.createContext("/api/sync") {
            writeJson(
                it,
                200,
                """{"protocol_version":1,"cursor":7,"epoch":"ep-d71","reset":false,"todos":[],"notes":[],"documents":[],"chats":[{"id":"chat-shared","title":"Shared","updated_at":"2026-12-01T10:00:00Z"}]}""",
            )
        }
        server.createContext("/api/chats/chat-shared") {
            writeJson(it, 200, """{"id":"chat-shared","title":"Shared","messages":[{"role":"user","content":"Hello"}]}""")
        }
        server.createContext("/api/chats/chat-shared/canvas") { writeJson(it, 200, """{"widgets":[]}""") }
        server.createContext("/api/chats") {
            restChatsHits.incrementAndGet()
            writeJson(it, 200, """{"chats":[{"id":"chat-shared","title":"Shared"},{"id":"chat-local","title":"Private Local"}]}""")
        }
        server.start()
        try {
            val wsDir = tempFolder.newFolder("d71_sync_upload_fail")
            val store = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
            val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)
            engine.queueUpload("receipt.pdf", "application/pdf", byteArrayOf(1, 2, 3))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))
            val beforePullGen = engine.currentPullGeneration()
            val directSync = engine.syncNow()
            assertTrue("Upload failure must report Error phase from syncNow", directSync.phase is SyncPhase.Error)
            assertTrue("pullGeneration must advance even when upload fails", directSync.pullGeneration > beforePullGen)

            val beforeRefreshPullGen = engine.currentPullGeneration()
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)

            assertEquals("Completed sync_v1 pull must never fall back to GET /api/chats", 0, restChatsHits.get())
            assertTrue("pullGeneration must advance after fetchRemoteSnapshot pullDelta", engine.currentPullGeneration() > beforeRefreshPullGen)
            assertEquals(engine.currentPullGeneration(), engine.status.value.pullGeneration)
            assertEquals("Failed upload must stay queued", 1, engine.status.value.pendingUploadsCount)
            assertEquals(listOf("chat-shared"), engine.visibleChats().map { it.id })
            assertEquals(listOf("chat-shared"), state.value.chats.map { it.id })
            val persisted = wsDir.resolve("workspace.json").readText()
            assertFalse("All-local chat must not be persisted", persisted.contains("chat-local"))
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun d7_1_restFallbackVerifiesChatScopeEvictsAllLocalAndFailsClosed() = runBlocking {
        val transientOnly = AtomicBoolean(false)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/devices/info") { writeJson(it, 200, """{"api_version":1,"min_client_api":1,"capabilities":[]}""") }
        server.createContext("/api/models") { writeJson(it, 200, """{"models":[]}""") }
        server.createContext("/api/todos") { writeJson(it, 200, """{"todos":[]}""") }
        server.createContext("/api/documents") { writeJson(it, 200, """{"documents":[]}""") }
        server.createContext("/api/notes") { writeJson(it, 200, """{"tree":[]}""") }
        server.createContext("/api/chats") {
            val body = if (transientOnly.get()) {
                """{"chats":[{"id":"chat-unverified","title":"Unverified Secret"}]}"""
            } else {
                """{"chats":[{"id":"chat-shared","title":"Shared"},{"id":"chat-all-local","title":"Local Secret"},{"id":"chat-403","title":"Forbidden"},{"id":"chat-transient","title":"Transient Secret"}]}"""
            }
            writeJson(it, 200, body)
        }
        server.createContext("/api/chats/chat-shared") {
            writeJson(it, 200, """{"id":"chat-shared","title":"Shared","messages":[{"role":"user","content":"Public"}]}""")
        }
        server.createContext("/api/chats/chat-shared/canvas") { writeJson(it, 200, """{"widgets":[]}""") }
        server.createContext("/api/chats/chat-all-local") {
            // Exact Go wire JSON: no top-level "scope" field.
            writeJson(it, 200, """{"id":"chat-all-local","title":"Local Secret","messages":[{"role":"user","content":"Secret","scope":"local"},{"role":"compact","content":"Summary"}]}""")
        }
        server.createContext("/api/chats/chat-403") { writeJson(it, 403, """{"message":"forbidden"}""") }
        server.createContext("/api/chats/chat-transient") { writeJson(it, 503, """{"message":"retry"}""") }
        server.createContext("/api/chats/chat-unverified") { writeJson(it, 503, """{"message":"retry"}""") }
        server.start()
        try {
            val wsDir = tempFolder.newFolder("d71_rest_fallback")
            val store = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
            val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)
            val staleLocal = ChatThread("chat-all-local", "Local Secret", "today", "now", emptyList(), emptyList())
            val stale403 = ChatThread("chat-403", "Forbidden", "today", "now", emptyList(), emptyList())
            engine.seedWorkspace(emptyList(), emptyList(), emptyList(), listOf(staleLocal, stale403))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(staleLocal, stale403), activeChatId = "chat-all-local"))

            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)

            assertEquals(listOf("chat-shared"), engine.visibleChats().map { it.id })
            assertEquals(listOf("chat-shared"), state.value.chats.map { it.id })
            val disk = wsDir.resolve("workspace.json").readText()
            assertFalse(disk.contains("chat-all-local"))
            assertFalse(disk.contains("chat-403"))
            assertFalse(disk.contains("chat-transient"))

            // When all REST list chats fail scope verification transiently, fail closed and never persist them.
            val freshDir = tempFolder.newFolder("d71_rest_fail_closed")
            val freshEngine = SyncEngine(OfflineWorkspaceStore(freshDir, coalesceDelayMs = 0L), StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
            freshEngine.attachTransport(client)
            val freshState = MutableStateFlow(TonaUiState(showOnboarding = false))
            transientOnly.set(true)
            TonaRemoteActions.fetchRemoteSnapshot(client, freshEngine, freshState)
            assertTrue(freshEngine.visibleChats().isEmpty())
            assertTrue(freshState.value.chats.isEmpty())
            val freshDisk = freshDir.resolve("workspace.json")
            assertFalse(freshDisk.exists() && freshDisk.readText().contains("chat-unverified"))
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun d7_2_parseChatDetailRedactsAutoDerivedLocalFirstMessageTitle() {
        val longLocalPrompt = "Confidential   payroll\tnumbers\u202Efor every executive in twenty twenty six headquarters review"
        val autoLongTitle = LocalScopeFilters.titleFromMessage(longLocalPrompt)
        assertTrue(autoLongTitle.codePointCount(0, autoLongTitle.length) <= 60)
        assertEquals("Confidential payroll numbers for every executive in twenty", autoLongTitle)
        assertEquals("a".repeat(60), LocalScopeFilters.titleFromMessage("a".repeat(75)))

        val autoJson = TonaJsonMappers.parseObject(
            """
            {
              "id": "c-mixed",
              "title": "$autoLongTitle",
              "messages": [
                {"role": "user", "content": "Confidential   payroll\tnumbers\u202Efor every executive in twenty twenty six headquarters review", "scope": "local"},
                {"role": "user", "content": "Shared follow-up"}
              ]
            }
            """.trimIndent(),
        )
        val parsedEn = TonaJsonMappers.parseChatDetail(autoJson)
        assertEquals("Untitled chat", parsedEn.title)
        assertEquals(listOf("Shared follow-up"), parsedEn.messages.map { it.text })

        val parsedDe = TonaJsonMappers.parseChatDetail(autoJson) { id ->
            if (id == R.string.untitled_chat) "Unbenannter Chat" else ""
        }
        assertEquals("Unbenannter Chat", parsedDe.title)

        // Explicitly renamed title must be preserved (matching Go chats.Chat.SafeTitle).
        val renamedJson = TonaJsonMappers.parseObject(
            """
            {
              "id": "c-renamed",
              "title": "Quarterly Review",
              "messages": [
                {"role": "user", "content": "Private first prompt", "scope": "local"},
                {"role": "user", "content": "Public follow-up"}
              ]
            }
            """.trimIndent(),
        )
        assertEquals("Quarterly Review", TonaJsonMappers.parseChatDetail(renamedJson).title)
    }

    @Test
    fun d7_3_loadNoteVersionRejectsFrontmatterAndScopeLocalAndEvictsDetail() = runBlocking {
        assertTrue(LocalScopeFilters.hasLocalNoteFrontmatter("---\nscope: local\n---\nSecret"))
        assertTrue(LocalScopeFilters.hasLocalNoteFrontmatter("---\r\ntitle: Diary\r\nSCOPE: \"LOCAL\"\r\n---\r\nSecret"))
        assertTrue(LocalScopeFilters.hasLocalNoteFrontmatter("---\nscope: 'local'\n...\nSecret"))
        assertFalse(LocalScopeFilters.hasLocalNoteFrontmatter("---\nscope: shared\n---\nPublic"))
        assertFalse(LocalScopeFilters.hasLocalNoteFrontmatter("No header\n---\nscope: local\n---"))
        assertFalse(LocalScopeFilters.hasLocalNoteFrontmatter("---\ntitle: Hi\n---\nscope: local"))
        assertFalse(LocalScopeFilters.hasLocalNoteFrontmatter("---\n" + "k: v\n".repeat(40) + "scope: local\n---\n"))

        val mode = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/notes/version") { ex ->
            when (mode.get()) {
                // Exact Go wire JSON: GET /api/notes/version only returns {"text": "..."}, no "scope".
                0 -> writeJson(ex, 200, """{"text":"---\nscope: local\n---\nSecret revision body"}""")
                1 -> writeJson(ex, 200, """{"text":"Plain body","scope":"local"}""")
                2 -> writeJson(ex, 403, """{"message":"forbidden"}""")
                else -> writeJson(ex, 404, """{"message":"not found"}""")
            }
        }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            for (caseIdx in 0..3) {
                mode.set(caseIdx)
                val ex = runCatching { client.loadNoteVersion("Private/Note", "v1") }.exceptionOrNull()
                if (caseIdx <= 1) {
                    assertTrue("Case $caseIdx must throw LocalScopeExcludedException", ex is LocalScopeExcludedException)
                }
                val wsDir = tempFolder.newFolder("d73_evict_$caseIdx")
                val engine = SyncEngine(OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L), StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
                engine.attachTransport(client)
                val note = NoteItem(
                    id = "Private/Note",
                    path = "Private/Note",
                    title = "Note",
                    updated = "now",
                    versions = listOf(NoteVersion("v1", "v1", "", loaded = false), NoteVersion("current", "@current", "Public", loaded = true)),
                )
                engine.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())
                val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(note), activeNoteId = note.id))

                TonaRemoteDetailActions.loadNoteVersionBody(client, engine, note, "v1", state)

                assertTrue("Case $caseIdx must evict note from engine", engine.visibleNotes().isEmpty())
                assertTrue("Case $caseIdx must evict note from UI state", state.value.notes.isEmpty())
                assertNull("Case $caseIdx must clear activeNoteId", state.value.activeNoteId)
                val disk = wsDir.resolve("workspace.json").readText()
                assertFalse("Case $caseIdx must not persist Secret revision body", disk.contains("Secret revision body"))
            }
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun d6_1_allLocalChatWithoutTopLevelScopeEvictsChatAndClosesCanvas() = runBlocking {
        assertTrue(isAllLocalChat(TonaJsonMappers.parseObject("""{"id":"c1","messages":[{"role":"user","content":"A","scope":"local"},{"role":"compact","content":"B"}]}""")))
        assertTrue(isAllLocalChat(TonaJsonMappers.parseObject("""{"id":"c2","messages":[{"role":"compact","content":"Only compact"}]}""")))
        assertFalse(isAllLocalChat(TonaJsonMappers.parseObject("""{"id":"c3","messages":[]}""")))
        assertFalse(isAllLocalChat(TonaJsonMappers.parseObject("""{"id":"c4","messages":[{"role":"user","content":"A","scope":"local"},{"role":"assistant","content":"Shared"}]}""")))

        val canvasHits = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/chats/c-local") {
            // Exact Go wire JSON: no top-level "scope".
            writeJson(it, 200, """{"id":"c-local","title":"Secret","messages":[{"role":"user","content":"Private","scope":"local"},{"role":"compact","content":"Summary"}]}""")
        }
        server.createContext("/api/chats/c-local/canvas") {
            canvasHits.incrementAndGet()
            writeJson(it, 200, """{"widgets":[]}""")
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val err = runCatching { client.getChat("c-local") }.exceptionOrNull()
            assertTrue("getChat must throw LocalScopeExcludedException", err is LocalScopeExcludedException)
            assertEquals("Canvas must never be fetched for all-local chat", 0, canvasHits.get())

            val engine = SyncEngine(OfflineWorkspaceStore(tempFolder.newFolder("d61_evict"), coalesceDelayMs = 0L), StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
            engine.attachTransport(client)
            val widget = CanvasWidget.Calculator("w1", "Calc", "1+1", listOf(CalcHistoryEntry("1+1", "2")))
            val cached = ChatThread("c-local", "Secret", "today", "now", listOf(ChatMessage("m1", "user", "old")), listOf(widget))
            engine.seedWorkspace(emptyList(), emptyList(), emptyList(), listOf(cached))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(cached), activeChatId = "c-local", canvasOpen = true))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.replaceClient(client)
            val nav = NavigationCoordinator(host, engine)

            nav.selectChat("c-local")
            val deadline = System.currentTimeMillis() + 3_000L
            while (System.currentTimeMillis() < deadline && (engine.visibleChats().isNotEmpty() || state.value.chats.isNotEmpty())) {
                Thread.sleep(10L)
            }

            assertTrue(engine.visibleChats().isEmpty())
            assertTrue(state.value.chats.isEmpty())
            assertNull(state.value.activeChatId)
            assertFalse("Evicting active chat must close canvas sheet", state.value.canvasOpen)
            assertEquals(0, canvasHits.get())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun d6_2_initialCursorZeroPullPromotesToResetEvictingStaleRestItemsWhilePreservingOutbox() = runBlocking {
        val wsDir = tempFolder.newFolder("d62_cursor_zero")
        val store = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
        val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)

        // Pre-seed stale REST-cached entities at cursor == 0.
        engine.seedWorkspace(
            todos = listOf(TodoItem("t-stale", "Stale local todo", false, "today", "", "General")),
            notes = listOf(
                NoteItem("notes/stale.md", "notes/stale.md", "Stale", "now", versions = listOf(NoteVersion("current", "@current", "stale", true))),
                NoteItem("notes/pending.md", "notes/pending.md", "Pending", "now", versions = listOf(NoteVersion("current", "@current", "v1", true))),
            ),
            documents = listOf(DocumentItem("d-stale", "Stale Doc", "s.pdf", "Inbox", "now", "1 pp", 1, "", emptyList())),
            chats = listOf(ChatThread("c-stale", "Stale Local Chat", "today", "now", emptyList(), emptyList())),
        )
        val pendingTodo = engine.upsertTodo("Pending offline todo", "today", "", "General")
        engine.saveNote(engine.visibleNotes().first { it.path == "notes/pending.md" }, "Unsynced draft", 0)
        assertEquals(0L, engine.snapshot.value.syncCursor)

        // Go GET /api/sync?since=0 returns live shared items with reset: false and zero tombstones.
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>) = SyncPushResponse(emptyList())
                override suspend fun pullSync(since: Long, epoch: String) = SyncDeltaResponse(
                    cursor = 12L,
                    epoch = "ep-init",
                    reset = false,
                    todos = listOf(CachedTodo("t-live", "Live shared todo", false)),
                    notes = listOf(CachedNote("notes/live.md", "notes/live.md", "Live", syncRev = 2L)),
                    documents = listOf(CachedDocument("d-live", "Live Doc", "live.pdf", "Inbox", "2026-12-01", "1 pp", 1)),
                    chats = listOf(CachedChat("c-live", "Live Shared Chat")),
                )
                override suspend fun uploadDocument(filename: String, bytes: ByteArray) = error("unused")
            },
        )
        engine.syncNow()

        assertEquals(setOf("t-live", pendingTodo.id), engine.visibleTodos().map { it.id }.toSet())
        assertEquals(setOf("notes/live.md", "notes/pending.md"), engine.visibleNotes().map { it.path }.toSet())
        assertEquals(listOf("d-live"), engine.visibleDocuments().map { it.id })
        assertEquals(listOf("c-live"), engine.visibleChats().map { it.id })
        val disk = wsDir.resolve("workspace.json").readText()
        assertFalse(disk.contains("t-stale"))
        assertFalse(disk.contains("notes/stale.md"))
        assertFalse(disk.contains("d-stale"))
        assertFalse(disk.contains("c-stale"))
    }

    @Test
    fun d6_3_resetSnapshotScrubsOrphanedQuarantinedOpsAndConflictNotices() = runBlocking {
        val pendingOp = SyncOperation("op-p", SyncOpKind.TODO_PATCH, "t-pending", 10L, payload = JsonObject(emptyMap()))
        val base = WorkspaceSnapshot(
            syncCursor = 10L,
            syncEpoch = "ep-1",
            todos = listOf(
                CachedTodo("t-keep", "Keep", false),
                CachedTodo("t-gone", "Gone", false),
                CachedTodo("t-pending", "Pending", false),
            ),
            notes = listOf(
                CachedNote("notes/keep.md", "notes/keep.md", "Keep"),
                CachedNote("notes/gone.md", "notes/gone.md", "Gone"),
            ),
            outbox = listOf(pendingOp),
            quarantinedOps = listOf(
                QuarantinedSyncOp("q-todo-keep", SyncOpKind.TODO_PATCH, "t-keep", "err", 1L),
                QuarantinedSyncOp("q-todo-pending", SyncOpKind.TODO_PATCH, "t-pending", "err", 2L),
                QuarantinedSyncOp("q-todo-gone", SyncOpKind.TODO_PATCH, "t-gone", "err", 3L),
                QuarantinedSyncOp("q-todo-upsert", SyncOpKind.TODO_UPSERT, "t-orphan", "invalid", 4L),
                QuarantinedSyncOp("q-note-keep", SyncOpKind.NOTE_SAVE, "/notes/keep.md#sec", "err", 5L),
                QuarantinedSyncOp("q-note-gone", SyncOpKind.NOTE_SAVE, "notes/gone.md", "err", 6L),
            ),
            conflictNotices = listOf(
                NoteConflictNotice("notes/keep.md#top", "notes/keep (conflict).md"),
                NoteConflictNotice("notes/gone.md", "notes/gone (conflict).md"),
            ),
        )
        val resetDelta = SyncDeltaResponse(
            cursor = 20L,
            epoch = "ep-1",
            reset = true,
            todos = listOf(CachedTodo("t-keep", "Keep", false)),
            notes = listOf(CachedNote("notes/keep.md", "notes/keep.md", "Keep")),
        )

        val scrubbed = SyncMutations.applyDelta(base, resetDelta)
        assertEquals(
            setOf("q-todo-keep", "q-todo-pending", "q-note-keep"),
            scrubbed.quarantinedOps.map { it.opId }.toSet(),
        )
        assertEquals(
            listOf("notes/keep (conflict).md"),
            scrubbed.conflictNotices.map { it.conflictPath },
        )

        // Same-epoch needsResetPull keeps rejected todo.upsert; epoch change prunes it.
        val sameEpochNeedsReset = SyncMutations.applyDelta(base.copy(needsResetPull = true), resetDelta)
        assertTrue(sameEpochNeedsReset.quarantinedOps.any { it.opId == "q-todo-upsert" })
        val changedEpochReset = SyncMutations.applyDelta(base.copy(needsResetPull = true), resetDelta.copy(epoch = "ep-2"))
        assertTrue(changedEpochReset.quarantinedOps.none { it.opId == "q-todo-upsert" })

        // Verify SyncEngine persists scrubbed conflictNotices and clears orphaned conflictCopies on reset pull.
        val wsDir = tempFolder.newFolder("d63_engine_scrub")
        val store = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
        store.save(base)
        val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>) = SyncPushResponse(emptyList())
                override suspend fun pullSync(since: Long, epoch: String) = resetDelta
                override suspend fun uploadDocument(filename: String, bytes: ByteArray) = error("unused")
            },
        )
        val status = engine.syncNow()
        assertEquals(listOf("notes/keep (conflict).md"), status.conflictCopies)
        val disk = wsDir.resolve("workspace.json").readText()
        assertFalse(disk.contains("notes/gone"))
        assertFalse(disk.contains("t-gone"))
    }
}
