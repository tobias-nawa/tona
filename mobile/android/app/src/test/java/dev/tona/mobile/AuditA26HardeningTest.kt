// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Intent
import android.text.SpannableString
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.PairingParseResult
import dev.tona.mobile.data.PairingUrl
import dev.tona.mobile.data.SearchHitItem
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.SseDeltaAccumulator
import dev.tona.mobile.data.SseEvent
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoStep
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteDetailActions
import dev.tona.mobile.data.TonaStateReducers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.CachedChat
import dev.tona.mobile.sync.CachedDocument
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.NoteSaveRequest
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.QuarantinedSyncOp
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMerge
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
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
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.IOException
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicBoolean

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AuditA26HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private fun writeResponse(ex: HttpExchange, code: Int, contentType: String, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", contentType)
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    @Test
    fun localScopePushAndQuarantineNeverPersistPathOrSurfaceNotice() = runBlocking {
        val wsDir = tempFolder.newFolder("a26_local_quarantine")
        val store = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
        store.save(WorkspaceSnapshot(syncCursor = 1L, syncEpoch = "e1"))
        val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        val secretNote = NoteItem("notes/local-secret.md", "notes/local-secret.md", "Secret", "Today", versions = listOf(NoteVersion("current", "@current", "top secret", true)))
        val keepNote = NoteItem("notes/shared-keep.md", "notes/shared-keep.md", "Keep", "Today", versions = listOf(NoteVersion("current", "@current", "shared", true)))
        engine.seedWorkspace(emptyList(), listOf(secretNote, keepNote), emptyList(), emptyList())
        engine.saveNote(secretNote, "edited secret", 0)
        engine.saveNote(keepNote, "edited shared", 0)

        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                    SyncPushResponse(
                        results = ops.map { op ->
                            if (op.entityId == secretNote.path) {
                                SyncPushOpResult(op.opId, "rejected", error = "note is local-only")
                            } else {
                                SyncPushOpResult(op.opId, "rejected", error = "invalid note text")
                            }
                        },
                    )

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                    SyncDeltaResponse(cursor = 5L, epoch = "e1")

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )
        val status = engine.syncNow()

        assertTrue(engine.snapshot.value.notes.none { it.path == secretNote.path })
        assertTrue(engine.snapshot.value.quarantinedOps.none { it.entityId == secretNote.path })
        assertTrue(status.rejectedNotices.none { it.contains(secretNote.path) })
        assertEquals(listOf(keepNote.path), engine.snapshot.value.quarantinedOps.map { it.entityId })
        assertTrue(status.rejectedNotices.any { it.contains(keepNote.path) })
        val diskJson = wsDir.resolve("workspace.json").readText()
        assertFalse("Local-scope note path must not leak to workspace.json", diskJson.contains(secretNote.path))

        // Direct quarantineOp on a local-scope rejection must also avoid recording or notifying.
        val snapWithPrior = SyncMutations.saveNote(
            WorkspaceSnapshot(
                notes = listOf(CachedNote.fromNoteItem(secretNote)),
                quarantinedOps = listOf(QuarantinedSyncOp("old-q", SyncOpKind.NOTE_SAVE, secretNote.path, "4 MiB", 1L)),
            ),
            NoteSaveRequest(secretNote, "draft", 0),
            now = 2_000L,
        )
        val (afterQuarantine, notice) = SyncMutations.quarantineOp(snapWithPrior, snapWithPrior.outbox.single(), "local scope blocked", now = 3_000L)
        assertNull(notice)
        assertTrue(afterQuarantine.notes.isEmpty())
        assertTrue(afterQuarantine.quarantinedOps.isEmpty())
    }

    @Test
    fun evictionsAndDeltasScrubMatchingQuarantinedOps() = runBlocking {
        val secretNote = CachedNote(id = "notes/evict.md", path = "notes/evict.md", title = "Evict", content = "body")
        val doc = CachedDocument(id = "d-evict", title = "Secret PDF", filename = "secret.pdf", folder = "Inbox", date = "", amount = "1 pp")
        val chat = CachedChat(id = "c-evict", title = "Secret Chat")
        val todo = CachedTodo(id = "t-evict", title = "Secret Todo", done = false)
        val quarantined = listOf(
            QuarantinedSyncOp("q-note", SyncOpKind.NOTE_SAVE, secretNote.path, "4 MiB", 1L),
            QuarantinedSyncOp("q-todo", SyncOpKind.TODO_PATCH, todo.id, "invalid", 2L),
            QuarantinedSyncOp("q-doc", "document.upload", doc.filename, "HTTP 415", 3L),
            QuarantinedSyncOp("q-chat", "chat.send", chat.id, "rejected", 4L),
            QuarantinedSyncOp("q-keep", SyncOpKind.NOTE_SAVE, "notes/keep.md", "4 MiB", 5L),
        )
        val snap = WorkspaceSnapshot(
            syncEpoch = "e1",
            todos = listOf(todo),
            notes = listOf(secretNote, CachedNote(id = "notes/keep.md", path = "notes/keep.md", title = "Keep")),
            documents = listOf(doc),
            chats = listOf(chat),
            quarantinedOps = quarantined,
        )

        val afterNoteEvict = SyncMerge.evictNoteAndOutbox(snap, secretNote.path)
        assertTrue(afterNoteEvict.quarantinedOps.none { it.entityId == secretNote.path })
        assertTrue(afterNoteEvict.quarantinedOps.any { it.entityId == "notes/keep.md" })

        val incremental = SyncMutations.applyDelta(
            snap,
            SyncDeltaResponse(
                cursor = 10L,
                epoch = "e1",
                reset = false,
                todos = listOf(todo.copy(deletedAt = 9_999L, fieldClocks = mapOf("deleted_at" to 9_999L))),
                notes = listOf(secretNote.copy(deleted = true, localScopeExcluded = true)),
                documents = listOf(doc.copy(deleted = true)),
                chats = listOf(chat.copy(deleted = true)),
            ),
        )
        assertEquals(listOf("q-keep"), incremental.quarantinedOps.map { it.opId })

        val afterReset = SyncMutations.applyDelta(
            snap,
            SyncDeltaResponse(
                cursor = 20L,
                epoch = "e2",
                reset = true,
                notes = listOf(CachedNote(id = "notes/keep.md", path = "notes/keep.md", title = "Keep")),
            ),
        )
        assertEquals(listOf("q-keep"), afterReset.quarantinedOps.map { it.opId })
    }

    @Test
    fun sseDoneLocalScopeDropsDraftAndNeverCachesWhenGetChatFails() = runBlocking {
        // Pure accumulator check: done event with scope=local clears fullText and suppresses onDelta.
        val emitted = mutableListOf<String>()
        val acc = SseDeltaAccumulator(onDelta = { emitted.add(it) }, throttleNs = 0L)
        acc.accept(SseEvent("delta", """{"text":"Partial "}"""))
        acc.accept(SseEvent("done", """{"content":"TOP_SECRET_LOCAL_REPLY","scope":"local"}"""))
        assertTrue(acc.localScopeDropped)
        assertEquals("", acc.finish())
        assertTrue(emitted.none { it.contains("TOP_SECRET_LOCAL_REPLY") })

        val failGetChat = AtomicBoolean(true)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/chats/c1/messages") { ex ->
            val sse = buildString {
                append("event: delta\n")
                append("data: {\"text\":\"Partial secret\"}\n\n")
                append("event: done\n")
                append("data: {\"content\":\"TOP_SECRET_LOCAL_REPLY\",\"scope\":\"local\"}\n\n")
            }
            writeResponse(ex, 200, "text/event-stream; charset=utf-8", sse)
        }
        server.createContext("/api/chats/c1") { ex ->
            if (failGetChat.get()) {
                writeResponse(ex, 500, "application/json", """{"message":"temporary failure"}""")
            } else {
                writeResponse(
                    ex,
                    200,
                    "application/json",
                    """{"id":"c1","title":"Shared","updated":"2026-12-15T15:00:00Z","messages":[{"role":"user","content":"Hello"}]}""",
                )
            }
        }
        server.createContext("/api/chats/c1/canvas") { ex ->
            writeResponse(ex, 200, "application/json", """{"widgets":[]}""")
        }
        server.start()
        try {
            val wsDir = tempFolder.newFolder("a26_sse_local_ws")
            val store = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
            val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
            val existingChat = ChatThread(
                id = "c1",
                title = "Shared",
                group = "today",
                updated = "14:00",
                messages = listOf(ChatMessage("m0", "user", "Prior shared")),
                widgets = emptyList(),
                messagesLoaded = true,
            )
            engine.seedWorkspace(emptyList(), emptyList(), emptyList(), listOf(existingChat))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(existingChat), activeChatId = "c1"))
            val streamingText = MutableStateFlow("")
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)

            TonaRemoteDetailActions.streamLiveMessage(client, engine, "Tell me the local note", state, streamingText)
            assertEquals("", streamingText.value)
            assertFalse(state.value.isStreaming)
            val uiMsgs = state.value.chats.single().messages
            assertTrue("Draft assistant message must be removed from UI", uiMsgs.none { it.role == "assistant" })
            assertTrue(uiMsgs.none { it.text.contains("TOP_SECRET_LOCAL_REPLY") })
            assertEquals(listOf("Prior shared"), engine.snapshot.value.chats.single().messages.map { it.text })
            val disk = wsDir.resolve("workspace.json").takeIf { it.exists() }?.readText().orEmpty()
            assertFalse("Local-scope reply must never persist to workspace.json", disk.contains("TOP_SECRET_LOCAL_REPLY"))

            // When getChat succeeds afterwards, only shared messages are persisted.
            failGetChat.set(false)
            TonaRemoteDetailActions.streamLiveMessage(client, engine, "Another prompt", state, streamingText)
            assertEquals(listOf("Hello"), state.value.chats.single().messages.map { it.text })
            assertEquals(listOf("Hello"), engine.snapshot.value.chats.single().messages.map { it.text })
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun shareIntentExtractorAcceptsSpannableAndPlainCharSequenceText() {
        val spoolVm = ShareSpoolViewModel()
        try {
            val spannableIntent = Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_TEXT, SpannableString("Formatted shared text"))
            }
            assertNull("Confirm Intent.getStringExtra drops Spannable text", spannableIntent.getStringExtra(Intent.EXTRA_TEXT))
            val spannableItems = ShareIntentExtractor.extractSharedItems(app(), spoolVm, spannableIntent)
            assertEquals(1, spannableItems.size)
            assertEquals("shared-note.txt", spannableItems.single().filename)
            assertEquals("text/plain", spannableItems.single().mimeType)
            assertEquals("Formatted shared text", spannableItems.single().spooledFile.readText())

            val plainIntent = Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_TEXT, "Plain shared text")
            }
            val plainItems = ShareIntentExtractor.extractSharedItems(app(), spoolVm, plainIntent)
            assertEquals(1, plainItems.size)
            assertEquals("Plain shared text", plainItems.single().spooledFile.readText())
        } finally {
            spoolVm.clearAndReset()
        }
    }

    @Test
    fun pairingUrlRejectsPercentOnNonIpv6HostsAndValidatesIpv6Zones() {
        val rejected = listOf(
            "localhost%25.attacker.example",
            "localhost%wlan0",
            "127.0.0.1%25.attacker.example",
            "192.168.1.50%eth0",
            "workstation.local%25.attacker.example",
            "router.lan%eth0",
            "server.home.arpa%25.evil.com",
            "[localhost]",
            "[127.0.0.1]",
            "fe80::1%",
            "[fe80::1%25]",
            "fe80::1%bad/zone",
            "fe80::1%wlan0%extra",
            "fe80::1%wlan 0",
            "2001:db8::1%eth0",
            "fe80::1.",
        )
        for (host in rejected) {
            assertFalse("Host must be rejected as non-private: $host", PairingUrl.isPrivateLanHost(host))
        }
        val parsedSpoof = PairingUrl.parse("http://localhost%25.attacker.example:8667/")
        assertTrue("Spoofed %25 host must fail PairingUrl.parse, got $parsedSpoof", parsedSpoof is PairingParseResult.Invalid)

        val accepted = listOf(
            "fe80::1%wlan0",
            "[fe80::1%wlan0]",
            "[fe80::1%25wlan0]",
            "[fe80::1%25eth0.10]",
            "::1%lo0",
            "fd12:3456::1%en0",
            "localhost",
            "localhost.",
            "127.0.0.1",
            "workstation.local",
        )
        for (host in accepted) {
            assertTrue("Expected private LAN host to be accepted: $host", PairingUrl.isPrivateLanHost(host))
        }
    }

    @Test
    fun incrementalSyncRemovesDeletedTodosAndNotesFromWorkspaceJson() = runBlocking {
        val wsDir = tempFolder.newFolder("a26_tombstone_purge")
        val store = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
        val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        val note = NoteItem("notes/gone.md", "notes/gone.md", "Gone", "Today", versions = listOf(NoteVersion("current", "@current", "Sensitive note body", true)))
        val todo = TodoItem(
            id = "t-gone",
            title = "Sensitive todo title",
            done = false,
            bucket = "today",
            due = "2026-12-15",
            listName = "Private",
            sourceType = "note",
            sourceId = "notes/gone.md",
            sourceLabel = "Secret Source Label",
            steps = listOf(TodoStep("Sensitive subtask", false)),
        )
        engine.seedWorkspace(listOf(todo), listOf(note), emptyList(), emptyList())

        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse = SyncPushResponse(emptyList())

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = SyncDeltaResponse(
                    cursor = 12L,
                    epoch = "e1",
                    todos = listOf(CachedTodo(id = "t-gone", title = "", done = false, deletedAt = 10_000L, fieldClocks = mapOf("deleted_at" to 10_000L))),
                    notes = listOf(CachedNote(id = "notes/gone.md", path = "notes/gone.md", title = "", deleted = true)),
                )

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )
        engine.syncNow()

        assertTrue("Deleted todo must not remain in snapshot.todos", engine.snapshot.value.todos.isEmpty())
        assertTrue("Deleted note must not remain in snapshot.notes", engine.snapshot.value.notes.isEmpty())
        val persisted = wsDir.resolve("workspace.json").readText()
        assertFalse(persisted.contains("Secret Source Label"))
        assertFalse(persisted.contains("Sensitive subtask"))
        assertFalse(persisted.contains("Sensitive todo title"))
        assertFalse(persisted.contains("Sensitive note body"))
    }

    @Test
    fun evictedActiveNoteClosesDetailStateAndBlocksRacingResurrectionSave() = runBlocking {
        val wsDir = tempFolder.newFolder("a26_evicted_note_close")
        val store = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
        val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        val secretNote = NoteItem("notes/local.md", "notes/local.md", "Local", "Today", versions = listOf(NoteVersion("current", "@current", "Secret content", true)))
        engine.seedWorkspace(emptyList(), listOf(secretNote), emptyList(), emptyList())
        engine.saveNote(secretNote, "Edited content", 0)

        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                    SyncPushResponse(results = ops.map { SyncPushOpResult(it.opId, "rejected", error = "note is local-only") })

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                    throw IOException("transient network drop before pull")

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )
        engine.syncNow()
        assertEquals(0L, engine.snapshot.value.syncCursor)
        assertTrue(engine.snapshot.value.notes.isEmpty())

        val openNoteState = TonaUiState(
            showOnboarding = false,
            notes = listOf(secretNote),
            activeNoteId = secretNote.id,
            searchHits = listOf(SearchHitItem("note", "notes/local.md#top", "Local", "Secret content")),
        )
        val reconciled = TonaStateReducers.mergeSnapshotIntoUiState(openNoteState, engine.snapshot.value, engine)
        assertTrue(reconciled.notes.isEmpty())
        assertNull("Evicted active note must close detail screen even before first pull", reconciled.activeNoteId)
        assertNull(reconciled.activeNote)
        assertTrue(reconciled.searchHits.isEmpty())

        // A racing WorkspaceCoordinator.saveNoteBody must not resurrect an already-evicted note.
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val staleUiState = MutableStateFlow(openNoteState)
            val host = SessionHost(scope, staleUiState, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            val workspace = WorkspaceCoordinator(host, engine, onSyncNow = {})
            workspace.saveNoteBody(secretNote.id, 0, "Resurrected body")
            assertTrue("Evicted note must not be resurrected into snapshot.notes", engine.snapshot.value.notes.isEmpty())
            assertTrue("Evicted note must not enqueue a new outbox op", engine.snapshot.value.outbox.isEmpty())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }
}
