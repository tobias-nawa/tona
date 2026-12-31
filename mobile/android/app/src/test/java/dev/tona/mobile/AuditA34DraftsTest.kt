// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SseOverflowException
import dev.tona.mobile.data.SseParser
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoStep
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.DraftEntry
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncMerge
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.NoteSaveRequest
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.TodoFieldPatch
import dev.tona.mobile.sync.WorkspaceSnapshot
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.StringReader

class AuditA34DraftsTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private val scopes = mutableListOf<CoroutineScope>()

    @After
    fun tearDown() {
        scopes.forEach { it.cancel() }
        scopes.clear()
    }

    private fun engine(name: String) = SyncEngine(
        OfflineWorkspaceStore(tempFolder.newFolder(name), coalesceDelayMs = 0L),
        StaticConnectivityObserver(true),
        ioDispatcher = Dispatchers.Unconfined,
    )

    private fun noteItem(path: String = "n.md", body: String = "old", syncRev: Long = 1L) = NoteItem(
        id = path, path = path, title = "N", updated = "Today", syncRev = syncRev,
        versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, body, loaded = true)),
    )

    private class Fixture(val engine: SyncEngine, val state: MutableStateFlow<TonaUiState>, val ws: WorkspaceCoordinator)

    private fun fixture(name: String, notes: List<NoteItem> = emptyList(), todos: List<TodoItem> = emptyList()): Fixture {
        val engine = engine(name)
        runBlocking { engine.seedWorkspace(todos, notes, emptyList(), emptyList()) }
        val state = MutableStateFlow(TonaUiState(showOnboarding = false, isInitializing = false, notes = notes, todos = todos))
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined).also { scopes += it }
        val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "limit %1\$d" }, { a, b -> "$a$b" })
        return Fixture(engine, state, WorkspaceCoordinator(host, engine, onSyncNow = {}, searchDebounceMs = 0L))
    }

    private fun outbox(f: Fixture) = f.engine.snapshot.value.outbox

    @Test
    fun a34_evictionKeepsNoteWithQueuedSaveUnlessLocalScope() = runBlocking {
        val f = fixture("evict", notes = listOf(noteItem()))
        f.engine.saveNote(noteItem(), "typed offline", 0)
        assertEquals(1, outbox(f).size)
        f.engine.evictCachedNote("n.md")
        assertEquals(1, outbox(f).size)
        assertTrue(f.engine.snapshot.value.notes.any { it.path == "n.md" })
        f.engine.evictCachedNote("n.md", localScopeExcluded = true)
        assertTrue(outbox(f).isEmpty())
        assertTrue(f.engine.snapshot.value.notes.isEmpty())
    }

    @Test
    fun a34_evictionWithoutQueuedSaveStillRemovesNote() = runBlocking {
        val f = fixture("evict2", notes = listOf(noteItem()))
        f.engine.evictCachedNote("n.md")
        assertTrue(f.engine.snapshot.value.notes.isEmpty())
    }

    @Test
    fun a34_remoteDeleteDuringEditStillQueuesTheTypedText() {
        val note = noteItem()
        val f = fixture("gone", notes = listOf(note))
        // A pull removed the note while the editor was open.
        f.state.value = f.state.value.copy(notes = emptyList())
        assertFalse(f.ws.saveNoteBody(note.id, 0, "typed", baseSyncRev = 1L, fallbackNote = null))
        assertTrue(outbox(f).isEmpty())
        assertTrue(f.ws.saveNoteBody(note.id, 0, "typed", baseSyncRev = 1L, fallbackNote = note))
        val op = outbox(f).single()
        assertEquals(SyncOpKind.NOTE_SAVE, op.kind)
        assertEquals(1L, op.baseRev)
    }

    @Test
    fun a34_oversizeNoteReturnsFalseAndKeepsADraft() {
        val note = noteItem()
        val f = fixture("big", notes = listOf(note))
        val big = "x".repeat(SyncMutations.MAX_NOTE_BYTES + 1)
        assertFalse(f.ws.saveNoteBody(note.id, 0, big, fallbackNote = note))
        assertTrue(outbox(f).isEmpty())
        val draft = f.engine.snapshot.value.drafts.single()
        assertEquals(big, draft.text)
        assertEquals("n.md", draft.entityId)
        // Repeating the attempt replaces the draft instead of piling up copies.
        f.ws.saveNoteBody(note.id, 0, big + "y", fallbackNote = note)
        assertEquals(1, f.engine.snapshot.value.drafts.size)
        runBlocking { f.engine.discardDraft(draft.id) }
        assertTrue(f.engine.snapshot.value.drafts.isEmpty())
    }

    @Test
    fun a34_saveAfterPullAdvancedRevKeepsTheOldBaseRev() {
        val cached = CachedNote(id = "n.md", path = "n.md", title = "N", content = "pulled", syncRev = 5L, bodyLoaded = true)
        val snap = WorkspaceSnapshot(notes = listOf(cached))
        val req = NoteSaveRequest(noteItem(syncRev = 5L), "typed", 0, baseSyncRev = 2L, baseContentRev = "r2")
        val next = SyncMutations.saveNote(snap, req, now = 10L)
        assertEquals(2L, next.outbox.single().baseRev)
        assertEquals("typed", next.notes.single().content)
    }

    @Test
    fun a34_todoLimitsRejectBeforeQueueing() {
        val todo = TodoItem("t1", "Task", false, "today", "", "General", steps = List(SyncMutations.MAX_TODO_SUBTASKS) { TodoStep("s$it", false) })
        val f = fixture("todo", todos = listOf(todo))
        f.ws.addTodo("a".repeat(SyncMutations.MAX_TODO_TITLE + 1))
        assertEquals("limit 300", f.state.value.errorMessage)
        f.ws.addTodo("😀".repeat(SyncMutations.MAX_TODO_TITLE))
        assertEquals(1, outbox(f).size)
        f.ws.patchTodo("t1", TodoFieldPatch(appendStepText = "one more"))
        f.ws.patchTodo("t1", TodoFieldPatch(title = "b".repeat(SyncMutations.MAX_TODO_TITLE + 1)))
        f.ws.patchTodo("t1", TodoFieldPatch(listName = "l".repeat(SyncMutations.MAX_TODO_LIST_NAME + 1)))
        f.ws.updateTodo(todo.copy(listName = "l".repeat(SyncMutations.MAX_TODO_LIST_NAME + 1)))
        assertEquals(1, outbox(f).size)
        f.ws.patchTodo("t1", TodoFieldPatch(listName = "l".repeat(SyncMutations.MAX_TODO_LIST_NAME)))
        assertEquals(2, outbox(f).size)
    }

    @Test
    fun a34_rejectedTodoAndNoteOpsKeepTheirTextAsDrafts() {
        val todoOp = SyncOperation(
            "o1", SyncOpKind.TODO_UPSERT, "t1", 1L,
            payload = buildJsonObject { put("title", "Buy milk") },
        )
        val noteOp = SyncOperation("o2", SyncOpKind.NOTE_SAVE, "n.md", 2L, payload = buildJsonObject { put("text", "my words") })
        val snap = WorkspaceSnapshot(
            todos = listOf(CachedTodo("t1", "Buy milk", false)),
            notes = listOf(CachedNote("n.md", "n.md", "N", "my words", bodyLoaded = true)),
            outbox = listOf(todoOp, noteOp),
        )
        val resp = SyncPushResponse(
            results = listOf(
                SyncPushOpResult("o1", "rejected", error = "invalid todo data"),
                SyncPushOpResult("o2", "rejected", error = "note cannot be saved here"),
            ),
        )
        val out = SyncMutations.applyPushBatch(snap, listOf(todoOp, noteOp), resp, now = 5L).snapshot
        assertEquals(setOf("Buy milk", "my words"), out.drafts.map { it.text }.toSet())
        assertTrue(out.outbox.isEmpty())
        // The note stays cached with the user's text; no eviction on a rejection.
        assertEquals("my words", out.notes.single().content)
        assertNotNull(out.quarantinedOps.firstOrNull { it.opId == "o2" })
    }

    private fun snapshotWithDraft() = WorkspaceSnapshot(
        syncCursor = 3L,
        syncEpoch = "e1",
        notes = listOf(CachedNote("n.md", "n.md", "N", "kept", bodyLoaded = true)),
        drafts = listOf(DraftEntry("d1", SyncOpKind.NOTE_SAVE, "n.md", "my rejected words", "rejected", 1L)),
    )

    @Test
    fun a34_draftSurvivesResetSnapshotAndTombstoneWithoutTheNote() {
        val reset = SyncMutations.applyDelta(snapshotWithDraft(), SyncDeltaResponse(cursor = 9L, epoch = "e1", reset = true))
        assertTrue(reset.notes.isEmpty())
        assertEquals("my rejected words", reset.drafts.single().text)
        val tombstone = SyncMutations.applyDelta(
            snapshotWithDraft(),
            SyncDeltaResponse(cursor = 9L, epoch = "e1", notes = listOf(CachedNote("n.md", "n.md", "", deleted = true))),
        )
        assertEquals(1, tombstone.drafts.size)
        val evicted = SyncMerge.evictNoteAndOutbox(snapshotWithDraft(), "n.md")
        assertEquals(1, evicted.drafts.size)
    }

    @Test
    fun a34_localScopeExclusionDropsTheDraft() {
        val viaDelta = SyncMutations.applyDelta(
            snapshotWithDraft(),
            SyncDeltaResponse(
                cursor = 9L, epoch = "e1",
                notes = listOf(CachedNote("n.md", "n.md", "", deleted = true, localScopeExcluded = true)),
            ),
        )
        assertTrue(viaDelta.drafts.isEmpty())
        val viaEvict = SyncMerge.evictNoteAndOutbox(snapshotWithDraft(), "n.md", localScopeExcluded = true)
        assertTrue(viaEvict.drafts.isEmpty())
    }

    @Test
    fun a34_sseLineAndFrameBuffersAreBounded() {
        val lines = mutableListOf<String>()
        SseParser.readBoundedLines(StringReader("a\r\nb\n\nc"), maxChars = 8) { lines.add(it) }
        assertEquals(listOf("a", "b", "", "c"), lines)
        try {
            SseParser.readBoundedLines(StringReader("x".repeat(9)), maxChars = 8) { }
            fail("expected overflow")
        } catch (_: SseOverflowException) {
        }
        val parser = SseParser()
        try {
            repeat(3) { parser.feedLine("data: " + "y".repeat(SseParser.MAX_FRAME_CHARS / 2)) }
            fail("expected overflow")
        } catch (_: SseOverflowException) {
        }
        val events = mutableListOf<String>()
        SseParser.pump(StringReader("event: delta\ndata: {}\n\n")) { events.add(it.event) }
        assertEquals(listOf("delta"), events)
    }
}
