// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.IOException

class OutboxResendSafetyTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private val note = NoteItem(
        "n1", "ops/plan.md", "Plan", "Today", rev = "sha-1", syncRev = 1L,
        versions = listOf(NoteVersion("current", "Current", "Base", loaded = true)),
    )

    private class Transport(var onPush: (List<SyncOperation>) -> SyncPushResponse) : SyncTransport {
        val pushed = mutableListOf<List<String>>()
        override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
            pushed += ops.map { it.opId }
            return onPush(ops)
        }
        override suspend fun pullSync(since: Long, epoch: String) =
            SyncDeltaResponse(0L, "", false, emptyList(), emptyList(), emptyList(), emptyList())
        override suspend fun uploadDocument(filename: String, bytes: ByteArray) =
            DocumentItem("d1", filename, filename, "Inbox", "", "", 1, "", emptyList())
    }

    private fun engine(clock: () -> Long = { 1_000L }) = SyncEngine(
        OfflineWorkspaceStore(tempFolder.newFolder("ws_${System.nanoTime()}"), coalesceDelayMs = 0L),
        StaticConnectivityObserver(true),
        clockMs = clock,
        ioDispatcher = Dispatchers.Unconfined,
    )

    @Test
    fun noteSaveSentBeforeATransportErrorIsAppendedNotReplaced() = runBlocking {
        val engine = engine()
        engine.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())
        val transport = Transport { throw IOException("response lost") }
        engine.attachTransport(transport)
        engine.saveNote(note, "first", 0)
        val firstId = engine.snapshot.value.outbox.single().opId
        runCatching { engine.syncNow() }
        assertTrue(engine.snapshot.value.outbox.single().sentAttempted)

        engine.saveNote(note, "second", 0)
        val ids = engine.snapshot.value.outbox.map { it.opId }
        assertEquals(2, ids.size)
        assertEquals("the sent op keeps its op_id", firstId, ids.first())
        engine.saveNote(note, "third", 0)
        assertEquals("unsent follow-ups still coalesce", 2, engine.snapshot.value.outbox.size)
        assertEquals(firstId, engine.snapshot.value.outbox.first().opId)
    }

    @Test
    fun sentAttemptedFlagSurvivesPersistence() = runBlocking {
        val folder = tempFolder.newFolder("persist")
        val a = SyncEngine(OfflineWorkspaceStore(folder, coalesceDelayMs = 0L), StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        a.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())
        a.attachTransport(Transport { throw IOException("down") })
        a.saveNote(note, "draft", 0)
        runCatching { a.syncNow() }
        val b = SyncEngine(OfflineWorkspaceStore(folder, coalesceDelayMs = 0L), StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        assertTrue(b.ensureLoaded().outbox.single().sentAttempted)
    }

    @Test
    fun retryStatusKeepsTheOpAndBacksOffUnknownStatusToo() = runBlocking {
        var now = 1_000L
        val engine = engine { now }
        engine.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())
        val transport = Transport { ops -> SyncPushResponse(ops.map { SyncPushOpResult(it.opId, "retry", error = "host busy") }) }
        engine.attachTransport(transport)
        engine.saveNote(note, "text", 0)
        val opId = engine.snapshot.value.outbox.single().opId

        engine.syncNow()
        assertEquals(1, transport.pushed.size)
        assertEquals(opId, engine.snapshot.value.outbox.single().opId)

        engine.syncNow()
        assertEquals("backoff suppresses the second push", 1, transport.pushed.size)

        now += PushBackoff.BASE_DELAY_MS + 1
        transport.onPush = { ops -> SyncPushResponse(ops.map { SyncPushOpResult(it.opId, "future_status") }) }
        engine.syncNow()
        assertEquals(2, transport.pushed.size)
        assertEquals(opId, transport.pushed.last().single())
        assertEquals(opId, engine.snapshot.value.outbox.single().opId)

        now += 10 * PushBackoff.BASE_DELAY_MS
        transport.onPush = { ops -> SyncPushResponse(ops.map { SyncPushOpResult(it.opId, "applied", rev = 2L) }) }
        engine.syncNow()
        assertTrue(engine.snapshot.value.outbox.isEmpty())
    }

    @Test
    fun rejectedNoteSaveKeepsCachedTextAndStoresDraft() {
        val seeded = SyncMutations.seedSnapshot(WorkspaceSnapshot(), emptyList(), listOf(note), emptyList(), emptyList(), now = 1_000L)
        val queued = SyncMutations.saveNote(seeded, NoteSaveRequest(note, "my precious edit", 0, 1L, "sha-1"), now = 2_000L)
        val op = queued.outbox.single()
        val resp = SyncPushResponse(listOf(SyncPushOpResult(op.opId, "rejected", error = "invalid name, path or text")))
        val out = SyncMutations.applyPushBatch(queued, listOf(op), resp, now = 3_000L)
        assertTrue(out.snapshot.outbox.isEmpty())
        assertEquals("my precious edit", out.snapshot.notes.single().content)
        assertEquals("my precious edit", out.snapshot.quarantinedOps.single().draftText)
        assertFalse(out.snapshot.notes.single().content.isEmpty())
    }

    @Test
    fun noteByteLimitMatchesTheServerConstant() {
        var dir: java.io.File? = java.io.File(System.getProperty("user.dir") ?: ".").canonicalFile
        while (dir != null && !java.io.File(dir, "app/internal/notes/names.go").isFile) dir = dir.parentFile
        val go = java.io.File(requireNotNull(dir) { "names.go not found" }, "app/internal/notes/names.go").readText()
        val shift = Regex("""MaxNoteBytes\s*=\s*(\d+)\s*<<\s*(\d+)""").find(go)!!.groupValues
        assertEquals(shift[1].toInt() shl shift[2].toInt(), SyncMutations.MAX_NOTE_BYTES)
    }
}
