// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.sync.CachedChat
import dev.tona.mobile.sync.CachedDocument
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.CachedTodoStep
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMerge
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPhase
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.SyncWireMappers
import dev.tona.mobile.sync.WorkspaceSnapshot
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicInteger

class Audit779SyncProtocolTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun noteSyncRevStaysSeparateFromContentRevAndAdvancesOnAcceptedPush() = runTest {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val versionBodyHits = AtomicInteger(0)
        server.createContext("/api/notes/page") { ex ->
            val body = """{"path":"ops/runbook","text":"Server text","rev":"deadbeef01234567","sync_rev":14}"""
            ex.sendResponseHeaders(200, body.toByteArray().size.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.createContext("/api/notes/versions") { ex ->
            val body = """{"versions":[{"id":"v1","time":"2026-04-01T10:00:00Z"},{"id":"v2","time":"2026-04-02T10:00:00Z"}]}"""
            ex.sendResponseHeaders(200, body.toByteArray().size.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.createContext("/api/notes/version") { ex ->
            versionBodyHits.incrementAndGet()
            val body = """{"text":"Historical body"}"""
            ex.sendResponseHeaders(200, body.toByteArray().size.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val seed = NoteItem("ops/runbook", "ops/runbook", "Runbook", "Today", rev = "", syncRev = 7L, versions = emptyList())
            val detailed = client.loadNoteDetail(seed)
            assertEquals("deadbeef01234567", detailed.rev)
            assertEquals(14L, detailed.syncRev)
            assertEquals("loadNoteDetail must lazy-load version bodies", 0, versionBodyHits.get())
            assertFalse(detailed.versions.first().loaded)
            assertTrue(detailed.versions.last().loaded)
            assertEquals("Historical body", client.loadNoteVersion("ops/runbook", "v1"))
            assertEquals(1, versionBodyHits.get())

            val store = OfflineWorkspaceStore(tempFolder.newFolder("note_rev_store"))
            store.save(WorkspaceSnapshot(syncCursor = 1L, syncEpoch = "ep-note"))
            val engine = SyncEngine(store, StaticConnectivityObserver(true))
            engine.seedWorkspace(emptyList(), listOf(detailed), emptyList(), emptyList())
            engine.saveNote(detailed, "Edited locally", versionIndex = 2)

            val firstOp = engine.snapshot.value.outbox.single()
            assertEquals(14L, firstOp.baseRev)
            assertEquals("deadbeef01234567", firstOp.payload["content_rev"]?.jsonPrimitive?.contentOrNull)

            val pushedBaseRevs = mutableListOf<Long>()
            engine.attachTransport(
                object : SyncTransport {
                    override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                        pushedBaseRevs.addAll(ops.map { it.baseRev })
                        val nextRev = 15L + pushedBaseRevs.size
                        return SyncPushResponse(
                            results = ops.map { SyncPushOpResult(it.opId, "applied", rev = nextRev) },
                            serverCursor = 20L,
                        )
                    }

                    override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                        SyncDeltaResponse(cursor = maxOf(since, 20L))

                    override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
                },
            )
            engine.syncNow()
            assertEquals(16L, engine.visibleNotes().single().syncRev)

            val updatedNote = engine.visibleNotes().single()
            engine.saveNote(updatedNote, "Second local edit", versionIndex = 2)
            assertEquals(16L, engine.snapshot.value.outbox.single().baseRev)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun deltaTombstonesRemoveNotesDocumentsAndChatsWhileProtectingPendingNoteSaves() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("tombstone_store"))
        store.save(WorkspaceSnapshot(syncCursor = 1L, syncEpoch = "ep-1"))
        val engine = SyncEngine(store, StaticConnectivityObserver(true))
        engine.seedWorkspace(
            todos = emptyList(),
            notes = listOf(
                NoteItem("n-del", "ops/deleted", "Deleted", "Today", syncRev = 2L, versions = listOf(NoteVersion("c", "c", "gone"))),
                NoteItem("n-pend", "ops/pending", "Pending", "Today", syncRev = 2L, versions = listOf(NoteVersion("c", "c", "keep"))),
            ),
            documents = listOf(
                DocumentItem("d-del", "Old Doc", "old.pdf", "Inbox", "Today", "1 pp", 1, "sum", emptyList()),
                DocumentItem("d-keep", "Keep Doc", "keep.pdf", "Inbox", "Today", "1 pp", 1, "sum", emptyList()),
            ),
            chats = listOf(
                ChatThread("c-del", "Old Chat", "today", "10:00", emptyList(), emptyList()),
                ChatThread("c-keep", "Keep Chat", "today", "10:01", emptyList(), emptyList()),
            ),
        )
        engine.saveNote(engine.visibleNotes().first { it.path == "ops/pending" }, "Unsynced edit", 0)

        val deltaJson = """
            {
              "cursor": 33,
              "epoch": "ep-1",
              "notes": [
                {"path": "ops/deleted", "rev": 30, "deleted": true},
                {"path": "ops/pending", "rev": 31, "deleted": true},
                {"path": "ops/ghost", "rev": 32, "deleted": true}
              ],
              "documents": [
                {"id": "d-del", "deleted": true},
                {"id": "d-ghost", "deleted": true}
              ],
              "chats": [
                {"id": "c-del", "deleted": true},
                {"id": "c-ghost", "deleted": true}
              ]
            }
        """.trimIndent()
        val parsed = SyncWireMappers.parseDeltaResponse(TonaJsonMappers.parseObject(deltaJson))
        assertEquals(3, parsed.notes.count { it.deleted })
        assertEquals(2, parsed.documents.count { it.deleted })
        assertEquals(2, parsed.chats.count { it.deleted })

        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                    SyncPushResponse(results = emptyList(), serverCursor = 30L)

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = parsed

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )
        engine.syncNow()

        assertEquals(listOf("ops/pending"), engine.visibleNotes().map { it.path })
        assertEquals(listOf("d-keep"), engine.visibleDocuments().map { it.id })
        assertEquals(listOf("c-keep"), engine.visibleChats().map { it.id })
    }

    @Test
    fun canonicalFieldClocksDueBucketSanitizationAndRejectedOpQuarantine() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("clocks_store"))
        var now = 1_765_000_000_000L
        val engine = SyncEngine(store, StaticConnectivityObserver(true), clockMs = { now += 1_000L; now })

        val created = engine.upsertTodo("Ship build", bucket = "upcoming", due = "2026-04-20", listName = "Ops")
        assertEquals("week", created.bucket)
        assertTrue("due_date" in created.fieldClocks)
        assertTrue("subtasks" in created.fieldClocks)
        assertFalse("bucket" in created.fieldClocks)
        assertFalse("due" in created.fieldClocks)
        assertFalse("steps" in created.fieldClocks)

        val payload = engine.snapshot.value.outbox.single().payload
        assertEquals("week", payload["due_bucket"]?.jsonPrimitive?.contentOrNull)
        assertEquals("today", SyncMerge.normalizeDueBucket("overdue"))
        assertEquals("week", SyncMerge.normalizeDueBucket("upcoming"))

        // Verify field clock merge never compares small syncRev against epoch-ms timestamps.
        val local = CachedTodo(
            id = "t-clock",
            title = "Local title",
            done = false,
            bucket = "week",
            due = "2026-04-20",
            fieldClocks = mapOf("due_date" to 1_765_000_005_000L, "subtasks" to 1_765_000_005_000L),
            syncRev = 1L,
            steps = listOf(CachedTodoStep("Local step", true)),
        )
        val remoteNoClockHigherRev = CachedTodo(
            id = "t-clock",
            title = "Remote title",
            done = true,
            bucket = "today",
            due = "2026-04-15",
            fieldClocks = emptyMap(),
            syncRev = 50L,
            steps = listOf(CachedTodoStep("Remote step", false)),
        )
        val pendingMerged = SyncMerge.mergeTodoFields(local, remoteNoClockHigherRev, hasPendingLocal = true)
        assertEquals("Pending local due_date must beat remote without clock", "week", pendingMerged.bucket)
        assertEquals("Pending local subtasks must beat remote without clock", "Local step", pendingMerged.steps.single().text)

        val nonPendingMerged = SyncMerge.mergeTodoFields(local, remoteNoClockHigherRev, hasPendingLocal = false)
        assertEquals("Non-pending higher server syncRev wins when remote has no field clock", "today", nonPendingMerged.bucket)

        // Rejected ops must be quarantined and never retried.
        val pushCalls = AtomicInteger(0)
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                    pushCalls.incrementAndGet()
                    return SyncPushResponse(
                        results = ops.map { SyncPushOpResult(it.opId, "rejected", error = "invalid payload") },
                        serverCursor = 5L,
                    )
                }

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                    SyncDeltaResponse(cursor = 5L)

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )
        val firstSync = engine.syncNow()
        assertEquals(0, firstSync.pendingCount)
        assertEquals(1, engine.snapshot.value.quarantinedOps.size)
        assertTrue(firstSync.rejectedNotices.single().contains("invalid payload"))

        engine.syncNow()
        assertEquals("Quarantined op must not be pushed again", 1, pushCalls.get())
    }

    @Test
    fun backupRestoreResetAndHttp410ReplaceCacheWhilePreservingPendingOutbox() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("reset_store"))
        val engine = SyncEngine(store, StaticConnectivityObserver(true))
        engine.seedWorkspace(
            todos = listOf(TodoItem("old-t", "Stale todo", false, "today", "", "Ops")),
            notes = listOf(NoteItem("old-n", "ops/old", "Old", "Today", versions = listOf(NoteVersion("c", "c", "old")))),
            documents = listOf(DocumentItem("old-d", "Old Doc", "old.pdf", "Inbox", "", "1 pp", 1, "", emptyList())),
            chats = listOf(ChatThread("old-c", "Old Chat", "today", "", emptyList(), emptyList())),
        )
        val pendingTodo = engine.upsertTodo("Unsynced local task", "week", "", "Ops")

        val receivedEpochs = mutableListOf<String>()
        var throw410 = false
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                    SyncPushResponse(results = emptyList(), serverCursor = 100L)

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse {
                    receivedEpochs.add(epoch)
                    if (throw410 && since > 0L) throw TonaApiException(410, "Cursor expired")
                    return SyncDeltaResponse(
                        cursor = if (throw410) 4L else 12L,
                        epoch = if (throw410) "epoch-3" else "epoch-2",
                        reset = true,
                        todos = listOf(CachedTodo(id = "restored-t", title = "Restored todo", done = false)),
                        notes = listOf(CachedNote(id = "restored-n", path = "ops/restored", title = "Restored", syncRev = 3L)),
                        documents = listOf(CachedDocument("restored-d", "Restored Doc", "r.pdf", "Inbox", "", "1 pp")),
                        chats = listOf(CachedChat("restored-c", "Restored Chat")),
                    )
                }

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )

        engine.syncNow()
        assertEquals(12L, engine.snapshot.value.syncCursor)
        assertEquals("epoch-2", engine.snapshot.value.syncEpoch)
        assertEquals(1, engine.snapshot.value.outbox.size)
        assertTrue(engine.visibleTodos().any { it.id == pendingTodo.id })
        assertTrue(engine.visibleTodos().any { it.id == "restored-t" })
        assertTrue(engine.visibleTodos().none { it.id == "old-t" })
        assertEquals(listOf("ops/restored"), engine.visibleNotes().map { it.path })
        assertEquals(listOf("restored-d"), engine.visibleDocuments().map { it.id })
        assertEquals(listOf("restored-c"), engine.visibleChats().map { it.id })

        throw410 = true
        engine.syncNow()
        assertTrue("Second pull must send saved epoch", "epoch-2" in receivedEpochs)
        assertEquals(4L, engine.snapshot.value.syncCursor)
        assertEquals("epoch-3", engine.snapshot.value.syncEpoch)
        assertEquals(1, engine.snapshot.value.outbox.size)
    }

    @Test
    fun outboxChunks205OpsInto100OpBatchesAndPreservesSyncingPhaseMidSync() = runTest {
        val dir = tempFolder.newFolder("chunk_store")
        val store = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L)
        val engine = SyncEngine(store, StaticConnectivityObserver(true))
        repeat(205) { idx ->
            engine.upsertTodo("Task #$idx", "today", "", "Batch")
        }
        assertEquals(205, engine.snapshot.value.outbox.size)

        val batchSizes = mutableListOf<Int>()
        val persistedRemainingAfterBatch = mutableListOf<Int>()
        val phasesObservedDuringSync = mutableListOf<SyncPhase>()
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                    batchSizes.add(ops.size)
                    phasesObservedDuringSync.add(engine.status.value.phase)
                    if (batchSizes.size > 1) {
                        persistedRemainingAfterBatch.add(OfflineWorkspaceStore(dir).load().outbox.size)
                    }
                    return SyncPushResponse(
                        results = ops.map { SyncPushOpResult(it.opId, "applied") },
                        serverCursor = batchSizes.size.toLong(),
                    )
                }

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse {
                    phasesObservedDuringSync.add(engine.status.value.phase)
                    return SyncDeltaResponse(cursor = maxOf(since, 10L))
                }

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )

        val finalStatus = engine.syncNow()
        assertEquals(listOf(100, 100, 5), batchSizes)
        assertEquals(listOf(105, 5), persistedRemainingAfterBatch)
        assertTrue("Phase must stay Syncing throughout push and pull", phasesObservedDuringSync.all { it is SyncPhase.Syncing })
        assertEquals(SyncPhase.Synced, finalStatus.phase)
        assertEquals(0, OfflineWorkspaceStore(dir).load().outbox.size)
    }
}
