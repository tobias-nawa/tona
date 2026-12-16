// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.TodoItem
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.file.Files
import java.nio.file.attribute.PosixFilePermission

class SyncEngineTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun fractionalIndexMaintainsLexicographicalOrderAcrossOperations() {
        val first = FractionalIndex.between(null, null)
        val before = FractionalIndex.between(null, first)
        val after = FractionalIndex.between(first, null)
        assertTrue(before < first)
        assertTrue(first < after)

        var lo = "01"
        val hi = "02"
        repeat(200) {
            val mid = FractionalIndex.between(lo, hi)
            assertTrue("Expected $lo < $mid < $hi", lo < mid && mid < hi)
            assertTrue("Key must be valid base-62: $mid", FractionalIndex.isValidKey(mid))
            lo = mid
        }

        val initial = FractionalIndex.initial(75)
        assertEquals(75, initial.size)
        for (i in 1 until initial.size) {
            assertTrue("initial[$i] must strictly increase", initial[i - 1] < initial[i])
            assertTrue(FractionalIndex.isValidKey(initial[i]))
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun fractionalIndexRejectsReversedBounds() {
        FractionalIndex.between("B", "A")
    }

    @Test
    fun uuidV7GeneratesRfc9562MonotonicIds() {
        val ids = mutableListOf<String>()
        val fixedTs = 1_760_000_000_000L
        repeat(500) {
            ids.add(UuidV7.generate(fixedTs))
        }
        val uuidRegex = Regex("^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
        for (i in ids.indices) {
            assertTrue("Invalid UUIDv7: ${ids[i]}", uuidRegex.matches(ids[i]))
            if (i > 0) {
                assertTrue("UUIDv7 must be strictly monotonic", ids[i - 1] < ids[i])
            }
        }
    }

    @Test
    fun offlineWorkspaceStorePersistsAcrossRestartsAndProtectsFiles() {
        val dir = tempFolder.newFolder("offline_store")
        val store1 = OfflineWorkspaceStore(dir)
        val blobRel = store1.saveUploadBlob("u-1", "pdf-bytes".toByteArray())
        val snap = WorkspaceSnapshot(
            clientId = "client-1",
            syncCursor = 42L,
            todos = listOf(CachedTodo(id = "t1", title = "Check flange", done = false, sortKey = "V")),
            outbox = listOf(SyncOperation("op-1", SyncOpKind.TODO_UPSERT, "t1", 100L)),
            pendingUploads = listOf(
                PendingUpload("u-1", "scan.pdf", "application/pdf", blobRel, 9L, "Inbox", 100L),
            ),
        )
        store1.save(snap)

        val store2 = OfflineWorkspaceStore(dir)
        val loaded = store2.load()
        assertEquals(42L, loaded.syncCursor)
        assertEquals(1, loaded.todos.size)
        assertEquals(1, loaded.outbox.size)
        assertEquals("pdf-bytes", String(store2.readUploadBlob(blobRel)!!))
        assertNull("Path traversal must be refused", store2.readUploadBlob("../workspace.json"))

        val snapshotFile = File(dir, "workspace.json")
        val perms = Files.getPosixFilePermissions(snapshotFile.toPath())
        assertFalse(PosixFilePermission.GROUP_READ in perms)
        assertFalse(PosixFilePermission.OTHERS_READ in perms)
    }

    @Test
    fun syncEngineHandlesOfflineEditsIdempotentPushFieldMergeConflictAndUploads() = runTest {
        val dir = tempFolder.newFolder("engine_store")
        val store = OfflineWorkspaceStore(dir)
        store.save(WorkspaceSnapshot(syncCursor = 1L, syncEpoch = "ep-1"))
        val connectivity = StaticConnectivityObserver(initialOnline = false)
        var now = 1_000L
        val engine = SyncEngine(store, connectivity, clockMs = { ++now })

        engine.seedWorkspace(
            todos = listOf(
                TodoItem("t1", "Initial task", false, "today", "Today", "Ops", sortKey = "A"),
                TodoItem("t2", "Second task", false, "today", "Today", "Ops", sortKey = "V"),
            ),
            notes = listOf(
                NoteItem("n1", "ops/log", "Ops Log", "Today", rev = "r1", versions = listOf(NoteVersion("v1", "v1", "Old"))),
            ),
            documents = emptyList(),
            chats = emptyList(),
        )

        // Perform offline mutations: create, toggle, reorder, edit note, queue upload.
        val created = engine.upsertTodo("Offline task", "today", "Today", "Ops")
        engine.toggleTodo("t1")
        val newKey = engine.reorderTodo("t2", prevId = null, nextId = created.id)
        assertNotNull(newKey)
        assertTrue(newKey!! < created.sortKey)
        engine.saveNote(
            NoteItem("n1", "ops/log", "Ops Log", "Today", rev = "r1", syncRev = 1L, versions = emptyList()),
            "Edited offline body",
            0,
        )
        engine.queueUpload("receipt.jpg", "image/jpeg", byteArrayOf(1, 2, 3, 4), "Finance")

        assertEquals(4, engine.status.value.pendingCount)
        assertEquals(1, engine.status.value.pendingUploadsCount)
        assertTrue(engine.status.value.phase is SyncPhase.Offline)

        // Attach fake server transport that returns applied/duplicate, conflict_copy on note, and delta merge!
        val pushedOps = mutableListOf<SyncOperation>()
        val uploadedNames = mutableListOf<String>()
        val fakeTransport = object : SyncTransport {
            override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                pushedOps.addAll(ops)
                val results = ops.mapIndexed { idx, op ->
                    when {
                        op.kind == SyncOpKind.NOTE_SAVE -> SyncPushOpResult(
                            opId = op.opId,
                            status = "conflict_copy",
                            conflictCopyPath = "ops/log (conflict copy).md",
                        )
                        idx == 0 -> SyncPushOpResult(opId = op.opId, status = "duplicate")
                        else -> SyncPushOpResult(opId = op.opId, status = "applied")
                    }
                }
                return SyncPushResponse(results = results, serverCursor = 10L)
            }

            override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse {
                // Remote updates t1 title with a newer clock, while local done=true has a newer clock than remote done=false!
                val remoteT1 = CachedTodo(
                    id = "t1",
                    title = "Renamed on desktop",
                    done = false,
                    bucket = "today",
                    due = "Today",
                    listName = "Ops",
                    sortKey = "A",
                    fieldClocks = mapOf("title" to 9_999L, "done" to 500L),
                    syncRev = 10L,
                )
                val deletedRemote = CachedTodo(
                    id = "t-deleted",
                    title = "Gone",
                    done = false,
                    deletedAt = 9_999L,
                    fieldClocks = mapOf("deleted_at" to 9_999L),
                )
                return SyncDeltaResponse(cursor = 15L, todos = listOf(remoteT1, deletedRemote))
            }

            override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem {
                uploadedNames.add(filename)
                return DocumentItem("doc-99", filename, filename, "Finance", "Today", "1 pp", 1, "Uploaded", emptyList())
            }
        }

        engine.attachTransport(fakeTransport)
        engine.setOfflineOverride(false)
        val synced = engine.syncNow()

        assertEquals(SyncPhase.Synced, synced.phase)
        assertEquals(0, synced.pendingCount)
        assertEquals(0, synced.pendingUploadsCount)
        assertEquals(4, pushedOps.size)
        assertEquals(listOf("receipt.jpg"), uploadedNames)
        assertEquals(listOf("ops/log (conflict copy).md"), synced.conflictCopies)
        assertEquals(15L, engine.snapshot.value.syncCursor)

        // Verify field-level LWW merge: t1 has desktop's newer title AND mobile's newer done=true!
        val mergedT1 = engine.visibleTodos().first { it.id == "t1" }
        assertEquals("Renamed on desktop", mergedT1.title)
        assertTrue(mergedT1.done)
        assertTrue(engine.visibleTodos().none { it.id == "t-deleted" })
        assertTrue(engine.visibleDocuments().any { it.id == "doc-99" })
    }

    @Test
    fun syncWireEncoderMatchesServerPushProtocol() {
        val todo = CachedTodo(
            id = "01960000-0000-7000-8000-000000000001",
            title = "Live test",
            done = false,
            bucket = "today",
            due = "Today",
            listName = "QA",
            sortKey = "V",
            steps = listOf(CachedTodoStep("Step one", true)),
        )
        val op = SyncOperation(
            opId = "01960000-0000-7000-8000-000000000002",
            kind = SyncOpKind.TODO_UPSERT,
            entityId = todo.id,
            timestampMs = 1_765_310_000_000L,
            baseRev = 3L,
            payload = SyncMerge.todoPayload(todo),
        )
        val raw = SyncWireMappers.encodePushBody("android-client", listOf(op))
        assertTrue(raw.contains("\"client_ts\":\""))
        assertTrue(raw.contains("\"base_rev\":3"))
        assertTrue(!raw.contains("\"ts_ms\""))
        assertTrue(raw.contains("\"text\":\"Step one\""))
        assertTrue(!raw.contains("\"due_date\":\"Today\""))
    }
}
