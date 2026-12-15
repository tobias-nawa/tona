// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.DiscoveredServer
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.NsdDiscovery
import dev.tona.mobile.data.PairingParseResult
import dev.tona.mobile.data.PairingUrl
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoViewFilter
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.sync.CachedDocument
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.CachedNoteVersion
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMerge
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPhase
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.SyncWireMappers
import dev.tona.mobile.ui.todos.groupTodos
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.IOException
import java.net.InetAddress
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicInteger

class Audit799Wave2Test {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun pushSyncDoesNotAdvanceCursorBeforePullDeltaReceivesConcurrentOps() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("cursor_store"))
        val engine = SyncEngine(store, StaticConnectivityObserver(true))
        val pullSinceHistory = mutableListOf<Long>()
        var failPull = false

        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                    SyncPushResponse(
                        results = ops.map { SyncPushOpResult(it.opId, "applied") },
                        serverCursor = if (pullSinceHistory.isEmpty()) 25L else 40L,
                    )

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse {
                    pullSinceHistory.add(since)
                    if (failPull) throw IOException("pull interrupted")
                    return when (since) {
                        0L -> SyncDeltaResponse(cursor = 10L)
                        10L -> SyncDeltaResponse(
                            cursor = 25L,
                            todos = listOf(CachedTodo(id = "desktop-15", title = "Desktop edit at 15", done = false)),
                        )
                        else -> SyncDeltaResponse(cursor = since)
                    }
                }

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )

        // Initial pull advances cursor to 10.
        engine.syncNow()
        assertEquals(10L, engine.snapshot.value.syncCursor)

        // Push returns serverCursor=25, but pullSync must still query since=10 so desktop-15 is not skipped.
        engine.upsertTodo("Mobile edit", "today", "", "Ops")
        engine.syncNow()
        assertEquals(listOf(0L, 10L), pullSinceHistory)
        assertTrue(engine.visibleTodos().any { it.id == "desktop-15" })
        assertEquals(25L, engine.snapshot.value.syncCursor)

        // If pullSync fails after pushSync succeeds, cursor must remain at 25 (not jump to push's 40).
        failPull = true
        engine.upsertTodo("Second mobile edit", "today", "", "Ops")
        val errStatus = engine.syncNow()
        assertTrue(errStatus.phase is SyncPhase.Error)
        assertEquals(25L, engine.snapshot.value.syncCursor)
    }

    @Test
    fun mergeSingleNoteKeepsLocalSyncRevWhenPendingAndInvalidatesStaleCacheWhenIdle() {
        val local = CachedNote(
            id = "n1",
            path = "ops/runbook.md",
            title = "Runbook",
            content = "Cached body v5",
            syncRev = 5L,
            contentRev = "hash-v5",
            versions = listOf(CachedNoteVersion("current", CachedNote.LABEL_CURRENT, "Cached body v5")),
        )
        val metadataNewer = CachedNote(
            id = "n1",
            path = "ops/runbook.md",
            title = "Runbook Renamed",
            content = "",
            syncRev = 9L,
            contentRev = "",
            versions = emptyList(),
        )

        // Pending local edit must keep its base syncRev (5) and local body.
        val mergedPending = SyncMerge.mergeNotes(
            local = listOf(local),
            remote = listOf(metadataNewer),
            pendingPaths = setOf("ops/runbook.md"),
        ).single()
        assertEquals(5L, mergedPending.syncRev)
        assertEquals("Cached body v5", mergedPending.content)
        assertEquals("Runbook Renamed", mergedPending.title)

        // Idle note receiving metadata-only pull with newer syncRev must clear stale cached body.
        val mergedIdle = SyncMerge.mergeNotes(
            local = listOf(local),
            remote = listOf(metadataNewer),
            pendingPaths = emptySet(),
        ).single()
        assertEquals(9L, mergedIdle.syncRev)
        assertEquals("", mergedIdle.content)
        assertEquals("", mergedIdle.contentRev)
        assertTrue(mergedIdle.versions.isEmpty())

        // Metadata-only refresh with syncRev == 0 (e.g. listNotes) preserves valid cached body.
        val metadataNoRev = metadataNewer.copy(syncRev = 0L)
        val mergedUnchanged = SyncMerge.mergeNotes(
            local = listOf(local),
            remote = listOf(metadataNoRev),
            pendingPaths = emptySet(),
        ).single()
        assertEquals(5L, mergedUnchanged.syncRev)
        assertEquals("Cached body v5", mergedUnchanged.content)
    }

    @Test
    fun versionNameFallbackIsOnePointZero() {
        assertTrue(
            "Expected versionName to start with 1.0.0, got ${BuildConfig.VERSION_NAME}",
            BuildConfig.VERSION_NAME.startsWith("1.0.0"),
        )
    }

    @Test
    fun patchTodoEmitsSparsePayloadAndExplicitlyClearsDueDateForNoneBucket() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("sparse_patch_store"))
        val engine = SyncEngine(store, StaticConnectivityObserver(false))
        val seed = TodoItem(
            id = "t1",
            title = "Original",
            done = false,
            bucket = "overdue",
            due = "2026-04-01",
            listName = "Ops",
            sortKey = "V",
        )
        engine.seedWorkspace(listOf(seed), emptyList(), emptyList(), emptyList())

        // Title-only edit must send ONLY "title" and omit done, list_name, due_bucket, due_date, subtasks.
        engine.patchTodo(seed.copy(title = "Renamed"))
        val titleOp = engine.snapshot.value.outbox.last()
        assertEquals(setOf("title"), titleOp.payload.keys)
        assertEquals("Renamed", titleOp.payload["title"]?.jsonPrimitive?.contentOrNull)
        assertFalse("done" in titleOp.payload)
        assertFalse("list_name" in titleOp.payload)
        assertEquals("overdue", engine.visibleTodos().single().bucket)

        // Clearing due date to bucket "none" must send due_bucket="none" and due_date="" with no stale date.
        val current = engine.visibleTodos().single()
        engine.patchTodo(current.copy(bucket = "none", due = "2026-04-01"))
        val clearDueOp = engine.snapshot.value.outbox.last()
        assertEquals(setOf("due_bucket", "due_date"), clearDueOp.payload.keys)
        assertEquals("none", clearDueOp.payload["due_bucket"]?.jsonPrimitive?.contentOrNull)
        assertEquals("", clearDueOp.payload["due_date"]?.jsonPrimitive?.contentOrNull)
        assertEquals("", engine.visibleTodos().single().due)
    }

    @Test
    fun permanent4xxUploadIsQuarantinedAndPullDeltaAlwaysRuns() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("upload_quarantine_store"))
        val engine = SyncEngine(store, StaticConnectivityObserver(true))
        val badUpload = requireNotNull(engine.queueUpload("unsupported.exe", "application/octet-stream", byteArrayOf(1, 2, 3)))
        engine.queueUpload("valid.pdf", "application/pdf", byteArrayOf(4, 5, 6))
        val pullCalls = AtomicInteger(0)

        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                    SyncPushResponse(emptyList())

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse {
                    pullCalls.incrementAndGet()
                    return SyncDeltaResponse(
                        cursor = 12L,
                        todos = listOf(CachedTodo(id = "from-pull", title = "Pulled despite upload error", done = false)),
                        documents = listOf(
                            CachedDocument("doc-ok", "valid.pdf", "valid.pdf", "Inbox", "Today", "1 pp", 1),
                        ),
                    )
                }

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem {
                    if (filename == "unsupported.exe") throw TonaApiException(415, "Unsupported media type")
                    return DocumentItem("doc-ok", filename, filename, "Inbox", "Today", "1 pp", 1, "", emptyList())
                }
            },
        )

        val status = engine.syncNow()
        assertEquals(SyncPhase.Synced, status.phase)
        assertEquals(0, status.pendingUploadsCount)
        assertEquals(1, pullCalls.get())
        assertTrue(engine.visibleTodos().any { it.id == "from-pull" })
        assertTrue(engine.visibleDocuments().any { it.id == "doc-ok" })
        assertNull("Quarantined upload blob must be deleted", store.readUploadBlob(badUpload.relativeFile))
        assertTrue(status.rejectedNotices.any { it.contains("unsupported.exe") && it.contains("Unsupported media type") })

        // Transient 500 upload error must keep upload queued yet STILL run pullDelta.
        engine.queueUpload("retry-me.pdf", "application/pdf", byteArrayOf(7, 8, 9))
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                    SyncPushResponse(emptyList())

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse {
                    pullCalls.incrementAndGet()
                    return SyncDeltaResponse(cursor = 18L)
                }

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem {
                    throw TonaApiException(500, "Temporary storage error")
                }
            },
        )
        val transientStatus = engine.syncNow()
        assertTrue(transientStatus.phase is SyncPhase.Error)
        assertEquals(1, transientStatus.pendingUploadsCount)
        assertEquals(2, pullCalls.get())
        assertEquals(18L, engine.snapshot.value.syncCursor)
    }

    @Test
    fun pushOutboxBoundsBatchByUtf8ByteSize() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("push_bytes_store"))
        val engine = SyncEngine(store, StaticConnectivityObserver(true))

        // 4 notes of ~1.1 MiB each exceed 3 MiB together so batches must split by UTF-8 byte size.
        val chunkBody = "a".repeat(1_150_000)
        repeat(4) { idx ->
            val note = NoteItem("n$idx", "notes/big-$idx.md", "Big $idx", "Today", versions = listOf(NoteVersion("c", "c", "")))
            engine.saveNote(note, chunkBody, 0)
        }
        val observedByteSizes = mutableListOf<Int>()
        val observedCounts = mutableListOf<Int>()
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                    observedCounts.add(ops.size)
                    observedByteSizes.add(SyncWireMappers.encodedPushBodyByteSize(clientId, ops))
                    return SyncPushResponse(results = ops.map { SyncPushOpResult(it.opId, "applied") })
                }

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = SyncDeltaResponse(cursor = 5L)

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )
        engine.syncNow()
        assertEquals(listOf(2, 2), observedCounts)
        assertTrue(observedByteSizes.all { it <= SyncEngine.MAX_PUSH_BATCH_BYTES })
    }

    @Test
    fun pushOutboxHalvesBatchOn413AndQuarantinesOversizedOps() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("push_413_store"))
        val engine = SyncEngine(store, StaticConnectivityObserver(true))

        // HTTP 413 on multi-op batch halves batch size until accepted, and a single >4 MiB op is quarantined.
        val hugeBody = "x".repeat(4 * 1024 * 1024 + 512)
        engine.saveNote(NoteItem("huge", "notes/huge.md", "Huge", "Today", versions = emptyList()), hugeBody, 0)
        engine.upsertTodo("Small 1", "today", "", "Ops")
        engine.upsertTodo("Small 2", "today", "", "Ops")
        engine.upsertTodo("Small 3", "today", "", "Ops")

        val retryBatchCounts = mutableListOf<Int>()
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                    retryBatchCounts.add(ops.size)
                    if (ops.size > 1) throw TonaApiException(413, "Payload too large")
                    return SyncPushResponse(results = ops.map { SyncPushOpResult(it.opId, "applied") })
                }

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = SyncDeltaResponse(cursor = 9L)

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )
        val finalStatus = engine.syncNow()
        assertEquals(SyncPhase.Synced, finalStatus.phase)
        assertEquals(0, finalStatus.pendingCount)
        assertEquals(listOf(3, 1, 1, 1), retryBatchCounts)
        assertTrue(finalStatus.rejectedNotices.any { it.contains("notes/huge.md") })

        // A single op rejected with HTTP 413 by the server must be quarantined instead of stalling the queue.
        engine.upsertTodo("Rejected 413 single", "today", "", "Ops")
        engine.upsertTodo("Allowed after 413", "today", "", "Ops")
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                    if (ops.any { it.payload["title"]?.jsonPrimitive?.contentOrNull == "Rejected 413 single" }) {
                        throw TonaApiException(413, "Entity too large")
                    }
                    return SyncPushResponse(results = ops.map { SyncPushOpResult(it.opId, "applied") })
                }

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = SyncDeltaResponse(cursor = 11L)

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )
        val afterSingle413 = engine.syncNow()
        assertEquals(SyncPhase.Synced, afterSingle413.phase)
        assertEquals(0, afterSingle413.pendingCount)
        assertTrue(afterSingle413.rejectedNotices.any { it.contains("Entity too large") })
    }

    @Test
    fun nsdDiscoveryPrefersIpv4AndBracketsStrippedIpv6ForPairingUrl() {
        val linkLocalV6 = InetAddress.getByName("fe80::1")
        val ulaV6 = InetAddress.getByName("fd12:3456::1")
        val lanV4 = InetAddress.getByName("192.168.1.42")

        assertEquals("192.168.1.42", NsdDiscovery.selectBestHost(listOf(linkLocalV6, ulaV6, lanV4)))
        val chosenUla = NsdDiscovery.selectBestHost(listOf(linkLocalV6, ulaV6))
        assertEquals(ulaV6.hostAddress, chosenUla)
        assertEquals("fe80::1", NsdDiscovery.stripScopeZone("fe80::1%wlan0"))

        val ipv6Server = DiscoveredServer(name = "Studio", host = "fe80::1%wlan0", port = 8667)
        assertEquals("http://[fe80::1]:8667", ipv6Server.baseUrl)
        assertEquals("[fe80::1]:8667", ipv6Server.hostLabel)
        val parsed = PairingUrl.parse(ipv6Server.baseUrl)
        assertTrue("Expected valid PairingUrl for bracketed IPv6, got $parsed", parsed is PairingParseResult.Valid)
        assertEquals("http://[fe80::1]:8667", (parsed as PairingParseResult.Valid).value.baseUrl)

        val ulaServer = DiscoveredServer(name = "Desk", host = chosenUla!!, port = 8667)
        assertEquals("http://[$chosenUla]:8667", ulaServer.baseUrl)
        assertTrue(PairingUrl.parse(ulaServer.baseUrl) is PairingParseResult.Valid)
        // Verify OkHttp HttpUrl parsing inside TonaClient succeeds on the bracketed IPv6 URL.
        assertEquals("", TonaClient(ulaServer.baseUrl).currentCookie())
    }

    @Test
    fun todosTodayFilterAndUpcomingTodayGroupIncludeOverdueItems() {
        val todos = listOf(
            TodoItem("t-over", "Overdue open", done = false, bucket = "overdue", due = "2026-04-01", listName = "Ops"),
            TodoItem("t-today", "Today open", done = false, bucket = "today", due = "Today", listName = "Ops"),
            TodoItem("t-today-done", "Today done", done = true, bucket = "today", due = "Today", listName = "Ops"),
            TodoItem("t-week", "Next week", done = false, bucket = "week", due = "2026-04-20", listName = "Ops"),
        )

        val todayOnly = groupTodos(todos, TodoViewFilter.TODAY, "Today", "Upcoming").single().second
        assertEquals(listOf("t-over", "t-today", "t-today-done"), todayOnly.map { it.id })
        assertEquals(2, todayOnly.count { !it.done })

        val upcomingGroups = groupTodos(todos, TodoViewFilter.UPCOMING, "Today", "Upcoming").toMap()
        val todayGroup = upcomingGroups.getValue("Today")
        val upcomingGroup = upcomingGroups.getValue("Upcoming")
        assertEquals(listOf("t-over", "t-today"), todayGroup.map { it.id })
        assertEquals(2, todayGroup.count { !it.done })
        assertEquals(listOf("t-week"), upcomingGroup.map { it.id })
    }

    @Test
    fun tonaClientDistinguishesTransient5xxAuthFailureFromRevokedPairing() = runTest {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val authStatusCode = AtomicInteger(503)
        val revokedCount = AtomicInteger(0)
        server.createContext("/api/models") { ex ->
            ex.sendResponseHeaders(401, -1)
            ex.close()
        }
        server.createContext("/api/auth") { ex ->
            val code = authStatusCode.get()
            val body = if (code == 503) """{"message":"Backend restarting"}""" else """{"error":"bad_token","message":"Revoked"}"""
            ex.sendResponseHeaders(code, body.toByteArray().size.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.start()
        try {
            val client = TonaClient(
                baseUrl = "http://127.0.0.1:${server.address.port}",
                cookieHeader = "tona_session=cookie-1",
                deviceToken = "tok-live",
                deviceId = "dev-1",
                onAuthRevoked = { revokedCount.incrementAndGet() },
            )

            try {
                client.listModels()
                fail("Expected transient 503 TonaApiException")
            } catch (err: TonaApiException) {
                assertEquals(503, err.code)
                assertFalse("Transient 503 must not claim device was revoked", err.message.orEmpty().contains("revoked", true))
            }
            assertEquals(0, revokedCount.get())
            assertEquals("tok-live", client.currentDeviceToken())
            assertEquals("tona_session=cookie-1", client.currentCookie())

            // Now return 401 from /api/auth: pairing must be treated as revoked.
            authStatusCode.set(401)
            try {
                client.listModels()
                fail("Expected 401 revoked TonaApiException")
            } catch (err: TonaApiException) {
                assertEquals(401, err.code)
                assertTrue(err.message.orEmpty().contains("revoked", true))
            }
            assertEquals(1, revokedCount.get())
            assertNull(client.currentDeviceToken())
            assertEquals("", client.currentCookie())
        } finally {
            server.stop(0)
        }
    }
}
