// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SyncCoordinator
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class Audit884Wave8Test {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun cachedNoteToNoteItemTracksBodyLoadedAndPreservesEmptyNotes() {
        val invalidated = CachedNote(
            id = "ops/runbook.md",
            path = "ops/runbook.md",
            title = "Runbook",
            content = "",
            syncRev = 2L,
            versions = emptyList(),
        )
        assertFalse(invalidated.bodyLoaded)
        val invalidatedItem = invalidated.toNoteItem()
        assertEquals(1, invalidatedItem.versions.size)
        assertEquals("current", invalidatedItem.versions.single().id)
        assertFalse(invalidatedItem.versions.single().loaded)

        val genuinelyEmpty = CachedNote(
            id = "ops/empty.md",
            path = "ops/empty.md",
            title = "Empty",
            content = "",
            syncRev = 2L,
            versions = emptyList(),
            bodyLoaded = true,
        )
        assertTrue(genuinelyEmpty.toNoteItem().versions.single().loaded)

        val treeJson = Json.parseToJsonElement(
            """{"tree":[{"path":"ops/stub.md","name":"Stub","updated":"2026-12-12T08:00:00Z"}]}""",
        ).jsonObject
        val parsedTree = TonaJsonMappers.parseNotesTree(treeJson)
        assertEquals(1, parsedTree.size)
        assertFalse(parsedTree.single().versions.single().loaded)
        assertFalse(CachedNote.fromNoteItem(parsedTree.single()).bodyLoaded)

        val loadedEmptyNote = NoteItem(
            id = "ops/empty.md",
            path = "ops/empty.md",
            title = "Empty",
            updated = "Today",
            syncRev = 4L,
            versions = listOf(NoteVersion(id = "current", label = "Current", body = "", loaded = true)),
        )
        assertTrue(CachedNote.fromNoteItem(loadedEmptyNote).bodyLoaded)
    }

    @Test
    fun conflictCopyTriggersAuthoritativeRefetchForOpenNoteEditor() = runBlocking {
        val pageFetches = AtomicInteger(0)
        val calledVersionCurrent = AtomicBoolean(false)
        val server = startNoteServer(
            bodyRef = AtomicReference("Desktop authoritative v2"),
            revRef = AtomicReference("etag-2"),
            syncRevRef = AtomicReference(2L),
            pageFetches = pageFetches,
            calledVersionCurrent = calledVersionCurrent,
        )
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("wave8_conflict"), coalesceDelayMs = 0L)
            val connectivity = StaticConnectivityObserver(true)
            val engine = SyncEngine(wsStore, connectivity)
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val initialNote = NoteItem(
                id = "ops/runbook.md",
                path = "ops/runbook.md",
                title = "Runbook",
                updated = "Today",
                rev = "etag-1",
                syncRev = 1L,
                versions = listOf(NoteVersion(id = "current", label = "Current", body = "Initial v1", loaded = true)),
            )
            engine.seedWorkspace(emptyList(), listOf(initialNote), emptyList(), emptyList())
            engine.attachTransport(
                object : SyncTransport {
                    override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                        SyncPushResponse(
                            results = ops.map { op ->
                                SyncPushOpResult(
                                    opId = op.opId,
                                    status = "conflict_copy",
                                    conflictCopyPath = "ops/runbook-conflict.md",
                                )
                            },
                            serverCursor = 10L,
                        )

                    override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                        SyncDeltaResponse(
                            cursor = 10L,
                            epoch = "ep-1",
                            notes = listOf(
                                CachedNote(
                                    id = "ops/runbook.md",
                                    path = "ops/runbook.md",
                                    title = "Runbook",
                                    content = "",
                                    syncRev = 2L,
                                ),
                            ),
                        )

                    override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
                },
            )

            val state = MutableStateFlow(
                TonaUiState(
                    isInitializing = false,
                    showOnboarding = false,
                    notes = engine.visibleNotes(),
                    activeNoteId = "ops/runbook.md",
                ),
            )
            val host = SessionHost(
                scope = scope,
                state = state,
                streamingText = MutableStateFlow(""),
                docPreview = MutableStateFlow(null),
                stringProvider = { "" },
                pairedBannerOf = { n, h -> "$n $h" },
            ).apply { this.client = client }
            val nav = NavigationCoordinator(host, engine)
            val sync = SyncCoordinator(host, connectivity, engine, onActiveNoteInvalidated = nav::reloadNoteIfUnloaded)
            val workspace = WorkspaceCoordinator(host, engine, onSyncNow = sync::syncNow)
            sync.observe()

            workspace.saveNoteBody("ops/runbook.md", 0, "Stale mobile draft")

            waitUntil {
                val active = state.value.notes.firstOrNull { it.id == "ops/runbook.md" }
                val latest = active?.versions?.lastOrNull()
                latest != null && latest.loaded && latest.body == "Desktop authoritative v2" && active.syncRev == 2L
            }

            val finalNote = state.value.notes.first { it.id == "ops/runbook.md" }
            assertEquals("Desktop authoritative v2", finalNote.versions.last().body)
            assertTrue(finalNote.versions.last().loaded)
            assertEquals(2L, finalNote.syncRev)
            assertEquals("etag-2", finalNote.rev)
            assertFalse("current sentinel must never hit /api/notes/version", calledVersionCurrent.get())
            assertTrue("Expected /api/notes/page refetch", pageFetches.get() >= 1)
            assertTrue(engine.status.value.conflictCopies.contains("ops/runbook-conflict.md"))
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun remoteSyncRevAdvanceAutoRefetchesOpenNoteAndPreservesLoadedEmptyNote() = runBlocking {
        val pageFetches = AtomicInteger(0)
        val calledVersionCurrent = AtomicBoolean(false)
        val bodyRef = AtomicReference("Desktop v3 body")
        val revRef = AtomicReference("etag-3")
        val syncRevRef = AtomicReference(3L)
        val server = startNoteServer(
            bodyRef = bodyRef,
            revRef = revRef,
            syncRevRef = syncRevRef,
            pageFetches = pageFetches,
            calledVersionCurrent = calledVersionCurrent,
        )
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("wave8_syncrev"), coalesceDelayMs = 0L)
            val connectivity = StaticConnectivityObserver(true)
            val engine = SyncEngine(wsStore, connectivity)
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val initialNote = NoteItem(
                id = "ops/plan.md",
                path = "ops/plan.md",
                title = "Plan",
                updated = "Today",
                rev = "etag-1",
                syncRev = 1L,
                versions = listOf(NoteVersion(id = "current", label = "Current", body = "Old v1", loaded = true)),
            )
            engine.seedWorkspace(emptyList(), listOf(initialNote), emptyList(), emptyList())

            val nextDelta = AtomicReference(
                SyncDeltaResponse(
                    cursor = 20L,
                    epoch = "ep-1",
                    notes = listOf(
                        CachedNote(
                            id = "ops/plan.md",
                            path = "ops/plan.md",
                            title = "Plan",
                            content = "",
                            syncRev = 3L,
                        ),
                    ),
                ),
            )
            engine.attachTransport(
                object : SyncTransport {
                    override suspend fun pushSync(clientId: String, ops: List<SyncOperation>) = SyncPushResponse(emptyList())
                    override suspend fun pullSync(since: Long, epoch: String) = nextDelta.get()
                    override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
                },
            )

            val state = MutableStateFlow(
                TonaUiState(
                    isInitializing = false,
                    showOnboarding = false,
                    notes = engine.visibleNotes(),
                    activeNoteId = "ops/plan.md",
                ),
            )
            val host = SessionHost(
                scope = scope,
                state = state,
                streamingText = MutableStateFlow(""),
                docPreview = MutableStateFlow(null),
                stringProvider = { "" },
                pairedBannerOf = { n, h -> "$n $h" },
            ).apply { this.client = client }
            val nav = NavigationCoordinator(host, engine)
            val sync = SyncCoordinator(host, connectivity, engine, onActiveNoteInvalidated = nav::reloadNoteIfUnloaded)
            sync.observe()

            engine.syncNow()
            waitUntil {
                val active = state.value.notes.firstOrNull { it.id == "ops/plan.md" }
                active?.versions?.lastOrNull()?.let { it.loaded && it.body == "Desktop v3 body" } == true
            }
            assertEquals(3L, state.value.notes.first { it.id == "ops/plan.md" }.syncRev)

            // Now simulate server clearing the note to empty "" at sync_rev = 4 and verify no refetch loop.
            bodyRef.set("")
            revRef.set("etag-4")
            syncRevRef.set(4L)
            nextDelta.set(
                SyncDeltaResponse(
                    cursor = 21L,
                    epoch = "ep-1",
                    notes = listOf(
                        CachedNote(
                            id = "ops/plan.md",
                            path = "ops/plan.md",
                            title = "Plan",
                            content = "",
                            syncRev = 4L,
                        ),
                    ),
                ),
            )
            engine.syncNow()
            waitUntil {
                val active = state.value.notes.firstOrNull { it.id == "ops/plan.md" }
                active != null && active.syncRev == 4L && active.versions.lastOrNull()?.loaded == true &&
                    active.versions.lastOrNull()?.body == ""
            }
            val fetchesAtRev4 = pageFetches.get()

            // Same-rev metadata delta must keep bodyLoaded = true without re-fetching.
            nextDelta.set(
                SyncDeltaResponse(
                    cursor = 22L,
                    epoch = "ep-1",
                    notes = listOf(
                        CachedNote(
                            id = "ops/plan.md",
                            path = "ops/plan.md",
                            title = "Plan",
                            content = "",
                            syncRev = 4L,
                        ),
                    ),
                ),
            )
            engine.syncNow()
            // Negative check: no extra page fetch may follow a completed sync; syncNow() has already returned.
            delay(100L)
            assertEquals(fetchesAtRev4, pageFetches.get())
            assertTrue(engine.visibleNotes().first { it.id == "ops/plan.md" }.versions.last().loaded)
            assertFalse(calledVersionCurrent.get())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun loadNoteVersionCurrentRoutesToNotePageEndpoint() = runBlocking {
        val pageFetches = AtomicInteger(0)
        val calledVersionCurrent = AtomicBoolean(false)
        val server = startNoteServer(
            bodyRef = AtomicReference("Server reloaded body"),
            revRef = AtomicReference("etag-9"),
            syncRevRef = AtomicReference(9L),
            pageFetches = pageFetches,
            calledVersionCurrent = calledVersionCurrent,
        )
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("wave8_current_sentinel"), coalesceDelayMs = 0L)
            val connectivity = StaticConnectivityObserver(true)
            val engine = SyncEngine(wsStore, connectivity)
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val unloaded = CachedNote(
                id = "ops/runbook.md",
                path = "ops/runbook.md",
                title = "Runbook",
                content = "",
                syncRev = 9L,
                bodyLoaded = false,
            ).toNoteItem()
            val state = MutableStateFlow(
                TonaUiState(
                    isInitializing = false,
                    showOnboarding = false,
                    notes = listOf(unloaded),
                    activeNoteId = "ops/runbook.md",
                ),
            )
            val host = SessionHost(
                scope = scope,
                state = state,
                streamingText = MutableStateFlow(""),
                docPreview = MutableStateFlow(null),
                stringProvider = { "" },
                pairedBannerOf = { n, h -> "$n $h" },
            ).apply { this.client = client }
            val nav = NavigationCoordinator(host, engine)

            nav.loadNoteVersion("ops/runbook.md", "current")
            waitUntil {
                val updated = state.value.notes.firstOrNull { it.id == "ops/runbook.md" }
                updated?.versions?.lastOrNull()?.let { it.loaded && it.body == "Server reloaded body" } == true
            }

            assertFalse(calledVersionCurrent.get())
            assertEquals(1, pageFetches.get())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    private fun startNoteServer(
        bodyRef: AtomicReference<String>,
        revRef: AtomicReference<String>,
        syncRevRef: AtomicReference<Long>,
        pageFetches: AtomicInteger,
        calledVersionCurrent: AtomicBoolean,
    ): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val path = ex.requestURI.path
            val query = ex.requestURI.rawQuery.orEmpty()
            when {
                path == "/api/notes/page" -> {
                    pageFetches.incrementAndGet()
                    val reqPath = query.substringAfter("path=", "ops/runbook.md").substringBefore("&")
                    val payload = """{"path":"$reqPath","name":"Note","text":"${bodyRef.get()}","rev":"${revRef.get()}","sync_rev":${syncRevRef.get()}}"""
                        .toByteArray(Charsets.UTF_8)
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, payload.size.toLong())
                    ex.responseBody.use { it.write(payload) }
                }
                path == "/api/notes/versions" -> {
                    val payload = """{"versions":[{"id":"v1","time":"2026-12-12T00:00:00Z"}]}""".toByteArray(Charsets.UTF_8)
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, payload.size.toLong())
                    ex.responseBody.use { it.write(payload) }
                }
                path == "/api/notes/version" -> {
                    if (query.contains("id=current") || query.contains("id=latest")) {
                        calledVersionCurrent.set(true)
                        ex.sendResponseHeaders(404, -1)
                        ex.close()
                    } else {
                        val payload = """{"text":"Old snapshot"}""".toByteArray(Charsets.UTF_8)
                        ex.responseHeaders.add("Content-Type", "application/json")
                        ex.sendResponseHeaders(200, payload.size.toLong())
                        ex.responseBody.use { it.write(payload) }
                    }
                }
                else -> {
                    ex.sendResponseHeaders(404, -1)
                    ex.close()
                }
            }
        }
        server.start()
        return server
    }

    private suspend fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!predicate()) {
            if (System.currentTimeMillis() > deadline) {
                error("Timed out waiting for condition after $timeoutMs ms")
            }
            delay(15L)
        }
    }
}
