// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.content.SharedPreferences
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SearchHitItem
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.ui.notes.groupSupportedSearchHits
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.lang.reflect.Proxy
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicReference

class Audit874Wave6Test {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun repeatedOfflineNoteSavesCoalesceAndPreserveOriginalBaseRev() = runTest {
        var clock = 1_700_000_000_000L
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("note_coalesce_ws"), coalesceDelayMs = 0L)
        val engine = SyncEngine(wsStore, StaticConnectivityObserver(false), clockMs = { clock })
        val seeded = NoteItem(
            id = "n-plan",
            path = "ops/plan.md",
            title = "Plan",
            updated = "Today",
            rev = "hash-v7",
            syncRev = 7L,
            versions = listOf(NoteVersion("current", "Current", "Server v7", loaded = true)),
        )
        engine.seedWorkspace(emptyList(), listOf(seeded), emptyList(), emptyList())

        val todo = engine.upsertTodo("Keep outbox order", "today", "Today", "Ops")
        clock += 1_000L
        engine.saveNote(seeded, "Offline draft 1", 0)
        val firstOp = engine.snapshot.value.outbox.single { it.kind == SyncOpKind.NOTE_SAVE }
        assertEquals(7L, firstOp.baseRev)
        assertEquals("hash-v7", firstOp.payload["content_rev"]?.jsonPrimitive?.contentOrNull)

        clock += 5_000L
        // Second offline edit even with changed note rev/syncRev must coalesce in place and keep original baseRev.
        engine.saveNote(seeded.copy(rev = "stale-rev", syncRev = 99L), "Offline draft 2", 0)
        val outboxAfterExisting = engine.snapshot.value.outbox
        assertEquals(2, outboxAfterExisting.size)
        assertEquals(todo.id, outboxAfterExisting[0].entityId)
        val coalescedOp = outboxAfterExisting[1]
        assertEquals(SyncOpKind.NOTE_SAVE, coalescedOp.kind)
        assertEquals("ops/plan.md", coalescedOp.entityId)
        assertNotEquals(firstOp.opId, coalescedOp.opId)
        assertEquals(7L, coalescedOp.baseRev)
        assertEquals("hash-v7", coalescedOp.payload["content_rev"]?.jsonPrimitive?.contentOrNull)
        assertEquals("Offline draft 2", coalescedOp.payload["text"]?.jsonPrimitive?.contentOrNull)
        assertEquals(clock, coalescedOp.timestampMs)

        val visiblePlan = engine.visibleNotes().single { it.path == "ops/plan.md" }
        assertEquals("Offline draft 2", visiblePlan.versions.last().body)
        assertEquals(7L, visiblePlan.syncRev)
        assertEquals("hash-v7", visiblePlan.rev)
        assertTrue(visiblePlan.pendingSync)

        // Newly created offline note (baseRev = 0, blank content_rev) also coalesces into one op.
        val newNote = NoteItem("n-new", "ops/new.md", "New", "Today", rev = "", syncRev = 0L, versions = emptyList())
        clock += 1_000L
        engine.saveNote(newNote, "New draft 1", 0)
        val newFirstOp = engine.snapshot.value.outbox.single { it.entityId == "ops/new.md" }
        clock += 1_000L
        engine.saveNote(newNote, "New draft 2", 0)

        val newNoteOps = engine.snapshot.value.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE && it.entityId == "ops/new.md" }
        assertEquals(1, newNoteOps.size)
        assertNotEquals(newFirstOp.opId, newNoteOps.single().opId)
        assertEquals(0L, newNoteOps.single().baseRev)
        assertFalse("content_rev" in newNoteOps.single().payload)
        assertEquals("New draft 2", newNoteOps.single().payload["text"]?.jsonPrimitive?.contentOrNull)
    }

    @Test
    fun enterOfflineDemoClearsPersistedSessionAndResetsWorkspaceBeforeSeeding() = runTest {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("demo_isolation_ws"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            engine.attachTransport(
                object : SyncTransport {
                    override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                        SyncPushResponse(emptyList())

                    override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                        SyncDeltaResponse(cursor = 42L, epoch = "ep-prod")

                    override suspend fun uploadDocument(filename: String, bytes: ByteArray) = error("unused")
                },
            )
            engine.syncNow()
            engine.upsertTodo("Private paired task", "today", "Today", "Work")
            engine.queueUpload("private-tax.pdf", "application/pdf", byteArrayOf(1, 2, 3))
            assertEquals(42L, engine.snapshot.value.syncCursor)
            assertEquals("ep-prod", engine.snapshot.value.syncEpoch)
            assertEquals(1, engine.snapshot.value.outbox.size)
            assertEquals(1, engine.snapshot.value.pendingUploads.size)

            val sessionStore = SessionStore(securePrefs = null, uiPrefs = dummyPrefs(), keystoreUnavailable = true)
            sessionStore.saveSession(
                StoredSession(
                    serverName = "Studio Mac",
                    baseUrl = "http://192.168.1.50:8667",
                    cookieHeader = "tona_app_8667=prod-cookie",
                    transport = "LAN",
                    deviceToken = "prod-device-token",
                    deviceId = "dev-1",
                ),
            )
            assertEquals("prod-device-token", sessionStore.loadSession()?.deviceToken)

            val state = MutableStateFlow(
                TonaUiState(
                    isInitializing = false,
                    showOnboarding = false,
                    offlineDemo = false,
                    pendingUploads = engine.snapshot.value.pendingUploads,
                ),
            )
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "Demo" }, { a, b -> "$a $b" })
            val auth = AuthCoordinator(host, sessionStore, engine, enableNsdDiscovery = false, discoverServers = { flowOf(emptyList()) })

            auth.enterOfflineDemo()
            waitUntil {
                state.value.offlineDemo &&
                    sessionStore.loadSession() == null &&
                    engine.snapshot.value.outbox.isEmpty() &&
                    engine.snapshot.value.todos.isNotEmpty()
            }

            assertNull("Persisted session must be cleared on entering Offline Demo", sessionStore.loadSession())
            assertTrue("Paired outbox must be cleared", engine.snapshot.value.outbox.isEmpty())
            assertTrue("Paired pending uploads must be cleared", engine.snapshot.value.pendingUploads.isEmpty())
            assertEquals(0L, engine.snapshot.value.syncCursor)
            assertEquals("", engine.snapshot.value.syncEpoch)
            assertTrue("UI pending uploads must be cleared", state.value.pendingUploads.isEmpty())
            assertTrue("Private paired tasks must not leak into Demo", engine.visibleTodos().none { it.title == "Private paired task" })
            assertTrue("Demo workspace must seed cleanly", engine.visibleTodos().isNotEmpty())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }

    @Test
    fun authRevocationClearsPersistedSessionAndLocalWorkspace() = runTest {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/models") { ex ->
            ex.sendResponseHeaders(401, -1)
            ex.close()
        }
        server.createContext("/api/auth") { ex ->
            val body = """{"error":"bad_token","message":"Revoked"}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(401, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("revoke_clear_ws"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            engine.upsertTodo("Private task before revoke", "today", "Today", "Ops")
            engine.queueUpload("secret.pdf", "application/pdf", byteArrayOf(4, 5, 6))

            val session = StoredSession(
                serverName = "Home Host",
                baseUrl = "http://127.0.0.1:${server.address.port}",
                cookieHeader = "tona_app_8667=stale",
                transport = "LAN",
                deviceToken = "revoked-token",
                deviceId = "dev-9",
            )
            val sessionStore = SessionStore(securePrefs = null, uiPrefs = dummyPrefs(), keystoreUnavailable = true)
            sessionStore.saveSession(session)

            val state = MutableStateFlow(
                TonaUiState(
                    showOnboarding = false,
                    todos = engine.visibleTodos(),
                    pendingUploads = engine.snapshot.value.pendingUploads,
                ),
            )
            val client = TonaRemoteActions.buildClient(session, sessionStore, state, engine)
            try {
                client.listModels()
                fail("Expected 401 revoked exception")
            } catch (err: TonaApiException) {
                assertEquals(401, err.code)
            }

            assertTrue(state.value.authRevoked)
            assertNull("Revoked session must be cleared from SessionStore", sessionStore.loadSession())
            assertTrue("Local workspace todos must be wiped on revocation", engine.snapshot.value.todos.isEmpty())
            assertTrue("Local outbox must be wiped on revocation", engine.snapshot.value.outbox.isEmpty())
            assertTrue("Local pending uploads must be wiped on revocation", engine.snapshot.value.pendingUploads.isEmpty())
            assertTrue("UI todos must be cleared on revocation", state.value.todos.isEmpty())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun loadNoteDetailAndCachePreservesPendingLocalDraftWhileMergingHistory() = runTest {
        val server = startLocalServer { path, _ ->
            when (path) {
                "/api/notes/page" ->
                    """{"path":"ops/runbook.md","text":"Stale server body","rev":"rev-5","sync_rev":5}"""
                "/api/notes/versions" ->
                    """{"versions":[{"id":"v1","time":"2026-04-01T10:00:00Z","size":12}]}"""
                else -> "{}"
            }
        }
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("pending_note_detail_ws"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            val initial = NoteItem(
                id = "n1",
                path = "ops/runbook.md",
                title = "Runbook",
                updated = "Today",
                rev = "rev-5",
                syncRev = 5L,
                versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "Stale server body", loaded = true)),
            )
            engine.seedWorkspace(emptyList(), listOf(initial), emptyList(), emptyList())
            engine.saveNote(initial, "Unsynced offline draft", 0)

            val pendingNote = engine.visibleNotes().single()
            assertTrue(pendingNote.pendingSync)
            assertEquals("Unsynced offline draft", pendingNote.versions.last().body)

            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(pendingNote)))
            val client = TonaClient("http://127.0.0.1:${server.address.port}")

            TonaRemoteActions.loadNoteDetailAndCache(client, engine, pendingNote, state)

            val uiNote = state.value.notes.single()
            assertTrue("Pending sync badge must remain true", uiNote.pendingSync)
            assertEquals("Unsynced offline draft", uiNote.versions.last().body)
            assertEquals(5L, uiNote.syncRev)
            assertEquals("rev-5", uiNote.rev)
            assertEquals(listOf("v1", "current"), uiNote.versions.map { it.id })
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun searchRequestsSupportedKindsAndFiltersUnsupportedHitsFromUiGroups() = runTest {
        val capturedQuery = AtomicReference<String?>()
        val server = startLocalServer { path, query ->
            if (path == "/api/search") {
                capturedQuery.set(query)
                """
                {
                  "hits": [
                    {"kind": "note", "src": "ops/plan.md", "title": "Plan", "snippet": "Steps"},
                    {"kind": "document", "src": "doc-1", "title": "Invoice", "snippet": "Tax"},
                    {"kind": "chat", "src": "c-1", "title": "Budget", "snippet": "Q2"},
                    {"kind": "todo", "src": "t-1", "title": "Pay tax", "snippet": "Due Friday"},
                    {"kind": "source", "src": "src/main.go", "title": "main.go", "snippet": "func main()"},
                    {"kind": "code", "src": "engine/core.cpp", "title": "core.cpp", "snippet": "int x"}
                  ]
                }
                """.trimIndent()
            } else {
                "{}"
            }
        }
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val hits = client.search("invoice")
            val query = capturedQuery.get().orEmpty()
            assertTrue("Expected kinds=note,document,chat,todo in query, got $query", query.contains("kinds=note%2Cdocument%2Cchat%2Ctodo") || query.contains("kinds=note,document,chat,todo"))

            val grouped = groupSupportedSearchHits(hits)
            assertEquals(setOf("note", "document", "chat", "todo"), grouped.keys)
            assertFalse("source" in grouped)
            assertFalse("code" in grouped)

            // Unsupported-only hits produce an empty map so UI renders "No matches".
            val unsupportedOnly = listOf(
                SearchHitItem("source", "src/a.go", "a.go", "pkg"),
                SearchHitItem("code", "src/b.cpp", "b.cpp", "fn"),
            )
            assertTrue(groupSupportedSearchHits(unsupportedOnly).isEmpty())
        } finally {
            server.stop(0)
        }
    }

    private fun dummyPrefs(): SharedPreferences = Proxy.newProxyInstance(
        SharedPreferences::class.java.classLoader,
        arrayOf(SharedPreferences::class.java),
    ) { _, _, _ -> null } as SharedPreferences

    private fun startLocalServer(handler: (String, String?) -> String): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val body = handler(ex.requestURI.path, ex.requestURI.rawQuery).toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        return server
    }

    private suspend fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!predicate()) {
            assertTrue("Condition timed out", System.currentTimeMillis() < deadline)
            // Real delay: runTest's virtual clock would skip it and spin the CPU while worker threads need it.
            withContext(Dispatchers.Default) { delay(20L) }
        }
    }
}
