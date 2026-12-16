// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.MainTab
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress

class Audit1044HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun openUncachedNoteOnlineFetchesAndInsertsIntoStateAndCache() = runTest {
        val server = startLocalServer { path ->
            when (path) {
                "/api/notes/page" ->
                    200 to """{"path":"projects/uncached.md","text":"Fetched note body","rev":"r9","sync_rev":9}"""
                "/api/notes/versions" ->
                    200 to """{"versions":[{"id":"101","time":"2026-04-01T12:00:00Z","size":12}]}"""
                else -> 200 to "{}"
            }
        }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val store = OfflineWorkspaceStore(tempFolder.newFolder("uncached-online"), coalesceDelayMs = 0L)
            val engine = SyncEngine(store, StaticConnectivityObserver(true))
            engine.ensureLoaded()
            val existing = NoteItem(
                id = "projects/existing.md",
                path = "projects/existing.md",
                title = "existing.md",
                updated = CachedNote.LABEL_RECENT,
                versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "Existing", loaded = true)),
            )
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(existing)))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.client = TonaClient("http://127.0.0.1:${server.address.port}")
            val nav = NavigationCoordinator(host, engine)

            nav.openNote("projects/uncached.md#18")
            assertEquals(MainTab.NOTES, state.value.activeTab)
            assertEquals("projects/uncached.md", state.value.activeNoteId)

            waitUntil { state.value.notes.any { it.id == "projects/uncached.md" } }
            val active = state.value.activeNote
            assertNotNull(active)
            assertEquals("uncached.md", active?.title)
            assertEquals("Fetched note body", active?.versions?.last()?.body)
            assertEquals(CachedNote.LABEL_CURRENT, active?.versions?.last()?.label)
            assertTrue(active?.versions?.last()?.loaded == true)
            assertEquals(2, state.value.notes.size)
            assertTrue(engine.visibleNotes().any { it.id == "projects/uncached.md" })
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun openUncachedNoteOnlineClearsActiveNoteIdOnFetchFailure() = runTest {
        val server = startLocalServer { _ -> 404 to """{"error":"not found"}""" }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val store = OfflineWorkspaceStore(tempFolder.newFolder("uncached-404"), coalesceDelayMs = 0L)
            val engine = SyncEngine(store, StaticConnectivityObserver(true))
            engine.ensureLoaded()
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = emptyList()))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.client = TonaClient("http://127.0.0.1:${server.address.port}")
            val nav = NavigationCoordinator(host, engine)

            nav.openNote("projects/missing.md")
            waitUntil { state.value.activeNoteId == null }
            assertNull(state.value.activeNote)
            assertTrue(state.value.notes.isEmpty())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun openUncachedNoteOfflineDoesNotLeaveStaleActiveNoteId() = runTest {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val store = OfflineWorkspaceStore(tempFolder.newFolder("uncached-offline"), coalesceDelayMs = 0L)
            val engine = SyncEngine(store, StaticConnectivityObserver(false))
            engine.ensureLoaded()
            val cached = NoteItem(
                id = "projects/cached.md",
                path = "projects/cached.md",
                title = "cached.md",
                updated = CachedNote.LABEL_RECENT,
                versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "Cached", loaded = true)),
            )
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(cached)))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.client = TonaClient("http://127.0.0.1:8667")
            val nav = NavigationCoordinator(host, engine)

            nav.openNote("projects/uncached.md")
            assertEquals(MainTab.NOTES, state.value.activeTab)
            assertNull(state.value.activeNoteId)
            assertNull(state.value.activeNote)

            nav.openNote("projects/cached.md")
            assertEquals("projects/cached.md", state.value.activeNoteId)
            assertEquals("Cached", state.value.activeNote?.versions?.last()?.body)
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }

    @Test
    fun noteClientAndJsonMappersEmitLocalizedLabelTokens() = runTest {
        val server = startLocalServer { path ->
            when (path) {
                "/api/notes/page" -> 200 to """{"path":"ops/spec.md","text":"Live body","rev":"r3","sync_rev":3}"""
                "/api/notes/versions" -> 200 to """{"versions":[]}"""
                else -> 200 to "{}"
            }
        }
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val seed = NoteItem("ops/spec.md", "ops/spec.md", "Spec", CachedNote.LABEL_RECENT, versions = emptyList())
            val detailed = client.loadNoteDetail(seed)
            assertEquals(1, detailed.versions.size)
            assertEquals("current", detailed.versions.single().id)
            assertEquals(CachedNote.LABEL_CURRENT, detailed.versions.single().label)
            assertFalse(detailed.versions.single().label == "Current")

            val treeJson = TonaJsonMappers.parseObject(
                """{"tree":[{"path":"ops/spec.md","name":"Spec","updated":""}]}""",
            )
            val parsedNotes = TonaJsonMappers.parseNotesTree(treeJson)
            assertEquals(1, parsedNotes.size)
            val treeNote = parsedNotes.single()
            assertEquals(CachedNote.LABEL_RECENT, treeNote.updated)
            assertEquals("current", treeNote.versions.single().id)
            assertEquals(CachedNote.LABEL_CURRENT, treeNote.versions.single().label)

            val chatsJson = TonaJsonMappers.parseObject(
                """{"chats":[{"id":"c1","title":"Demo","updated_at":""}]}""",
            )
            val parsedChats = TonaJsonMappers.parseChatList(chatsJson)
            assertEquals(CachedNote.LABEL_RECENT, parsedChats.single().updated)

            val detailJson = TonaJsonMappers.parseObject("""{"id":"c1","title":"Demo","updated":""}""")
            val parsedChat = TonaJsonMappers.parseChatDetail(detailJson)
            assertEquals(CachedNote.LABEL_RECENT, parsedChat.updated)
        } finally {
            server.stop(0)
        }
    }

    private fun startLocalServer(handler: (String) -> Pair<Int, String>): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val (code, body) = handler(ex.requestURI.path)
            val bytes = body.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(code, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.start()
        return server
    }

    private fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Timed out waiting for condition")
            Thread.sleep(10L)
        }
    }
}
