// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.app.Application
import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.R
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.SyncWireMappers
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.net.InetSocketAddress

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class TodoSearchPruningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private val scopes = mutableListOf<CoroutineScope>()

    @After
    fun tearDown() = runBlocking {
        scopes.forEach { it.coroutineContext[Job]?.cancelAndJoin() }
        scopes.clear()
    }

    @Test
    fun pruneSearchHitsDropsMissingTodosOnlyWhenAuthoritative() {
        val keepTodo = TodoItem(id = "t-keep", title = "Keep", done = false, bucket = "week", due = "Apr 21", listName = "General")
        val hits = listOf(
            SearchHitItem("todo", "t-keep", "Keep", "General"),
            SearchHitItem("todo", "t-gone", "Gone", "General"),
            SearchHitItem("note", "n-1", "Note", "Today"),
        )

        val pruned = TonaStateReducers.pruneSearchHitsForCollections(
            hits = hits,
            notes = null,
            documents = null,
            chats = null,
            todos = listOf(keepTodo),
        )
        assertEquals(listOf("t-keep", "n-1"), pruned.map { it.id })

        val untouched = TonaStateReducers.pruneSearchHitsForCollections(
            hits = hits,
            notes = null,
            documents = null,
            chats = null,
            todos = null,
        )
        assertEquals(hits.map { it.id }, untouched.map { it.id })
    }

    @Test
    fun applyRemoteRefreshPrunesRemovedTodoSearchHitsWhenAuthoritative() {
        val keepTodo = TodoItem(id = "t-keep", title = "Keep", done = false, bucket = "today", due = "Today", listName = "General")
        val removedTodo = TodoItem(id = "t-removed", title = "Removed", done = false, bucket = "today", due = "Today", listName = "General")
        val cur = TonaUiState(
            isInitializing = false,
            showOnboarding = false,
            todos = listOf(keepTodo, removedTodo),
            activeTodoId = removedTodo.id,
            searchHits = listOf(
                SearchHitItem("todo", keepTodo.id, keepTodo.title, "General"),
                SearchHitItem("todo", removedTodo.id, removedTodo.title, "General"),
            ),
        )

        val nonAuthoritative = TonaStateReducers.applyRemoteRefresh(
            cur,
            TonaStateReducers.RemoteRefreshUpdate(
                models = emptyList(),
                activeModel = "",
                todos = listOf(keepTodo),
                documents = emptyList(),
                notes = emptyList(),
                chats = null,
                todosAuthoritative = false,
                notesAuthoritative = false,
                docsAuthoritative = false,
            ),
        )
        assertEquals(listOf(keepTodo.id, removedTodo.id), nonAuthoritative.searchHits.map { it.id })

        val authoritative = TonaStateReducers.applyRemoteRefresh(
            cur,
            TonaStateReducers.RemoteRefreshUpdate(
                models = emptyList(),
                activeModel = "",
                todos = listOf(keepTodo),
                documents = emptyList(),
                notes = emptyList(),
                chats = null,
                todosAuthoritative = true,
                notesAuthoritative = false,
                docsAuthoritative = false,
            ),
        )
        assertEquals(listOf(keepTodo.id), authoritative.searchHits.map { it.id })
        assertEquals(null, authoritative.activeTodoId)
    }

    @Test
    fun mergeSnapshotIntoUiStatePrunesDeletedAndLocalScopeTodoHits() = runBlocking {
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("todo_prune_sync"))
        val connectivity = StaticConnectivityObserver(initialOnline = true)
        val syncEngine = SyncEngine(wsStore, connectivity)
        val keep = TodoItem(id = "t-keep", title = "Shared task", done = false, bucket = "week", due = "Apr 22", listName = "General")
        val deleted = TodoItem(id = "t-del", title = "Deleted task", done = false, bucket = "today", due = "Today", listName = "General")
        val local = TodoItem(id = "t-local", title = "Desktop-only task", done = false, bucket = "today", due = "Today", listName = "General")
        syncEngine.seedWorkspace(listOf(keep, deleted, local), emptyList(), emptyList(), emptyList())

        val initialDelta = SyncDeltaResponse(
            cursor = 5L,
            epoch = "ep-1",
            todos = listOf(
                CachedTodo(id = keep.id, title = keep.title, done = false, bucket = "week", due = "Apr 22", listName = "General"),
                CachedTodo(id = deleted.id, title = deleted.title, done = false, bucket = "today", due = "Today", listName = "General"),
                CachedTodo(id = local.id, title = local.title, done = false, bucket = "today", due = "Today", listName = "General"),
            ),
        )
        val removalDelta = SyncDeltaResponse(
            cursor = 10L,
            epoch = "ep-1",
            todos = listOf(
                CachedTodo(id = deleted.id, title = deleted.title, done = false, deletedAt = 1_700_000_000_000L),
                CachedTodo(
                    id = local.id,
                    title = local.title,
                    done = false,
                    deletedAt = SyncWireMappers.LOCAL_SCOPE_TOMBSTONE_MS,
                    localScopeExcluded = true,
                ),
            ),
        )
        var pullCount = 0
        syncEngine.attachTransport(object : SyncTransport {
            override suspend fun pushSync(clientId: String, ops: List<SyncOperation>) =
                SyncPushResponse(results = emptyList(), serverCursor = 10L)
            override suspend fun pullSync(since: Long, epoch: String) =
                if (pullCount++ == 0) initialDelta else removalDelta
            override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem? = null
        })
        syncEngine.syncNow()
        syncEngine.syncNow()

        val cur = TonaUiState(
            isInitializing = false,
            showOnboarding = false,
            todos = listOf(keep, deleted, local),
            searchHits = listOf(
                SearchHitItem("todo", keep.id, keep.title, "General"),
                SearchHitItem("todo", deleted.id, deleted.title, "General"),
                SearchHitItem("todo", local.id, local.title, "General"),
            ),
        )
        val merged = TonaStateReducers.mergeSnapshotIntoUiState(cur, syncEngine.snapshot.value, syncEngine)
        assertEquals(listOf(keep.id), merged.todos.map { it.id })
        assertEquals(listOf(keep.id), merged.searchHits.map { it.id })
    }

    @Test
    fun deleteTodoAndSearchPruneStaleTodoHitsInWorkspaceCoordinator() {
        val fx = buildFixture()
        val workspace = WorkspaceCoordinator(
            host = fx.host,
            syncEngine = fx.syncEngine,
            onSyncNow = {},
            searchDebounceMs = 0L,
        )
        val auth = AuthCoordinator(
            host = fx.host,
            store = fx.store,
            syncEngine = fx.syncEngine,
            enableNsdDiscovery = false,
            discoverServers = { flowOf(emptyList()) },
        )
        auth.enterOfflineDemo()
        waitUntil { fx.syncEngine.snapshot.value.todos.isNotEmpty() && fx.state.value.todos.isNotEmpty() }

        workspace.updateSearchQuery("Helios-9")
        assertTrue(fx.state.value.searchHits.any { it.kind == "todo" && it.id == "t2" })

        workspace.deleteTodo("t2")
        waitUntil { fx.state.value.todos.none { it.id == "t2" } }
        assertTrue(fx.state.value.searchHits.none { it.kind == "todo" && it.id == "t2" })

        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/search") { ex ->
            val body = """{"hits":[
                {"kind":"todo","src":"t1","title":"Visible todo","snippet":"Finance"},
                {"kind":"todo","src":"t-local","title":"Desktop only","snippet":"Private"}
            ]}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            fx.host.client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            fx.state.value = fx.state.value.copy(offlineDemo = false, searchQuery = "", searchHits = emptyList())
            workspace.updateSearchQuery("todo")
            waitUntil { fx.state.value.searchHits.isNotEmpty() }
            assertEquals(listOf("t1"), fx.state.value.searchHits.map { it.id })
        } finally {
            server.stop(0)
        }
    }

    private data class Fixture(
        val host: SessionHost,
        val state: MutableStateFlow<TonaUiState>,
        val store: SessionStore,
        val syncEngine: SyncEngine,
    )

    private fun buildFixture(): Fixture {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val uiPrefs = app.getSharedPreferences("todo_prune_${System.nanoTime()}", Context.MODE_PRIVATE)
        val store = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = false)
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("todo_prune_ws_${System.nanoTime()}"))
        val connectivity = StaticConnectivityObserver(initialOnline = true)
        val syncEngine = SyncEngine(wsStore, connectivity)
        val state = MutableStateFlow(TonaUiState(isInitializing = false, showOnboarding = true, syncStatus = syncEngine.status.value))
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        scopes += scope
        val host = SessionHost(
            scope = scope,
            state = state,
            streamingText = MutableStateFlow(""),
            docPreview = MutableStateFlow(null),
            stringProvider = { app.getString(it) },
            pairedBannerOf = { name, hostLabel -> app.getString(R.string.paired_banner, name, hostLabel) },
        )
        return Fixture(host, state, store, syncEngine)
    }

    private fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Timed out waiting for todo search pruning condition")
            Thread.sleep(10L)
        }
    }
}
