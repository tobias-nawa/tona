// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import android.content.res.Configuration
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoViewFilter
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.WorkspaceSnapshot
import dev.tona.mobile.ui.theme.TonaAppTheme
import dev.tona.mobile.ui.todos.TodoDetailScreen
import dev.tona.mobile.ui.todos.displayTodoListName
import dev.tona.mobile.ui.todos.groupTodos
import dev.tona.mobile.ui.todos.todoListMenuOptions
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.util.Collections
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit977HardeningTest {
    @get:Rule
    val composeRule = createComposeRule()

    @get:Rule
    val tempFolder = TemporaryFolder()

    private val createdViewModels = mutableListOf<TonaAppViewModel>()

    @After
    fun tearDown(): Unit = runBlocking {
        val jobs = createdViewModels.mapNotNull { it.cancelForTest() }
        createdViewModels.clear()
        val deadline = System.nanoTime() + 2_000L * 1_000_000L
        while (jobs.any { !it.isCompleted } && System.nanoTime() < deadline) {
            ShadowLooper.idleMainLooper()
            Thread.sleep(5L)
        }
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    @Test
    fun inFlightNoteSaveIsNotCoalescedAndQueuedEditRebasesOnServerRev() = runBlocking {
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("inflight_note"), coalesceDelayMs = 0L)
        wsStore.save(WorkspaceSnapshot(syncCursor = 5L, syncEpoch = "ep-977"))
        val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
        val note = NoteItem(
            id = "notes/plan.md",
            path = "notes/plan.md",
            title = "Plan",
            updated = "2026-12-12",
            rev = "r5",
            syncRev = 5L,
            versions = listOf(NoteVersion(id = "current", label = "Current", body = "v1", loaded = true)),
        )
        engine.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())
        engine.saveNote(note, "v2", versionIndex = 0)
        val op1 = engine.snapshot.value.outbox.single()
        assertEquals(5L, op1.baseRev)

        val firstPushStarted = CompletableDeferred<Unit>()
        val releaseFirstPush = CompletableDeferred<Unit>()
        val pushedBatches = Collections.synchronizedList(mutableListOf<List<SyncOperation>>())
        val revCounter = AtomicLong(6L)
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                    pushedBatches.add(ops)
                    if (pushedBatches.size == 1) {
                        firstPushStarted.complete(Unit)
                        releaseFirstPush.await()
                    }
                    val results = ops.map { op ->
                        SyncPushOpResult(opId = op.opId, status = "applied", rev = revCounter.getAndIncrement())
                    }
                    return SyncPushResponse(results = results, serverCursor = revCounter.get())
                }

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                    SyncDeltaResponse(cursor = maxOf(since, revCounter.get()), epoch = "ep-977")

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem =
                    throw UnsupportedOperationException()
            },
        )

        val syncDeferred = async(Dispatchers.IO) { engine.syncNow() }
        firstPushStarted.await()

        // Two saves while op1 is in-flight: op1 stays untouched, newer edits coalesce after it.
        engine.saveNote(note, "v3", versionIndex = 0)
        engine.saveNote(note, "v4", versionIndex = 0)
        val midOutbox = engine.snapshot.value.outbox
        assertEquals("In-flight op1 and queued op2 must stay separate", 2, midOutbox.size)
        assertEquals(op1.opId, midOutbox[0].opId)
        assertEquals("v2", midOutbox[0].payload["text"]?.jsonPrimitive?.contentOrNull)
        assertNotEquals(op1.opId, midOutbox[1].opId)
        assertEquals("v4", midOutbox[1].payload["text"]?.jsonPrimitive?.contentOrNull)

        releaseFirstPush.complete(Unit)
        syncDeferred.await()

        assertEquals(2, pushedBatches.size)
        assertEquals(listOf(op1.opId), pushedBatches[0].map { it.opId })
        assertEquals(5L, pushedBatches[0].single().baseRev)
        val secondOp = pushedBatches[1].single()
        assertEquals(midOutbox[1].opId, secondOp.opId)
        assertEquals("Follow-up note.save must rebase onto server rev 6", 6L, secondOp.baseRev)
        assertNull("Stale content_rev must be stripped after rebase", secondOp.payload["content_rev"])
        assertEquals("v4", secondOp.payload["text"]?.jsonPrimitive?.contentOrNull)
        assertTrue(engine.snapshot.value.outbox.isEmpty())
        assertEquals(7L, engine.visibleNotes().single().syncRev)
    }

    @Test
    fun shareRevocationWipesMainAppViewModelStateAndCredentials() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val uiPrefs = app.getSharedPreferences("audit977_revoke_${System.nanoTime()}", Context.MODE_PRIVATE)
        val sessionStore = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = true)
        val session = StoredSession("Studio", "http://127.0.0.1:8667", "tona_app_8667=tok", "LAN", "dev-tok", "dev-1")
        sessionStore.saveSession(session)

        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("share_revoke_vm"), coalesceDelayMs = 0L)
        val syncEngine = SyncEngine(wsStore, StaticConnectivityObserver(false))
        syncEngine.seedWorkspace(
            listOf(TodoItem(id = "t-secret", title = "Confidential task", done = false, due = "", bucket = "today", listName = "General")),
            listOf(NoteItem(id = "n-secret", path = "Secret", title = "Secret", updated = "now", versions = listOf(NoteVersion("current", "Current", "body", true)))),
            emptyList(),
            emptyList(),
        )

        val vm = TonaAppViewModel(
            application = app,
            store = sessionStore,
            connectivity = StaticConnectivityObserver(false),
            syncEngine = syncEngine,
            enableNsdDiscovery = false,
            ownsConnectivity = false,
        ).also { createdViewModels.add(it) }
        waitForCondition { !vm.state.value.isInitializing && !vm.state.value.showOnboarding && vm.state.value.todos.isNotEmpty() }
        assertFalse(vm.state.value.showOnboarding)
        assertFalse(vm.state.value.authRevoked)
        assertEquals(1, vm.state.value.todos.size)

        // Simulate ShareReceiverActivity wiping credentials & workspace on 401/403.
        ShareBatchUploader.wipeSessionAndWorkspace(sessionStore, syncEngine)
        waitForCondition { vm.state.value.authRevoked && vm.state.value.showOnboarding }

        assertTrue("Main app must mark authRevoked when share receiver revokes", vm.state.value.authRevoked)
        assertTrue("Main app must return to onboarding on share revocation", vm.state.value.showOnboarding)
        assertTrue("Main app UI todos must be wiped immediately", vm.state.value.todos.isEmpty())
        assertTrue("Main app UI notes must be wiped immediately", vm.state.value.notes.isEmpty())
        assertNull(sessionStore.loadSession())
        assertTrue(syncEngine.visibleTodos().isEmpty())
    }

    @Test
    @Config(qualifiers = "de")
    fun germanLocaleStoresCanonicalGeneralListNameAndLocalizesDisplay() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val deConfig = Configuration(app.resources.configuration).apply { setLocale(Locale.GERMAN) }
        val deCtx = app.createConfigurationContext(deConfig)
        val localizedGeneral = deCtx.getString(R.string.todo_list_general)
        assertEquals("Allgemein", localizedGeneral)

        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("de_todo_list"), coalesceDelayMs = 0L)
        val uiPrefs = app.getSharedPreferences("audit977_de_${System.nanoTime()}", Context.MODE_PRIVATE)
        val syncEngine = SyncEngine(wsStore, StaticConnectivityObserver(false))
        val vm = TonaAppViewModel(
            application = app,
            store = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = false),
            connectivity = StaticConnectivityObserver(false),
            syncEngine = syncEngine,
            enableNsdDiscovery = false,
            ownsConnectivity = false,
        ).also { createdViewModels.add(it) }
        vm.enterOfflineDemo()
        waitForCondition { !vm.state.value.showOnboarding && vm.syncEngine.visibleTodos().isNotEmpty() }

        vm.addTodo("Tax receipt check")
        waitForCondition { vm.syncEngine.visibleTodos().any { it.title == "Tax receipt check" } }
        waitForCondition { vm.state.value.todos.any { it.title == "Tax receipt check" } }
        val added = vm.state.value.todos.first { it.title == "Tax receipt check" }
        assertEquals("Wire/store list_name must stay canonical General", WorkspaceCoordinator.CANONICAL_DEFAULT_LIST, added.listName)
        val outboxOp = syncEngine.snapshot.value.outbox.first { it.entityId == added.id }
        assertEquals(WorkspaceCoordinator.CANONICAL_DEFAULT_LIST, outboxOp.payload["list_name"]?.jsonPrimitive?.contentOrNull)

        assertEquals(localizedGeneral, displayTodoListName("General", localizedGeneral))
        assertEquals(localizedGeneral, displayTodoListName("", localizedGeneral))
        assertEquals("Finance", displayTodoListName("Finance", localizedGeneral))
        val grouped = groupTodos(listOf(added), TodoViewFilter.LISTS, "Heute", "Demnaechst", localizedGeneral)
        assertEquals(listOf(localizedGeneral), grouped.map { it.first })

        val menuOptions = todoListMenuOptions(listOf("Work"), "Work", localizedGeneral)
        assertEquals(listOf(localizedGeneral to "General", "Work" to "Work"), menuOptions)

        composeRule.setContent {
            val state by vm.state.collectAsState()
            val live = state.todos.firstOrNull { it.id == added.id } ?: added
            TonaAppTheme(themeMode = AppThemeMode.LIGHT, language = AppLanguage.DE) {
                TodoDetailScreen(
                    item = live,
                    availableLists = listOf("Work"),
                    showBack = false,
                    hostOnlyDisabled = true,
                    viewModel = vm,
                    onJumpSource = { _, _ -> },
                )
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText(localizedGeneral).assertIsDisplayed()
        val chosenCanonical = menuOptions.first { it.first == localizedGeneral }.second
        assertEquals("Selecting localized Allgemein must map to canonical General", "General", chosenCanonical)
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Condition not satisfied within $timeoutMs ms")
            ShadowLooper.idleMainLooper()
            Thread.sleep(10L)
        }
        ShadowLooper.idleMainLooper()
    }
}
