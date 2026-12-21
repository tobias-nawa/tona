// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.app.Application
import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.lifecycle.ViewModelProvider
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.MainActivity
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.SearchHitItem
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.AndroidConnectivityObserver
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.ui.notes.NotesScreen
import dev.tona.mobile.ui.settings.SettingsScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.CompletableDeferred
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
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import org.robolectric.shadows.ShadowNetworkCapabilities
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit844Wave3UiTest {
    @get:Rule
    val composeRule = createComposeRule()

    @get:Rule
    val tempFolder = TemporaryFolder()

    private val createdViewModels = mutableListOf<TonaAppViewModel>()
    private val scopes = mutableListOf<CoroutineScope>()

    @After
    fun tearDown(): Unit = runBlocking {
        val jobs = createdViewModels.mapNotNull { it.cancelForTest() }
        createdViewModels.clear()
        scopes.forEach { it.coroutineContext[Job]?.cancelAndJoin() }
        scopes.clear()
        val deadline = System.nanoTime() + 2_000L * 1_000_000L
        while (jobs.any { !it.isCompleted } && System.nanoTime() < deadline) {
            ShadowLooper.idleMainLooper()
            Thread.sleep(5L)
        }
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    @Test
    @Config(qualifiers = "w390dp-h844dp-xhdpi")
    fun notesScreenSearchResultsSurviveDuplicateAndEmptyHitIds() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val vm = buildViewModel(app, StaticConnectivityObserver(true), OfflineWorkspaceStore(tempFolder.newFolder("search_ws")))
        val uiState = TonaUiState(
            isInitializing = false,
            showOnboarding = false,
            searchQuery = "invoice",
            searchHits = listOf(
                SearchHitItem(kind = "document", id = "doc-42", title = "Invoice p1", subtitle = "First match"),
                SearchHitItem(kind = "document", id = "doc-42", title = "Invoice p2", subtitle = "Second match"),
                SearchHitItem(kind = "note", id = "", title = "Empty ID hit 1", subtitle = "Fallback A"),
                SearchHitItem(kind = "note", id = "", title = "Empty ID hit 2", subtitle = "Fallback B"),
            ),
        )

        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                NotesScreen(state = uiState, viewModel = vm)
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Invoice p1").assertIsDisplayed()
        composeRule.onNodeWithText("Invoice p2").assertIsDisplayed()
        composeRule.onNodeWithText("Empty ID hit 1").assertIsDisplayed()
        composeRule.onNodeWithText("Empty ID hit 2").assertIsDisplayed()
    }

    @Test
    fun settingsOfflineToggleRestoresOsConnectivityDetectionAndTriggersSync() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val cm = app.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val shadowCm = shadowOf(cm)
        val active = cm.activeNetwork!!
        val internetCaps = ShadowNetworkCapabilities.newInstance()
        shadowOf(internetCaps).addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        shadowCm.setNetworkCapabilities(active, internetCaps)

        val observer = AndroidConnectivityObserver(cm = cm, registerCallback = false)
        val syncCalls = AtomicInteger(0)
        val transport = object : SyncTransport {
            override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                syncCalls.incrementAndGet()
                return SyncPushResponse(results = ops.map { SyncPushOpResult(it.opId, "applied") })
            }

            override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                SyncDeltaResponse(cursor = 2L)

            override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
        }
        val vm = buildViewModel(app, observer, OfflineWorkspaceStore(tempFolder.newFolder("offline_toggle_ws")))
        vm.enterPairedWorkspaceForTest("Studio", transport)
        waitForCondition { !vm.state.value.showOnboarding && vm.state.value.syncStatus.isOnline }

        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                val state by vm.state.collectAsState()
                SettingsScreen(state = state, viewModel = vm)
            }
        }
        composeRule.waitForIdle()

        // Toggle Offline mode ON -> forced offline.
        composeRule.onNodeWithTag(TestTags.SETTINGS_OFFLINE_TOGGLE).performClick()
        waitForCondition { !vm.state.value.syncStatus.isOnline }
        composeRule.waitForIdle()
        assertFalse(observer.isOnline.value)

        // Queue a change offline, then toggle Offline mode OFF -> restores OS tracking and triggers sync.
        vm.addTodo("Flush when back online")
        waitForCondition { vm.state.value.syncStatus.pendingCount >= 1 }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.SETTINGS_OFFLINE_TOGGLE).performClick()
        waitForCondition { vm.state.value.syncStatus.isOnline && syncCalls.get() >= 1 }
        assertTrue(observer.isOnline.value)

        // Simulate OS connectivity loss -> observer MUST transition offline (not stuck forced online).
        shadowCm.setNetworkCapabilities(active, null)
        observer.callback.onLost(active)
        waitForCondition { !vm.state.value.syncStatus.isOnline }
        assertFalse("OS connectivity loss must take effect after turning Offline mode OFF", observer.isOnline.value)
    }

    @Test
    fun enterOfflineDemoCancelsInFlightJobsAndDetachesLiveTransport(): Unit = runBlocking {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val uiPrefs = app.getSharedPreferences("demo_detach_${System.nanoTime()}", Context.MODE_PRIVATE)
        val store = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = false)
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("demo_detach_ws"))
        val connectivity = StaticConnectivityObserver(initialOnline = true)
        val syncEngine = SyncEngine(wsStore, connectivity)
        val state = MutableStateFlow(TonaUiState(isInitializing = false, showOnboarding = false, syncStatus = syncEngine.status.value))
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        scopes += scope
        val host = SessionHost(
            scope = scope,
            state = state,
            streamingText = MutableStateFlow(""),
            docPreview = MutableStateFlow(null),
            stringProvider = { app.getString(it) },
            pairedBannerOf = { n, h -> "$n $h" },
        )
        val liveCalls = AtomicInteger(0)
        val liveTransport = object : SyncTransport {
            override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                liveCalls.incrementAndGet()
                return SyncPushResponse(emptyList())
            }

            override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse {
                liveCalls.incrementAndGet()
                return SyncDeltaResponse(cursor = 1L)
            }

            override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
        }
        syncEngine.attachTransport(liveTransport)

        val started = AtomicBoolean(false)
        val cancelled = AtomicBoolean(false)
        val gate = CompletableDeferred<Unit>()
        host.launchSession {
            started.set(true)
            try {
                gate.await()
            } finally {
                cancelled.set(true)
            }
        }
        waitForCondition { started.get() }

        val auth = AuthCoordinator(
            host = host,
            store = store,
            syncEngine = syncEngine,
            enableNsdDiscovery = false,
            discoverServers = { flowOf(emptyList()) },
        )
        auth.enterOfflineDemo()
        waitForCondition { cancelled.get() && state.value.offlineDemo && syncEngine.snapshot.value.todos.isNotEmpty() }

        // Live transport must be detached so syncNow() never contacts the old server.
        syncEngine.syncNow()
        assertEquals(0, liveCalls.get())
    }

    @Test
    fun viewModelAndMainActivityOnStopFlushCoalescedStoreWrites(): Unit = runBlocking {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val coalescedStore = OfflineWorkspaceStore(tempFolder.newFolder("coalesce_vm_ws"), coalesceDelayMs = 60_000L)
        val vm = buildViewModel(app, StaticConnectivityObserver(true), coalescedStore)
        // Without a session the view model's bootstrap clears the store, which drops a pending coalesced write
        // without flushing it. Seed only after the bootstrap has finished.
        waitForCondition { !vm.state.value.isInitializing }
        vm.syncEngine.mergeRemoteRefresh(emptyList(), emptyList(), emptyList(), emptyList())
        vm.syncEngine.seedWorkspace(
            todos = emptyList(),
            notes = emptyList(),
            documents = listOf(DocumentItem("d1", "Doc", "doc.pdf", "Inbox", "2026-04-01", "1 pp", 1, "", emptyList())),
            chats = emptyList(),
        )
        assertEquals("Coalesced write should still be pending before flush", 0, coalescedStore.diskWriteCount())

        vm.flushPendingWrites()
        waitForCondition { coalescedStore.diskWriteCount() >= 1 }
        assertTrue(coalescedStore.diskWriteCount() >= 1)

        // Verify MainActivity.onStop() flushes the graph store before process suspension.
        val controller = Robolectric.buildActivity(MainActivity::class.java).setup()
        val activityVm = ViewModelProvider(controller.get())[TonaAppViewModel::class.java]
        waitForCondition { !activityVm.state.value.isInitializing }
        val graphStore = TonaAppGraph.get(app).offlineStore
        val before = graphStore.diskWriteCount()
        graphStore.scheduleSave(graphStore.load().copy(syncCursor = 77L))
        controller.pause().stop()
        waitForCondition { graphStore.diskWriteCount() > before }
        assertEquals(77L, graphStore.load().syncCursor)
        controller.destroy()
    }

    private fun buildViewModel(
        app: Application,
        connectivity: dev.tona.mobile.sync.ConnectivityObserver,
        wsStore: OfflineWorkspaceStore,
    ): TonaAppViewModel {
        val uiPrefs = app.getSharedPreferences("wave3_ui_${System.nanoTime()}", Context.MODE_PRIVATE)
        val sessionStore = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = false)
        val engine = SyncEngine(wsStore, connectivity)
        return TonaAppViewModel(
            application = app,
            store = sessionStore,
            connectivity = connectivity,
            syncEngine = engine,
            enableNsdDiscovery = false,
            ownsConnectivity = false,
        ).also { createdViewModels += it }
    }

    private fun waitForCondition(timeoutMillis: Long = 30_000L, condition: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMillis * 1_000_000L
        while (!condition()) {
            if (System.nanoTime() > deadline) {
                error("Condition not satisfied within $timeoutMillis ms")
            }
            ShadowLooper.idleMainLooper()
            Thread.sleep(10L)
        }
        ShadowLooper.idleMainLooper()
    }
}
