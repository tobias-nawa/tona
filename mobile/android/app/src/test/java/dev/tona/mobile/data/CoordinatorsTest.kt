// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.app.Application
import android.content.Context
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.R
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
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
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class CoordinatorsTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private val scopes = mutableListOf<CoroutineScope>()

    @After
    fun tearDown() = runBlocking {
        scopes.forEach { it.coroutineContext[Job]?.cancelAndJoin() }
        scopes.clear()
    }

    @Test
    fun navigationCoordinatorUpdatesSelectionTabsAndBanners() {
        val fx = buildFixture()
        val nav = NavigationCoordinator(fx.host, fx.syncEngine)
        fx.host.docPreview.value = DocumentPreviewData("doc-1", 1, byteArrayOf(1, 2))

        nav.openTodo("t1")
        assertEquals("t1", fx.state.value.activeTodoId)

        nav.openDocument("doc-2")
        assertEquals(MainTab.DOCS, fx.state.value.activeTab)
        assertEquals("doc-2", fx.state.value.activeDocId)
        assertNull(fx.state.value.activeTodoId)
        assertNull(fx.host.docPreview.value)

        fx.state.value = fx.state.value.copy(
            notes = listOf(NoteItem(id = "n1", path = "n1", title = "Note 1", updated = CachedNote.LABEL_RECENT, versions = emptyList())),
        )
        nav.openNote("n1")
        assertEquals(MainTab.NOTES, fx.state.value.activeTab)
        assertEquals("n1", fx.state.value.activeNoteId)
        assertNull(fx.state.value.activeDocId)

        nav.setCanvasOpen(true)
        assertTrue(fx.state.value.canvasOpen)

        nav.selectTab(MainTab.SETTINGS)
        assertEquals(MainTab.SETTINGS, fx.state.value.activeTab)
        assertNull(fx.state.value.activeNoteId)
        assertFalse(fx.state.value.canvasOpen)

        nav.showBanner("Synced")
        assertEquals("Synced", fx.state.value.statusBanner)
        nav.clearBanner()
        assertNull(fx.state.value.statusBanner)
        assertNull(fx.state.value.errorMessage)
    }

    @Test
    fun authCoordinatorHandlesDiscoveryBiometricsPreferencesAndSignOut() {
        val fx = buildFixture()
        val discovered = listOf(DiscoveredServer(name = "Studio", host = "192.168.1.5", port = 8667, transport = "LAN"))
        val appliedLangs = mutableListOf<AppLanguage>()
        val auth = AuthCoordinator(
            host = fx.host,
            store = fx.store,
            syncEngine = fx.syncEngine,
            enableNsdDiscovery = true,
            discoverServers = { MutableStateFlow(discovered) },
            applyLocale = { appliedLangs += it },
        )

        auth.startDiscovery()
        waitUntil { fx.state.value.discoveredServers == discovered }
        assertTrue(auth.isDiscoveryActive())

        auth.setLanguage(AppLanguage.DE)
        auth.setThemeMode(AppThemeMode.DARK)
        assertEquals(AppLanguage.DE, fx.state.value.language)
        assertEquals(AppThemeMode.DARK, fx.state.value.themeMode)
        assertEquals(listOf(AppLanguage.DE), appliedLangs)

        auth.enterOfflineDemo()
        waitUntil { !fx.state.value.showOnboarding && fx.state.value.todos.isNotEmpty() }
        assertFalse(auth.isDiscoveryActive())
        assertTrue(fx.state.value.offlineDemo)

        auth.setBiometricEnabled(true)
        auth.lockIfBiometricEnabled()
        assertTrue(fx.state.value.isLocked)
        auth.setBiometricError("Cancelled")
        assertEquals("Cancelled", fx.state.value.biometricError)
        auth.unlockBiometric()
        assertFalse(fx.state.value.isLocked)
        assertNull(fx.state.value.biometricError)

        auth.pairWithUrl("://bad url") {}
        assertNotNull(fx.state.value.errorMessage)

        val started = AtomicBoolean(false)
        val cancelled = AtomicBoolean(false)
        val latch = CompletableDeferred<Unit>()
        fx.host.launchSession {
            started.set(true)
            try {
                latch.await()
            } finally {
                cancelled.set(true)
            }
        }
        waitUntil { started.get() }
        auth.signOut(revokeAll = false)
        waitUntil { fx.state.value.showOnboarding && cancelled.get() && auth.isDiscoveryActive() }
        assertTrue(fx.state.value.todos.isEmpty())
        auth.stopDiscovery()
        assertFalse(auth.isDiscoveryActive())
    }

    @Test
    fun syncCoordinatorObservesStatusOfflineOverrideAndCachedSnapshot() {
        val fx = buildFixture()
        val sync = SyncCoordinator(fx.host, fx.connectivity, fx.syncEngine)
        sync.observe()

        val auth = AuthCoordinator(
            host = fx.host,
            store = fx.store,
            syncEngine = fx.syncEngine,
            enableNsdDiscovery = false,
            discoverServers = { flowOf(emptyList()) },
        )
        auth.enterOfflineDemo()
        waitUntil { fx.syncEngine.snapshot.value.todos.isNotEmpty() }

        sync.setOfflineOverride(true)
        waitUntil { !fx.state.value.syncStatus.isOnline }
        assertFalse(fx.state.value.syncStatus.isOnline)

        sync.setOfflineOverride(false)
        waitUntil { fx.state.value.syncStatus.isOnline }
        assertTrue(fx.state.value.syncStatus.isOnline)

        fx.state.value = fx.state.value.copy(todos = emptyList(), notes = emptyList(), activeChatId = null)
        sync.applyCachedSnapshot()
        assertTrue(fx.state.value.todos.isNotEmpty())
        assertTrue(fx.state.value.notes.isNotEmpty())
        assertNotNull(fx.state.value.activeChatId)
    }

    @Test
    fun workspaceCoordinatorHandlesTodosSearchChatAndOfflineUpload() {
        val fx = buildFixture()
        val syncCalls = AtomicInteger(0)
        val workspace = WorkspaceCoordinator(
            host = fx.host,
            syncEngine = fx.syncEngine,
            onSyncNow = { syncCalls.incrementAndGet() },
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
        waitUntil { fx.syncEngine.snapshot.value.todos.isNotEmpty() }

        workspace.addTodo("Review coordinator tests")
        waitUntil { fx.state.value.todos.any { it.title == "Review coordinator tests" } }
        assertTrue(syncCalls.get() >= 1)

        val added = fx.state.value.todos.first { it.title == "Review coordinator tests" }
        fx.state.value = fx.state.value.copy(activeTodoId = added.id)
        workspace.deleteTodo(added.id)
        waitUntil { fx.state.value.todos.none { it.id == added.id } }
        assertNull(fx.state.value.activeTodoId)

        var navigatedToChat = false
        workspace.askAboutContext("Todo", "Summarize") { navigatedToChat = true }
        assertTrue(navigatedToChat)
        assertTrue(fx.state.value.activeChat?.messages?.any { it.text.contains("[Todo] Summarize") } == true)

        workspace.updateSearchQuery(fx.state.value.notes.first().title.take(4))
        assertTrue(fx.state.value.searchHits.isNotEmpty())
        workspace.updateSearchQuery("   ")
        assertTrue(fx.state.value.searchHits.isEmpty())

        fx.syncEngine.setOfflineOverride(true)
        workspace.uploadCapturedDocument("scan.jpg", byteArrayOf(9, 8, 7))
        waitUntil { fx.state.value.pendingUploads.isNotEmpty() }
        assertEquals(MainTab.DOCS, fx.state.value.activeTab)
    }

    private data class Fixture(
        val host: SessionHost,
        val state: MutableStateFlow<TonaUiState>,
        val store: SessionStore,
        val connectivity: StaticConnectivityObserver,
        val syncEngine: SyncEngine,
    )

    private fun buildFixture(): Fixture {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val uiPrefs = app.getSharedPreferences("coord_test_${System.nanoTime()}", Context.MODE_PRIVATE)
        val store = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = false)
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("coord_ws_${System.nanoTime()}"))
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
        return Fixture(host, state, store, connectivity, syncEngine)
    }

    private fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Timed out waiting for coordinator condition")
            Thread.sleep(10L)
        }
    }
}
