// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.app.Application
import android.content.Context
import androidx.compose.material3.windowsizeclass.WindowWidthSizeClass
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextReplacement
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.MainTab
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.testutil.runOffMain
import dev.tona.mobile.ui.theme.TonaAppTheme
import dev.tona.mobile.ui.todos.TodoDetailScreen
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1054RevocationIsolationUiTest {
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
    fun todoDetailOnDisposeAfterAuthRevocationDoesNotPersistTodoOrOutbox() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val prefs = app.getSharedPreferences("audit1054_todo_revoke_${System.nanoTime()}", Context.MODE_PRIVATE)
        val sessionStore = SessionStore(securePrefs = null, uiPrefs = prefs, keystoreUnavailable = false)
        val wsDir = tempFolder.newFolder("audit1054_todo_revoke_ws")
        val wsStore = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
        val engine = SyncEngine(wsStore, StaticConnectivityObserver(false), ioDispatcher = Dispatchers.Unconfined)
        val todo = TodoItem(
            id = "revoked-todo-ui-1",
            title = "Secret todo",
            done = false,
            due = "",
            bucket = "today",
            listName = "General",
        )
        runOffMain {
            engine.seedWorkspace(listOf(todo), emptyList(), emptyList(), emptyList())
        }
        val vm = TonaAppViewModel(
            application = app,
            store = sessionStore,
            connectivity = StaticConnectivityObserver(false),
            syncEngine = engine,
            enableNsdDiscovery = false,
        )
        createdViewModels += vm
        vm.enterPairedWorkspaceForTest("Studio", noopTransport())
        waitForCondition { !vm.state.value.showOnboarding && vm.state.value.todos.isNotEmpty() }
        val activeItem = vm.state.value.todos.first()

        val showDetail = mutableStateOf(true)
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                if (showDetail.value) {
                    TodoDetailScreen(
                        item = activeItem,
                        showBack = false,
                        hostOnlyDisabled = true,
                        viewModel = vm,
                        onJumpSource = { _, _ -> },
                    )
                }
            }
        }
        composeRule.waitForIdle()

        // Edit the title without committing yet.
        composeRule.onNodeWithText(activeItem.title).performTextReplacement("Edited sensitive title")
        composeRule.waitForIdle()

        // Revocation fires: clears workspace on disk and sets authRevoked + showOnboarding,
        // then tears down TodoDetailScreen triggering onDispose.
        runOffMain {
            sessionStore.notifyAuthRevoked()
            engine.clearLocalWorkspace()
        }
        waitForCondition { vm.state.value.showOnboarding && vm.state.value.authRevoked }

        composeRule.runOnUiThread { showDetail.value = false }
        composeRule.waitForIdle()
        ShadowLooper.idleMainLooper()

        runOffMain { engine.flushPendingWrites() }
        assertTrue("Revoked todo must not be re-inserted into memory snapshot", engine.snapshot.value.todos.isEmpty())
        assertTrue("Revoked todo must not emit TODO_PATCH into outbox", engine.snapshot.value.outbox.isEmpty())
        val reloaded = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L).load()
        assertTrue("Revoked todo must not be persisted to disk", reloaded.todos.isEmpty())
        assertTrue("Revoked outbox must stay empty on disk", reloaded.outbox.isEmpty())
    }

    @Test
    fun authRevocationDismissesDocumentScannerAndVoiceSheetOverlays() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val prefs = app.getSharedPreferences("audit1054_overlays_${System.nanoTime()}", Context.MODE_PRIVATE)
        val sessionStore = SessionStore(securePrefs = null, uiPrefs = prefs, keystoreUnavailable = false)
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("audit1054_overlays_ws"), coalesceDelayMs = 0L)
        val connectivity = StaticConnectivityObserver(true)
        val engine = SyncEngine(wsStore, connectivity, ioDispatcher = Dispatchers.Unconfined)
        val vm = TonaAppViewModel(
            application = app,
            store = sessionStore,
            connectivity = connectivity,
            syncEngine = engine,
            enableNsdDiscovery = false,
        )
        createdViewModels += vm
        vm.enterPairedWorkspaceForTest("Studio", noopTransport())
        waitForCondition { !vm.state.value.showOnboarding }

        composeRule.setContent {
            TonaAppRoot(
                viewModel = vm,
                widthSizeClass = WindowWidthSizeClass.Compact,
                onRequestBiometricUnlock = vm::unlockBiometric,
            )
        }
        composeRule.waitForIdle()

        // Open DocumentScannerScreen from Docs tab.
        composeRule.onNodeWithTag(TestTags.navTab(MainTab.DOCS)).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.DOC_SCAN_FAB).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.SCANNER_GRANT_PERMISSION).assertIsDisplayed()

        // Auth revocation must dismiss scanner and display onboarding instead.
        sessionStore.notifyAuthRevoked()
        waitForCondition { vm.state.value.showOnboarding && vm.state.value.authRevoked }
        composeRule.waitForIdle()
        composeRule.onAllNodesWithTag(TestTags.SCANNER_GRANT_PERMISSION).assertCountEquals(0)
        composeRule.onNodeWithTag(TestTags.ONBOARDING_DEMO_BUTTON).assertIsDisplayed()

        // Re-enter paired mode and open VoiceDictationSheet from Chat tab.
        vm.enterPairedWorkspaceForTest("Studio", noopTransport())
        waitForCondition { !vm.state.value.showOnboarding }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.CHAT_VOICE_BUTTON).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.VOICE_SEND_BUTTON).assertExists()

        // Auth revocation must dismiss VoiceDictationSheet too.
        sessionStore.notifyAuthRevoked()
        waitForCondition { vm.state.value.showOnboarding && vm.state.value.authRevoked }
        composeRule.waitForIdle()
        composeRule.onAllNodesWithTag(TestTags.VOICE_SEND_BUTTON).assertCountEquals(0)
        composeRule.onNodeWithTag(TestTags.ONBOARDING_DEMO_BUTTON).assertIsDisplayed()
    }

    private fun noopTransport(): SyncTransport = object : SyncTransport {
        override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
            SyncPushResponse(results = emptyList())
        override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = SyncDeltaResponse(cursor = since)
        override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            ShadowLooper.idleMainLooper()
            if (System.nanoTime() > deadline) {
                error("Timed out waiting for condition")
            }
            Thread.sleep(10L)
        }
    }
}
