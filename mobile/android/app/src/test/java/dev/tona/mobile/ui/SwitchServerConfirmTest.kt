// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.app.Application
import android.content.Context
import androidx.compose.material3.windowsizeclass.WindowWidthSizeClass
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.R
import dev.tona.mobile.ShareUploadCallbacks
import dev.tona.mobile.ShareUploadScreen
import dev.tona.mobile.ShareUploadState
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.ServerProfile
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.testutil.runOffMain
import dev.tona.mobile.ui.settings.SettingsScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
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
class SwitchServerConfirmTest {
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

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private fun testPrefs(name: String) = app().getSharedPreferences(name, Context.MODE_PRIVATE).apply {
        edit().clear().commit()
    }

    private fun createViewModel(tag: String): TonaAppViewModel {
        val store = SessionStore(
            null,
            testPrefs("${tag}_${System.nanoTime()}"),
            keystoreUnavailable = true,
            ioDispatcher = Dispatchers.Unconfined,
        )
        val connectivity = StaticConnectivityObserver(true)
        val engine = SyncEngine(
            OfflineWorkspaceStore(tempFolder.newFolder("ws_$tag"), 0L),
            connectivity,
            ioDispatcher = Dispatchers.Unconfined,
        )
        return TonaAppViewModel(app(), store, connectivity, engine, enableNsdDiscovery = false).also {
            createdViewModels += it
        }
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Condition not satisfied within $timeoutMs ms")
            ShadowLooper.idleMainLooper()
            Thread.sleep(10L)
        }
    }

    private fun noopTransport() = object : SyncTransport {
        override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse = SyncPushResponse(emptyList())
        override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = SyncDeltaResponse(cursor = since)
        override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
    }

    @Test
    fun switchServerAsksBeforeDiscardingPendingWorkAndProceedsOnConfirm() {
        val vm = createViewModel("switch_confirm")
        vm.enterPairedWorkspaceForTest("Home", noopTransport())
        waitForCondition { !vm.state.value.showOnboarding && vm.syncEngine.visibleTodos().isNotEmpty() }
        vm.setOfflineOverride(true)
        runOffMain { vm.syncEngine.upsertTodo("Pending task", "today", "Today", "General") }
        waitForCondition { vm.state.value.syncStatus.totalPending > 0 }
        composeRule.setContent {
            val state by vm.state.collectAsState()
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) { SettingsScreen(state = state, viewModel = vm) }
        }
        composeRule.waitForIdle()

        composeRule.onNodeWithTag(TestTags.SETTINGS_SWITCH_SERVER).performScrollTo().performClick()
        val msg = app().getString(R.string.switch_server_pending_message, vm.state.value.syncStatus.totalPending)
        composeRule.onNodeWithText(msg).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.SETTINGS_SWITCH_SERVER_CANCEL).performClick()
        assertFalse("cancel keeps the session", vm.state.value.showOnboarding)

        composeRule.onNodeWithTag(TestTags.SETTINGS_SWITCH_SERVER).performScrollTo().performClick()
        composeRule.onNodeWithTag(TestTags.SETTINGS_SWITCH_SERVER_CONFIRM).performClick()
        waitForCondition { vm.state.value.showOnboarding }
    }

    @Test
    fun switchServerWithNothingPendingOpensOnboardingDirectly() {
        val vm = createViewModel("switch_direct")
        vm.enterPairedWorkspaceForTest("Home", noopTransport())
        waitForCondition { !vm.state.value.showOnboarding && vm.syncEngine.visibleTodos().isNotEmpty() }
        composeRule.setContent {
            val state by vm.state.collectAsState()
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) { SettingsScreen(state = state, viewModel = vm) }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.SETTINGS_SWITCH_SERVER).performScrollTo().performClick()
        waitForCondition { vm.state.value.showOnboarding }
    }

    @Test
    fun oversizedNoteIsRefusedBeforeQueueing() {
        val vm = createViewModel("note_limit")
        vm.enterPairedWorkspaceForTest("Home", noopTransport())
        waitForCondition { vm.state.value.notes.isNotEmpty() }
        val note = vm.state.value.notes.first()
        vm.saveNoteBody(note.id, 0, "x".repeat(SyncMutations.MAX_NOTE_BYTES + 1))
        assertEquals(app().getString(R.string.note_too_large), vm.state.value.errorMessage)
        assertTrue(vm.syncEngine.snapshot.value.outbox.none { it.kind == "note.save" })
        vm.saveNoteBody(note.id, 0, "x".repeat(SyncMutations.MAX_NOTE_BYTES))
        waitForCondition { vm.syncEngine.snapshot.value.outbox.any { it.kind == "note.save" } }
    }
}
