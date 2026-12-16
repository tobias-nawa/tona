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
class Audit1211UiHardeningTest {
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
    fun settingsSignOutAndSignOutAllRequireConfirmationAndRespectBusyState() {
        val vm = createViewModel("settings_confirm")
        vm.enterPairedWorkspaceForTest("Home", noopTransport())
        waitForCondition { !vm.state.value.showOnboarding && vm.syncEngine.visibleTodos().isNotEmpty() }
        vm.setOfflineOverride(true)
        runOffMain { vm.syncEngine.upsertTodo("Pending task", "today", "Today", "General") }
        waitForCondition { vm.state.value.syncStatus.totalPending > 0 }
        var busyOverride by mutableStateOf(false)

        composeRule.setContent {
            val state by vm.state.collectAsState()
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                SettingsScreen(state = state.copy(isBusy = busyOverride), viewModel = vm)
            }
        }
        composeRule.waitForIdle()

        composeRule.onNodeWithTag(TestTags.SETTINGS_SIGN_OUT_ALL).performScrollTo().performClick()
        composeRule.onNodeWithTag(TestTags.SETTINGS_SIGN_OUT_CONFIRM).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.SETTINGS_SIGN_OUT_CANCEL).performClick()
        assertFalse(vm.state.value.showOnboarding)

        composeRule.onNodeWithTag(TestTags.SETTINGS_SIGN_OUT).performScrollTo().performClick()
        val expectedPendingMsg = app().getString(R.string.sign_out_confirm_pending_message, vm.state.value.syncStatus.totalPending)
        composeRule.onNodeWithText(expectedPendingMsg).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.SETTINGS_SIGN_OUT_CANCEL).performClick()
        assertFalse(vm.state.value.showOnboarding)

        busyOverride = true
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.SETTINGS_SIGN_OUT).assertIsNotEnabled()
        composeRule.onNodeWithTag(TestTags.SETTINGS_SIGN_OUT_ALL).assertIsNotEnabled()

        busyOverride = false
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.SETTINGS_SIGN_OUT).performScrollTo().performClick()
        composeRule.onNodeWithTag(TestTags.SETTINGS_SIGN_OUT_CONFIRM).performClick()
        composeRule.waitForIdle()
        assertTrue(vm.state.value.showOnboarding)
    }

    @Test
    fun shareUploadScreenPrunesUploadedPrefixBeforeRetry() {
        val f1 = tempFolder.newFile("first.pdf").apply { writeBytes(byteArrayOf(1)) }
        val f2 = tempFolder.newFile("second.pdf").apply { writeBytes(byteArrayOf(2)) }
        val f3 = tempFolder.newFile("third.pdf").apply { writeBytes(byteArrayOf(3)) }
        var items by mutableStateOf(
            listOf(
                PendingShareItem("first.pdf", "application/pdf", 1024L, f1),
                PendingShareItem("second.pdf", "application/pdf", 1024L, f2),
                PendingShareItem("third.pdf", "application/pdf", 1024L, f3),
            ),
        )
        val session = StoredSession("Home", "http://192.168.1.50:8667", "tona_app_8667=ok", "LAN")
        val attemptedBatches = mutableListOf<List<String>>()
        var closed = false

        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                ShareUploadScreen(
                    state = ShareUploadState(
                        loadingItems = false,
                        items = items,
                        session = session,
                    ),
                    callbacks = ShareUploadCallbacks(
                        onUploadBatch = { _, batch, _ ->
                            attemptedBatches += batch.map { it.filename }
                            if (attemptedBatches.size == 1) {
                                ShareBatchResult.Failed(uploadedCount = 1, code = 413, message = "File too large")
                            } else {
                                ShareBatchResult.AllUploaded
                            }
                        },
                        onPruneSettled = { settled ->
                            val paths = settled.map { it.spooledFile.absolutePath }.toSet()
                            items = items.filterNot { it.spooledFile.absolutePath in paths }
                        },
                        onClose = { closed = true },
                    ),
                )
            }
        }

        val saveLabel = app().getString(R.string.save_to_tona)
        composeRule.onNodeWithText(saveLabel).performClick()
        composeRule.waitForIdle()

        assertFalse(closed)
        assertEquals(listOf("second.pdf", "third.pdf"), items.map { it.filename })

        composeRule.onNodeWithText(saveLabel).performClick()
        composeRule.waitForIdle()

        assertTrue(closed)
        assertEquals(2, attemptedBatches.size)
        assertEquals(listOf("first.pdf", "second.pdf", "third.pdf"), attemptedBatches[0])
        assertEquals(listOf("second.pdf", "third.pdf"), attemptedBatches[1])
    }

    @Test
    fun directServerSwitchClearsChatDraftInChatScreenAndAppRoot() {
        val vm = createViewModel("server_switch_draft")
        vm.enterPairedWorkspaceForTest("Server A", noopTransport())
        var activeServer by mutableStateOf(ServerProfile("Server A", "http://192.168.1.50:8667", "192.168.1.50:8667", "LAN"))

        composeRule.setContent {
            val state by vm.state.collectAsState()
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                dev.tona.mobile.ui.chat.ChatScreen(
                    state = state.copy(server = activeServer),
                    callbacks = dev.tona.mobile.ui.chat.ChatCallbacks(
                        onOpenChatsDrawer = {},
                        onSelectModel = {},
                        onToggleCanvas = {},
                        onSendMessage = {},
                        onOpenDocument = {},
                        onOpenVoiceSheet = {},
                        onOpenDocScanner = {},
                        onPickFile = {},
                        onPickPhoto = {},
                        onBrowseFiles = {},
                    ),
                )
            }
        }

        composeRule.onNodeWithTag(TestTags.CHAT_INPUT_FIELD).performTextInput("Confidential draft on Server A")
        composeRule.onNodeWithTag(TestTags.CHAT_INPUT_FIELD).assertTextContains("Confidential draft on Server A")

        activeServer = ServerProfile("Server B", "http://192.168.1.99:8667", "192.168.1.99:8667", "LAN")
        composeRule.waitForIdle()

        composeRule.onNodeWithTag(TestTags.CHAT_INPUT_FIELD).assertTextContains("")
        assertFalse(vm.state.value.activeNoteId != null || vm.state.value.activeDocId != null || vm.state.value.activeTodoId != null)
    }

    @Test
    fun appRootClearsChatDraftAndOpenDetailsOnWorkspaceSwitch() {
        val vm = createViewModel("root_switch")
        vm.enterPairedWorkspaceForTest("Server A", noopTransport())
        waitForCondition { !vm.state.value.showOnboarding && vm.state.value.notes.isNotEmpty() }
        composeRule.setContent {
            TonaAppRoot(
                viewModel = vm,
                widthSizeClass = WindowWidthSizeClass.Compact,
                onRequestBiometricUnlock = {},
            )
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.CHAT_INPUT_FIELD).performTextInput("Secret Server A prompt")
        composeRule.onNodeWithTag(TestTags.CHAT_INPUT_FIELD).assertTextContains("Secret Server A prompt")

        vm.openNote(vm.state.value.notes.first().id)
        composeRule.waitForIdle()
        assertTrue(vm.state.value.activeNoteId != null)

        vm.enterOfflineDemo()
        composeRule.waitForIdle()

        assertEquals(null, vm.state.value.activeNoteId)
        assertEquals(null, vm.state.value.activeDocId)
        assertEquals(null, vm.state.value.activeTodoId)
        composeRule.onNodeWithTag(TestTags.CHAT_INPUT_FIELD).assertTextContains("")
    }
}
