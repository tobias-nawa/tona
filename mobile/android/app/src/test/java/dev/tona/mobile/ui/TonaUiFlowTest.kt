// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.app.Application
import android.content.Context
import androidx.compose.material3.windowsizeclass.WindowWidthSizeClass
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.MainTab
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.WorkspaceSnapshot
import org.junit.After
import org.junit.Assert.assertEquals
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
class TonaUiFlowTest {
    @get:Rule
    val composeRule = createComposeRule()

    @get:Rule
    val tempFolder = TemporaryFolder()

    private val createdViewModels = mutableListOf<TonaAppViewModel>()

    @After
    fun tearDown() {
        val jobs = createdViewModels.mapNotNull { it.cancelForTest() }
        createdViewModels.clear()
        val deadline = System.nanoTime() + 2_000L * 1_000_000L
        while (jobs.any { !it.isCompleted } && System.nanoTime() < deadline) {
            ShadowLooper.idleMainLooper()
            Thread.sleep(5L)
        }
        ShadowLooper.idleMainLooper()
    }

    @Test
    @Config(qualifiers = "w390dp-h844dp-xhdpi")
    fun phoneLightFlowCoversChatCanvasDrawerAndLanguageSwitch() {
        val vm = buildTestViewModel()
        vm.setThemeMode(AppThemeMode.LIGHT)
        vm.setLanguage(AppLanguage.EN)

        composeRule.setContent {
            TonaAppRoot(
                viewModel = vm,
                widthSizeClass = WindowWidthSizeClass.Compact,
                onRequestBiometricUnlock = vm::unlockBiometric,
            )
        }

        // Toggle Canvas bottom sheet open and closed.
        composeRule.onNodeWithTag(TestTags.CHAT_CANVAS_TOGGLE).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.CANVAS_PANE).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.CANVAS_CLOSE_BUTTON).performClick()
        composeRule.waitForIdle()

        // Open Chats sidebar drawer and switch to second thread.
        composeRule.onNodeWithTag(TestTags.CHAT_DRAWER_BUTTON).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.DRAWER_NEW_CHAT).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.chatThreadRow("c2")).assertIsDisplayed().performClick()
        composeRule.waitForIdle()
        assertEquals("c2", vm.state.value.activeChatId)

        // Verify offline host-only notice in Chat when going offline on phone.
        vm.setOfflineOverride(true)
        waitForCondition { !vm.state.value.syncStatus.isOnline }
        composeRule.onNodeWithTag(TestTags.CHAT_HOST_ONLY_NOTICE).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.OFFLINE_BANNER).assertIsDisplayed()

        // Switch to Settings and toggle EN -> DE live.
        composeRule.onNodeWithTag(TestTags.navTab(MainTab.SETTINGS)).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.settingsLanguage(AppLanguage.DE)).performClick()
        composeRule.waitForIdle()

        // Assert German UI labels render immediately.
        composeRule.onAllNodesWithText("Einstellungen")[0].assertIsDisplayed()
        composeRule.onNodeWithText("Aufgaben").assertIsDisplayed()
        composeRule.onNodeWithText("Notizen").assertIsDisplayed()
    }

    @Test
    @Config(qualifiers = "w1024dp-h768dp-mdpi")
    fun tabletDarkFlowCoversTodosOfflineSyncFlushNotesAndDocuments() {
        val fakeTransport = FakeSyncTransport(emitNoteConflict = true)
        val vm = buildTestViewModel(fakeTransport)
        vm.setThemeMode(AppThemeMode.DARK)
        vm.setLanguage(AppLanguage.EN)

        composeRule.setContent {
            TonaAppRoot(
                viewModel = vm,
                widthSizeClass = WindowWidthSizeClass.Expanded,
                onRequestBiometricUnlock = vm::unlockBiometric,
            )
        }

        // Tablet split-pane Chat + Canvas side panel.
        composeRule.onNodeWithTag(TestTags.CHAT_CANVAS_TOGGLE).performClick()
        composeRule.onNodeWithTag(TestTags.CANVAS_PANE).assertIsDisplayed()

        // Go to Todos: create task, toggle done, reorder.
        composeRule.onNodeWithTag(TestTags.navTab(MainTab.TODOS)).performClick()
        composeRule.onNodeWithTag(TestTags.TODO_QUICK_ADD_FIELD).performTextInput("Inspect seal ring")
        composeRule.onNodeWithTag(TestTags.TODO_QUICK_ADD_BUTTON).performClick()
        waitForCondition { vm.state.value.todos.any { it.title == "Inspect seal ring" } }
        composeRule.onNodeWithText("Inspect seal ring").assertIsDisplayed()

        composeRule.onNodeWithTag(TestTags.todoCheckbox("t1")).performClick()
        composeRule.onNodeWithTag(TestTags.todoMoveDown("t1")).performClick()
        waitForCondition { vm.state.value.todos.firstOrNull { it.id == "t1" }?.done == true }

        // Switch offline -> verify offline banner, create & toggle task offline -> verify pending count.
        vm.setOfflineOverride(true)
        waitForCondition { !vm.state.value.syncStatus.isOnline }
        composeRule.onNodeWithTag(TestTags.OFFLINE_BANNER).assertIsDisplayed()

        composeRule.onNodeWithTag(TestTags.TODO_QUICK_ADD_FIELD).performTextInput("Offline flange check")
        composeRule.onNodeWithTag(TestTags.TODO_QUICK_ADD_BUTTON).performClick()
        composeRule.onNodeWithTag(TestTags.todoCheckbox("t2")).performClick()
        waitForCondition { vm.state.value.syncStatus.pendingCount >= 2 }
        assertTrue("Expected pending outbox ops while offline", vm.state.value.syncStatus.pendingCount >= 2)

        // Notes offline: open note, edit body, save -> verify pending sync badge.
        composeRule.onNodeWithTag(TestTags.navTab(MainTab.NOTES)).performClick()
        composeRule.onNodeWithTag(TestTags.noteRow("n1")).performClick()
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextInput("\nOffline edit line")
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        waitForCondition { vm.state.value.notes.any { it.id == "n1" && it.pendingSync } }
        composeRule.onNodeWithTag(TestTags.notePendingBadge("n1")).assertIsDisplayed()

        // Documents offline: queue upload & verify queued badge + host-only explanation.
        composeRule.onNodeWithTag(TestTags.navTab(MainTab.DOCS)).performClick()
        vm.uploadCapturedDocument("offline-scan.jpg", byteArrayOf(1, 2, 3, 4))
        waitForCondition { vm.state.value.pendingUploads.isNotEmpty() }
        composeRule.onNodeWithTag(TestTags.PENDING_UPLOADS_SECTION).assertIsDisplayed()
        composeRule.onAllNodesWithText("Queued for upload when back on LAN/VPN")[0].assertIsDisplayed()

        composeRule.onNodeWithTag(TestTags.docRow("doc-sonnenberg")).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.DOC_HOST_ONLY_NOTICE).assertIsDisplayed()
        composeRule.onNodeWithText("Requires connection to your Tona host (LAN or VPN)").assertIsDisplayed()

        // Reconnect online -> trigger Sync now -> verify outbox & uploads flush to 0 and conflict banner appears!
        vm.setOfflineOverride(false)
        waitForCondition { vm.state.value.syncStatus.totalPending == 0 && vm.state.value.syncStatus.conflictCopies.isNotEmpty() }
        assertEquals(0, vm.state.value.syncStatus.pendingCount)
        assertEquals(0, vm.state.value.syncStatus.pendingUploadsCount)
        assertEquals(listOf("offline-scan.jpg"), fakeTransport.uploadedFiles)
        composeRule.onNodeWithTag(TestTags.CONFLICT_COPY_BANNER).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.CONFLICT_DISMISS_BUTTON).performClick()
        composeRule.waitForIdle()
    }

    @Test
    @Config(qualifiers = "w390dp-h844dp-xhdpi")
    fun phoneDarkGermanFlowCoversThemeToggleAndSettingsOfflineSwitch() {
        val vm = buildTestViewModel()
        vm.setThemeMode(AppThemeMode.DARK)
        vm.setLanguage(AppLanguage.DE)

        composeRule.setContent {
            TonaAppRoot(
                viewModel = vm,
                widthSizeClass = WindowWidthSizeClass.Compact,
                onRequestBiometricUnlock = vm::unlockBiometric,
            )
        }

        // Verify German navigation tabs render on Phone Dark theme.
        composeRule.onNodeWithText("Aufgaben").assertIsDisplayed()
        composeRule.onNodeWithText("Notizen").assertIsDisplayed()

        // Navigate to Settings, toggle offline switch, and switch back to Light + English.
        composeRule.onNodeWithTag(TestTags.navTab(MainTab.SETTINGS)).performClick()
        composeRule.waitForIdle()
        composeRule.onAllNodesWithText("Einstellungen")[0].assertIsDisplayed()

        composeRule.onNodeWithTag(TestTags.SETTINGS_OFFLINE_TOGGLE).performClick()
        waitForCondition { !vm.state.value.syncStatus.isOnline }
        composeRule.onNodeWithTag(TestTags.OFFLINE_BANNER).assertIsDisplayed()

        composeRule.onNodeWithTag(TestTags.settingsTheme(AppThemeMode.LIGHT)).performScrollTo().performClick()
        composeRule.onNodeWithTag(TestTags.settingsLanguage(AppLanguage.EN)).performScrollTo().performClick()
        composeRule.waitForIdle()

        assertEquals(AppThemeMode.LIGHT, vm.state.value.themeMode)
        assertEquals(AppLanguage.EN, vm.state.value.language)
        composeRule.onAllNodesWithText("Settings")[0].assertIsDisplayed()
    }

    private fun waitForCondition(timeoutMillis: Long = 30_000L, condition: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMillis * 1_000_000L
        while (!condition()) {
            if (System.nanoTime() > deadline) {
                error("Condition not satisfied within $timeoutMillis ms")
            }
            ShadowLooper.idleMainLooper()
            composeRule.waitForIdle()
            Thread.sleep(10L)
        }
        ShadowLooper.idleMainLooper()
        composeRule.waitForIdle()
    }

    private fun buildTestViewModel(transport: SyncTransport = FakeSyncTransport()): TonaAppViewModel {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val uiPrefs = app.getSharedPreferences("ui_test_${System.nanoTime()}", Context.MODE_PRIVATE)
        val sessionStore = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = false)
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("ws_${System.nanoTime()}"))
        val connectivity = StaticConnectivityObserver(initialOnline = true)
        wsStore.save(WorkspaceSnapshot(syncCursor = 1L, syncEpoch = "ep-ui"))
        val engine = SyncEngine(wsStore, connectivity)
        val vm = TonaAppViewModel(
            application = app,
            store = sessionStore,
            connectivity = connectivity,
            syncEngine = engine,
            enableNsdDiscovery = false,
        )
        vm.enterPairedWorkspaceForTest(serverName = "Test Workstation", transport = transport)
        createdViewModels += vm
        // The workspace seed is asynchronous (clear, then seed); a todo or note the test adds before it ends gets wiped.
        waitForCondition { !vm.state.value.showOnboarding && engine.visibleTodos().isNotEmpty() }
        return vm
    }

    private class FakeSyncTransport(
        private val emitNoteConflict: Boolean = false,
    ) : SyncTransport {
        val uploadedFiles = mutableListOf<String>()

        override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
            val results = ops.map { op ->
                if (emitNoteConflict && op.kind == SyncOpKind.NOTE_SAVE) {
                    SyncPushOpResult(
                        opId = op.opId,
                        status = "conflict_copy",
                        conflictCopyPath = "${op.entityId} (conflict copy).md",
                    )
                } else {
                    SyncPushOpResult(opId = op.opId, status = "applied")
                }
            }
            return SyncPushResponse(results = results, serverCursor = 100L)
        }

        override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
            SyncDeltaResponse(cursor = maxOf(since, 100L))

        override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem {
            uploadedFiles.add(filename)
            return DocumentItem(
                id = "doc-uploaded-${uploadedFiles.size}",
                title = filename,
                filename = filename,
                folder = "Inbox",
                date = "Today",
                amount = "1 pp",
                pages = 1,
                summary = "Uploaded after reconnect",
                lineItems = emptyList(),
            )
        }
    }
}
