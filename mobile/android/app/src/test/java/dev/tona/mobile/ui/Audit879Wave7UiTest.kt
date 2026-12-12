// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.app.Application
import android.content.Context
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextReplacement
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.ui.notes.NoteDetailScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit879Wave7UiTest {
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
    fun noteDetailPreservesDraftBodyDuringAsyncBodyUpdateWhileEditing() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("wave7_note_draft_ui"), coalesceDelayMs = 0L)
        val uiPrefs = app.getSharedPreferences("wave7_note_${System.nanoTime()}", Context.MODE_PRIVATE)
        val vm = TonaAppViewModel(
            application = app,
            store = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = false),
            connectivity = StaticConnectivityObserver(false),
            syncEngine = SyncEngine(wsStore, StaticConnectivityObserver(false)),
            enableNsdDiscovery = false,
            ownsConnectivity = false,
        ).also { createdViewModels += it }

        vm.enterOfflineDemo()
        waitForCondition { !vm.state.value.showOnboarding && vm.syncEngine.visibleNotes().isNotEmpty() }

        val initialNote = NoteItem(
            id = "n-edit",
            path = "ops/notes.md",
            title = "Release Notes",
            updated = "Today",
            versions = listOf(
                NoteVersion(id = "current", label = "Current", body = "Original server text", loaded = true),
            ),
        )
        runBlocking(Dispatchers.IO) {
            vm.syncEngine.seedWorkspace(emptyList(), listOf(initialNote), emptyList(), emptyList())
        }
        vm.openNote("n-edit")
        waitForCondition { vm.state.value.notes.any { it.id == "n-edit" } }

        var noteState by mutableStateOf(initialNote)
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                NoteDetailScreen(note = noteState, showBack = false, viewModel = vm)
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Original server text").assertIsDisplayed()

        // Enter edit mode and type a draft.
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement("User unsaved draft")
        composeRule.waitForIdle()
        composeRule.onNodeWithText("User unsaved draft").assertIsDisplayed()

        // Simulate an async background sync updating currentVersion.body while editing == true.
        composeRule.runOnUiThread {
            noteState = noteState.copy(
                versions = listOf(
                    NoteVersion(id = "current", label = "Current", body = "Background refreshed text", loaded = true),
                ),
            )
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).assertIsDisplayed()
        composeRule.onNodeWithText("User unsaved draft").assertIsDisplayed()

        // Tapping Done saves the user draft rather than the background body.
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        waitForCondition {
            vm.syncEngine.visibleNotes().firstOrNull { it.id == "n-edit" }?.versions?.lastOrNull()?.body ==
                "User unsaved draft"
        }
        assertEquals(
            "User unsaved draft",
            vm.syncEngine.visibleNotes().first { it.id == "n-edit" }.versions.last().body,
        )

        // When not editing, an incoming update to currentVersion.body refreshes the rendered view.
        composeRule.runOnUiThread {
            noteState = noteState.copy(
                versions = listOf(
                    NoteVersion(id = "current", label = "Current", body = "Post-edit remote body", loaded = true),
                ),
            )
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Post-edit remote body").assertIsDisplayed()
    }

    private fun waitForCondition(timeoutMillis: Long = 5_000L, condition: () -> Boolean) {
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
