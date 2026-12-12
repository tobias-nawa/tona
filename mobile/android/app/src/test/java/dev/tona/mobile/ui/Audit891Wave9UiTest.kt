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
class Audit891Wave9UiTest {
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
    fun noteDetailPreservesDraftBodyWhenVersionListGrowsDuringEditing() {
        val initialNote = NoteItem(
            id = "n-wave9",
            path = "ops/wave9.md",
            title = "Wave 9 Note",
            updated = "Today",
            versions = listOf(
                NoteVersion(id = "current", label = "Current", body = "Initial loaded body", loaded = true),
            ),
        )
        val vm = createSeededViewModel("wave9_versions_edit", initialNote)

        var noteState by mutableStateOf(initialNote)
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                NoteDetailScreen(note = noteState, showBack = false, viewModel = vm)
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Initial loaded body").assertIsDisplayed()

        // Enter edit mode and type unsaved draft text.
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement("Unsaved draft across version load")
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Unsaved draft across version load").assertIsDisplayed()

        // Async version history finishes loading and grows versions from 1 to 3 (versionIdx shifts 0 -> 2).
        val expandedNote = noteState.copy(
            versions = listOf(
                NoteVersion(id = "v1", label = "Yesterday", body = "Older v1 body", loaded = true),
                NoteVersion(id = "v2", label = "1h ago", body = "Older v2 body", loaded = true),
                NoteVersion(id = "current", label = "Current", body = "Initial loaded body", loaded = true),
            ),
        )
        runBlocking(Dispatchers.IO) { vm.syncEngine.updateCachedNote(expandedNote) }
        composeRule.runOnUiThread { noteState = expandedNote }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).assertIsDisplayed()
        composeRule.onNodeWithText("Unsaved draft across version load").assertIsDisplayed()

        // Tapping Done saves the preserved unsaved draft.
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        waitForCondition {
            vm.syncEngine.visibleNotes().firstOrNull { it.id == "n-wave9" }?.versions?.lastOrNull()?.body ==
                "Unsaved draft across version load"
        }
        assertEquals(
            "Unsaved draft across version load",
            vm.syncEngine.visibleNotes().first { it.id == "n-wave9" }.versions.last().body,
        )

        // When not editing, an incoming update to the latest version still renders normally.
        composeRule.runOnUiThread {
            noteState = expandedNote.copy(
                versions = listOf(
                    NoteVersion(id = "v1", label = "Yesterday", body = "Older v1 body", loaded = true),
                    NoteVersion(id = "v2", label = "1h ago", body = "Older v2 body", loaded = true),
                    NoteVersion(id = "current", label = "Current", body = "Synced body after save", loaded = true),
                ),
            )
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Synced body after save").assertIsDisplayed()
    }

    private fun createSeededViewModel(folderName: String, note: NoteItem): TonaAppViewModel {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder(folderName), coalesceDelayMs = 0L)
        val uiPrefs = app.getSharedPreferences("${folderName}_${System.nanoTime()}", Context.MODE_PRIVATE)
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
        runBlocking(Dispatchers.IO) {
            vm.syncEngine.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())
        }
        vm.openNote(note.id)
        waitForCondition { vm.state.value.notes.any { it.id == note.id } }
        return vm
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
