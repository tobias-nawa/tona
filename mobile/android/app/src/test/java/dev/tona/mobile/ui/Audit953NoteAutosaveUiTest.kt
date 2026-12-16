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
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextReplacement
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.R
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
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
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
class Audit953NoteAutosaveUiTest {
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
    fun noteDetailAutoCommitsOnBackAndOnNoteSwitchWithoutCorruptingTargetNote() {
        val noteA = NoteItem(
            id = "n-a",
            path = "ops/a.md",
            title = "Note A",
            updated = "Today",
            versions = listOf(NoteVersion(id = "current", label = "Current", body = "Alpha initial", loaded = true)),
        )
        val noteB = NoteItem(
            id = "n-b",
            path = "ops/b.md",
            title = "Note B",
            updated = "Today",
            versions = listOf(NoteVersion(id = "current", label = "Current", body = "Beta initial", loaded = true)),
        )
        val vm = createSeededViewModel("note_autosave_953", listOf(noteA, noteB))
        val backDesc = ApplicationProvider.getApplicationContext<Application>().getString(R.string.back)

        var activeNote by mutableStateOf<NoteItem?>(noteA)
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                activeNote?.let { current ->
                    NoteDetailScreen(note = current, showBack = true, viewModel = vm)
                }
            }
        }
        composeRule.waitForIdle()

        // Edit Note A, then switch directly to Note B (triggers DisposableEffect onDispose for Note A).
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement("Alpha edited on switch")
        composeRule.waitForIdle()

        composeRule.runOnUiThread { activeNote = noteB }
        composeRule.waitForIdle()
        waitForCondition {
            vm.syncEngine.visibleNotes().firstOrNull { it.id == "n-a" }?.versions?.lastOrNull()?.body ==
                "Alpha edited on switch"
        }
        assertEquals(
            "Alpha edited on switch",
            vm.syncEngine.visibleNotes().first { it.id == "n-a" }.versions.last().body,
        )
        assertEquals(
            "Beta initial",
            vm.syncEngine.visibleNotes().first { it.id == "n-b" }.versions.last().body,
        )

        // Edit Note B, then tap Back (commits before openNote(null) without double-saving).
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement("Beta edited on back")
        composeRule.waitForIdle()
        composeRule.onNodeWithContentDescription(backDesc).performClick()
        composeRule.runOnUiThread { activeNote = null }
        composeRule.waitForIdle()

        waitForCondition {
            vm.syncEngine.visibleNotes().firstOrNull { it.id == "n-b" }?.versions?.lastOrNull()?.body ==
                "Beta edited on back"
        }
        assertEquals(
            "Beta edited on back",
            vm.syncEngine.visibleNotes().first { it.id == "n-b" }.versions.last().body,
        )
    }

    private fun createSeededViewModel(name: String, notes: List<NoteItem>): TonaAppViewModel {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val prefs = app.getSharedPreferences(name, Context.MODE_PRIVATE).apply { edit().clear().commit() }
        val store = SessionStore(securePrefs = null, uiPrefs = prefs, keystoreUnavailable = true)
        val ws = OfflineWorkspaceStore(tempFolder.newFolder(name), coalesceDelayMs = 0L)
        val engine = SyncEngine(ws, StaticConnectivityObserver(false))
        val vm = TonaAppViewModel(
            application = app,
            store = store,
            connectivity = StaticConnectivityObserver(false),
            syncEngine = engine,
            enableNsdDiscovery = false,
            ownsConnectivity = false,
        )
        createdViewModels += vm
        vm.enterOfflineDemo()
        waitForCondition { !vm.state.value.showOnboarding && vm.syncEngine.visibleNotes().isNotEmpty() }
        val seedJob = CoroutineScope(Dispatchers.IO).launch {
            vm.syncEngine.seedWorkspace(emptyList(), notes, emptyList(), emptyList())
        }
        waitForCondition { seedJob.isCompleted && notes.all { target -> vm.state.value.notes.any { it.id == target.id } } }
        return vm
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) {
                error("Condition not satisfied within $timeoutMs ms")
            }
            ShadowLooper.idleMainLooper()
            Thread.sleep(15L)
        }
        ShadowLooper.idleMainLooper()
    }
}
