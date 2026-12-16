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
import dev.tona.mobile.testutil.runOffMain
import dev.tona.mobile.ui.notes.NoteDetailScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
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
class AuditA34NoteEditorUiTest {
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

    private val note = NoteItem(
        id = "n-a",
        path = "ops/a.md",
        title = "Note A",
        updated = "Today",
        versions = listOf(NoteVersion(id = "current", label = "Current", body = "Alpha initial", loaded = true)),
    )

    @Test
    fun noteRemovedByPullDuringEditStillQueuesTheTypedText() {
        val vm = createSeededViewModel("a34_removed", listOf(note))
        var activeNote by mutableStateOf<NoteItem?>(note)
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                activeNote?.let { NoteDetailScreen(note = it, showBack = true, viewModel = vm) }
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement("typed while it vanished")
        composeRule.waitForIdle()

        runOffMain { vm.syncEngine.evictCachedNote(note.path, localScopeExcluded = true) }
        waitForCondition { vm.state.value.notes.none { it.id == note.id } }
        composeRule.runOnUiThread { activeNote = null }
        composeRule.waitForIdle()

        waitForCondition {
            vm.syncEngine.snapshot.value.outbox.any {
                it.kind == "note.save" && it.payload["text"].toString().contains("typed while it vanished")
            }
        }
    }

    @Test
    fun oversizeNoteStaysInTheEditorAndKeepsADraft() {
        val vm = createSeededViewModel("a34_oversize", listOf(note))
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                NoteDetailScreen(note = note, showBack = true, viewModel = vm)
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()
        val big = "x".repeat(256 * 1024 + 1)
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement(big)
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()

        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).assertIsDisplayed()
        waitForCondition { vm.syncEngine.snapshot.value.drafts.isNotEmpty() }
        assertEquals(big, vm.syncEngine.snapshot.value.drafts.single().text)
        assertTrue(vm.syncEngine.snapshot.value.outbox.none { it.kind == "note.save" })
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
