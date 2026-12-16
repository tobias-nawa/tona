// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.Manifest
import android.app.Application
import android.content.Context
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performSemanticsAction
import androidx.compose.ui.test.performTextReplacement
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.VoiceRecorder
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.testutil.runOffMain
import dev.tona.mobile.ui.chat.VoiceDictationSheetContent
import dev.tona.mobile.ui.notes.NoteDetailScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit866Wave5UiTest {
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
    fun noteDetailClosingHistoryOrEnteringEditResetsToCurrentVersion() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("note_hist_ui"), coalesceDelayMs = 0L)
        val uiPrefs = app.getSharedPreferences("wave5_note_${System.nanoTime()}", Context.MODE_PRIVATE)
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
        val note = NoteItem(
            id = "n-hist",
            path = "ops/plan.md",
            title = "Plan",
            updated = "Today",
            versions = listOf(
                NoteVersion(id = "v1", label = "v1 · 2026-04-01", body = "Older snapshot text", loaded = true),
                NoteVersion(id = "current", label = "Current", body = "Latest current text", loaded = true),
            ),
        )
        runOffMain {
            vm.syncEngine.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())
        }
        vm.openNote("n-hist")
        waitForCondition { vm.state.value.notes.any { it.id == "n-hist" } }

        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                val state by vm.state.collectAsState()
                val active = state.notes.first { it.id == "n-hist" }
                NoteDetailScreen(note = active, showBack = false, viewModel = vm)
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Latest current text").assertIsDisplayed()

        // Open history, scrub back to v1, then close history -> must restore Current.
        composeRule.onNodeWithText("Version history").performClick()
        composeRule.waitForIdle()
        composeRule.onNode(SemanticsMatcher.keyIsDefined(SemanticsActions.SetProgress))
            .performSemanticsAction(SemanticsActions.SetProgress) { it(0f) }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Older snapshot text").assertIsDisplayed()

        composeRule.onAllNodes(
            SemanticsMatcher.expectValue(
                androidx.compose.ui.semantics.SemanticsProperties.Text,
                listOf(androidx.compose.ui.text.AnnotatedString("Version history")),
            ),
        )[0].performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Latest current text").assertIsDisplayed()

        // Scrub back to v1, tap Edit -> must edit Current, not overwrite Current with v1.
        composeRule.onNodeWithText("Version history").performClick()
        composeRule.waitForIdle()
        composeRule.onNode(SemanticsMatcher.keyIsDefined(SemanticsActions.SetProgress))
            .performSemanticsAction(SemanticsActions.SetProgress) { it(0f) }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Older snapshot text").assertIsDisplayed()

        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).assertIsDisplayed()
        composeRule.onNodeWithText("Latest current text").assertIsDisplayed()

        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement("Latest current text updated")
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        waitForCondition {
            vm.syncEngine.visibleNotes().firstOrNull { it.id == "n-hist" }?.versions?.lastOrNull()?.body ==
                "Latest current text updated"
        }
        val saved = vm.syncEngine.visibleNotes().first { it.id == "n-hist" }
        assertEquals("Older snapshot text", saved.versions[0].body)
        assertEquals("Latest current text updated", saved.versions[1].body)
    }

    @Test
    fun voiceDictationSheetRestartsRecorderAfterStopAndResume() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        shadowOf(app).grantPermissions(Manifest.permission.RECORD_AUDIO)

        val starts = AtomicInteger(0)
        val cancels = AtomicInteger(0)
        val fakeRecorder = object : VoiceRecorder() {
            override fun start(
                onAmplitude: (Float) -> Unit,
                onError: (Int) -> Unit,
                onMaxDurationReached: () -> Unit,
            ): Boolean {
                starts.incrementAndGet()
                return true
            }

            override fun stopAndBuildWav(): ByteArray = byteArrayOf(1, 2, 3, 4)

            override fun cancel() {
                cancels.incrementAndGet()
            }

            override fun cancelIfGeneration(expectedGeneration: Long): Boolean {
                val cancelled = super.cancelIfGeneration(expectedGeneration)
                if (cancelled) cancels.incrementAndGet()
                return cancelled
            }
        }
        val owner = object : LifecycleOwner {
            val registry = LifecycleRegistry(this)
            override val lifecycle: Lifecycle get() = registry
        }
        owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_CREATE)
        owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_START)
        owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)

        // VoiceDictationSheetContent runs a 1s elapsed-timer loop while capturing, so advance frames manually
        // and unmount the sheet before test teardown so the test coroutine scheduler exits cleanly.
        var showSheet by mutableStateOf(true)
        composeRule.mainClock.autoAdvance = false
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                if (showSheet) {
                    CompositionLocalProvider(LocalLifecycleOwner provides owner) {
                        VoiceDictationSheetContent(
                            offlineDemo = false,
                            onTranscribe = { Result.success("ok") },
                            onSendTranscript = {},
                            onCancel = {},
                            recorder = fakeRecorder,
                        )
                    }
                }
            }
        }
        pumpFramesUntil { starts.get() == 1 }
        composeRule.mainClock.advanceTimeByFrame()
        composeRule.onNodeWithTag(TestTags.VOICE_SEND_BUTTON).assertIsEnabled()

        // Backgrounding cancels capture and disables Send.
        composeRule.runOnUiThread {
            owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_PAUSE)
            owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_STOP)
        }
        pumpFramesUntil { cancels.get() >= 1 }
        composeRule.mainClock.advanceTimeByFrame()
        composeRule.onNodeWithTag(TestTags.VOICE_SEND_BUTTON).assertIsNotEnabled()

        // Returning to foreground must cleanly restart capture and re-enable Send.
        composeRule.runOnUiThread {
            owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_START)
            owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)
        }
        pumpFramesUntil { starts.get() == 2 }
        composeRule.mainClock.advanceTimeByFrame()
        composeRule.onNodeWithTag(TestTags.VOICE_SEND_BUTTON).assertIsEnabled()

        showSheet = false
        composeRule.mainClock.advanceTimeByFrame()
        ShadowLooper.idleMainLooper()
    }

    private fun pumpFramesUntil(timeoutMillis: Long = 5_000L, condition: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMillis * 1_000_000L
        while (!condition()) {
            if (System.nanoTime() > deadline) {
                error("Condition not satisfied within $timeoutMillis ms")
            }
            composeRule.mainClock.advanceTimeByFrame()
            ShadowLooper.idleMainLooper()
            Thread.sleep(10L)
        }
        composeRule.mainClock.advanceTimeByFrame()
        ShadowLooper.idleMainLooper()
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
