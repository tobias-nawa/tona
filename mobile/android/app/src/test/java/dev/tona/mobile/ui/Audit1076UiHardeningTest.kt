// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.Manifest
import android.app.Application
import android.content.Context
import androidx.compose.material3.windowsizeclass.WindowWidthSizeClass
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.R
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.MainTab
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoViewFilter
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.VoiceRecorder
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.testutil.runOffMain
import dev.tona.mobile.ui.chat.VoiceDictationSheetContent
import dev.tona.mobile.ui.theme.TonaAppTheme
import dev.tona.mobile.ui.todos.TodosScreen
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1076UiHardeningTest {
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
    @Config(sdk = [34], qualifiers = "de")
    fun todosScreenGermanLocaleHandlesGeneralAndLiteralAllgemeinWithoutDuplicateKeyCrash() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val prefs = app.getSharedPreferences("audit1076_de_todos_${System.nanoTime()}", Context.MODE_PRIVATE)
        val store = SessionStore(null, prefs, keystoreUnavailable = true)
        val engine = SyncEngine(
            OfflineWorkspaceStore(tempFolder.newFolder("de_todos_ws"), coalesceDelayMs = 0L),
            StaticConnectivityObserver(true),
            ioDispatcher = Dispatchers.Unconfined,
        )
        val todos = listOf(
            TodoItem("t-gen", "Default list task", false, "", "today", "General"),
            TodoItem("t-allg", "Literal German list task", false, "", "today", "Allgemein"),
        )
        val vm = TonaAppViewModel(app, store, StaticConnectivityObserver(true), engine, enableNsdDiscovery = false)
        createdViewModels += vm
        vm.enterOfflineDemo()
        // The demo seed runs asynchronously (clear, then seed); wait for it so it cannot overwrite the test's own seed.
        waitForCondition { !vm.state.value.showOnboarding && engine.visibleTodos().isNotEmpty() }
        runOffMain { engine.seedWorkspace(todos, emptyList(), emptyList(), emptyList()) }
        vm.setLanguage(AppLanguage.DE)
        vm.setTodoView(TodoViewFilter.LISTS)

        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT, language = AppLanguage.DE) {
                TodosScreen(
                    state = vm.state.value.copy(todos = todos, todoView = TodoViewFilter.LISTS),
                    viewModel = vm,
                )
            }
        }
        composeRule.waitForIdle()

        composeRule.onNodeWithText("Default list task").assertIsDisplayed()
        composeRule.onNodeWithText("Literal German list task").assertIsDisplayed()
        composeRule.onAllNodesWithText("Allgemein").assertCountEquals(2)
    }

    @Test
    fun docZoomClearsOnDocumentEvictionAndDoesNotAutoOpenOnNextDocument() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val prefs = app.getSharedPreferences("audit1076_zoom_${System.nanoTime()}", Context.MODE_PRIVATE)
        val store = SessionStore(null, prefs, keystoreUnavailable = true)
        val engine = SyncEngine(
            OfflineWorkspaceStore(tempFolder.newFolder("zoom_ws"), coalesceDelayMs = 0L),
            StaticConnectivityObserver(true),
            ioDispatcher = Dispatchers.Unconfined,
        )
        val vm = TonaAppViewModel(app, store, StaticConnectivityObserver(true), engine, enableNsdDiscovery = false)
        createdViewModels += vm
        vm.enterOfflineDemo()
        waitForCondition { !vm.state.value.showOnboarding && engine.visibleDocuments().size >= 2 }
        val doc1 = vm.state.value.documents[0]
        val doc2 = vm.state.value.documents[1]
        vm.selectTab(MainTab.DOCS)
        vm.openDocument(doc1.id)
        waitForCondition { vm.state.value.activeDocument?.id == doc1.id }

        composeRule.setContent {
            TonaAppRoot(
                viewModel = vm,
                widthSizeClass = WindowWidthSizeClass.Compact,
                onRequestBiometricUnlock = vm::unlockBiometric,
            )
        }
        composeRule.waitForIdle()

        val previewTitle = app.getString(R.string.page_preview_title)
        composeRule.onNodeWithText(previewTitle).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("100%").assertIsDisplayed()

        // Evict doc-1 while zoom viewer is open.
        runOffMain { engine.evictCachedDocument(doc1.id) }
        waitForCondition { vm.state.value.activeDocument == null }
        composeRule.waitForIdle()
        composeRule.onAllNodesWithText("100%").assertCountEquals(0)

        // Opening doc-2 must show detail screen, NOT auto-open DocumentZoomViewer.
        vm.openDocument(doc2.id)
        waitForCondition { vm.state.value.activeDocument?.id == doc2.id }
        composeRule.waitForIdle()
        composeRule.onAllNodesWithText("100%").assertCountEquals(0)
        composeRule.onNodeWithText(previewTitle).assertIsDisplayed()
    }

    @Test
    fun voiceDictationOnStopWhileStartPendingStillCancelsRecorder() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        shadowOf(app).grantPermissions(Manifest.permission.RECORD_AUDIO)

        val startEntered = CountDownLatch(1)
        val releaseStart = CountDownLatch(1)
        val cancels = AtomicInteger(0)
        val blockingRecorder = object : VoiceRecorder() {
            override fun start(
                onAmplitude: (Float) -> Unit,
                onError: (Int) -> Unit,
                onMaxDurationReached: () -> Unit,
            ): Boolean {
                startEntered.countDown()
                releaseStart.await(5, TimeUnit.SECONDS)
                return true
            }

            override fun cancel() {
                cancels.incrementAndGet()
                super.cancel()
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

        composeRule.mainClock.autoAdvance = false
        try {
            composeRule.setContent {
                TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                    CompositionLocalProvider(LocalLifecycleOwner provides owner) {
                        VoiceDictationSheetContent(
                            offlineDemo = false,
                            onTranscribe = { Result.success("ok") },
                            onSendTranscript = {},
                            onCancel = {},
                            recorder = blockingRecorder,
                        )
                    }
                }
            }
            assertTrue("recorder.start must begin on IO", startEntered.await(5, TimeUnit.SECONDS))

            // ON_STOP fires BEFORE recorder.start returns (recorderStarted is still false).
            composeRule.runOnUiThread {
                owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_PAUSE)
                owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_STOP)
            }
            releaseStart.countDown()
            waitForCondition { cancels.get() >= 1 }
            assertTrue("ON_STOP must invoke recorder.cancel() even when recorderStarted was false", cancels.get() >= 1)
        } finally {
            releaseStart.countDown()
        }
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            ShadowLooper.idleMainLooper()
            if (System.nanoTime() > deadline) error("Timed out waiting for condition")
            Thread.sleep(10L)
        }
    }
}
