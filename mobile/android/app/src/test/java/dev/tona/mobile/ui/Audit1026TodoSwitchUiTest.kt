// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.app.Application
import android.content.Context
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performTextReplacement
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.MainTab
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.ui.theme.TonaAppTheme
import dev.tona.mobile.ui.todos.TodoDetailScreen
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
class Audit1026TodoSwitchUiTest {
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
    fun todoDetailSwitchCommitsPreviousTodoWithoutCorruptingTargetTodo() {
        val todoA = TodoItem(
            id = "todo-a",
            title = "Alpha initial",
            done = false,
            due = "",
            bucket = "today",
            listName = "General",
        )
        val todoB = TodoItem(
            id = "todo-b",
            title = "Beta initial",
            done = false,
            due = "",
            bucket = "today",
            listName = "General",
        )
        val vm = createSeededViewModel("todo_switch_direct_1026", listOf(todoA, todoB))

        var activeTodo by mutableStateOf<TodoItem?>(todoA)
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                activeTodo?.let { current ->
                    TodoDetailScreen(
                        item = current,
                        showBack = false,
                        hostOnlyDisabled = true,
                        viewModel = vm,
                        onJumpSource = { _, _ -> },
                    )
                }
            }
        }
        composeRule.waitForIdle()

        composeRule.onNodeWithText("Alpha initial").performTextReplacement("Alpha edited on switch")
        composeRule.waitForIdle()

        composeRule.runOnUiThread { activeTodo = todoB }
        composeRule.waitForIdle()

        waitForCondition {
            vm.syncEngine.visibleTodos().firstOrNull { it.id == "todo-a" }?.title == "Alpha edited on switch"
        }
        assertEquals(
            "Alpha edited on switch",
            vm.syncEngine.visibleTodos().first { it.id == "todo-a" }.title,
        )
        assertEquals(
            "Beta initial",
            vm.syncEngine.visibleTodos().first { it.id == "todo-b" }.title,
        )
    }

    @Test
    fun tabletTodosTabPaneResetsDraftAndCommitsEditedTodoOnSwitch() {
        val todoA = TodoItem(
            id = "tab-todo-a",
            title = "Tablet Alpha",
            done = false,
            due = "",
            bucket = "today",
            listName = "General",
        )
        val todoB = TodoItem(
            id = "tab-todo-b",
            title = "Tablet Beta",
            done = false,
            due = "",
            bucket = "today",
            listName = "General",
        )
        val vm = createSeededViewModel("todo_switch_tablet_1026", listOf(todoA, todoB))
        vm.selectTab(MainTab.TODOS)
        vm.openTodo(todoA.id)
        waitForCondition { vm.state.value.activeTodo?.id == todoA.id }

        val callbacks = ShellCallbacks(
            onOpenDrawer = {},
            onOpenVoiceSheet = {},
            onOpenDocScanner = {},
            onOpenDocZoom = {},
        )
        composeRule.setContent {
            val state by vm.state.collectAsState()
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                ActiveTabContent(
                    state = state,
                    viewModel = vm,
                    isTablet = true,
                    callbacks = callbacks,
                )
            }
        }
        composeRule.waitForIdle()

        composeRule.onNode(hasSetTextAction() and hasText("Tablet Alpha")).performTextReplacement("Tablet Alpha updated")
        composeRule.waitForIdle()

        vm.openTodo(todoB.id)
        composeRule.waitForIdle()

        waitForCondition {
            vm.syncEngine.visibleTodos().firstOrNull { it.id == todoA.id }?.title == "Tablet Alpha updated"
        }
        assertEquals(
            "Tablet Alpha updated",
            vm.syncEngine.visibleTodos().first { it.id == todoA.id }.title,
        )
        assertEquals(
            "Tablet Beta",
            vm.syncEngine.visibleTodos().first { it.id == todoB.id }.title,
        )
        composeRule.onNode(hasSetTextAction() and hasText("Tablet Beta")).assertIsDisplayed()
    }

    private fun createSeededViewModel(name: String, todos: List<TodoItem>): TonaAppViewModel {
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
        runBlocking(Dispatchers.IO) {
            vm.syncEngine.seedWorkspace(todos, emptyList(), emptyList(), emptyList())
        }
        waitForCondition { todos.all { target -> vm.state.value.todos.any { it.id == target.id } } }
        return vm
    }

    private fun waitForCondition(timeoutMs: Long = 5_000L, predicate: () -> Boolean) {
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
