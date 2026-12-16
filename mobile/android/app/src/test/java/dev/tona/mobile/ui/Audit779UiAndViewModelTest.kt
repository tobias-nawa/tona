// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.app.Application
import android.content.Context
import android.content.res.Configuration
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.state.ToggleableState
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assert
import androidx.compose.ui.test.assertHeightIsAtLeast
import androidx.compose.ui.test.assertWidthIsAtLeast
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.unit.dp
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.R
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.ModelOption
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TodoViewFilter
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.ui.theme.TonaAppTheme
import dev.tona.mobile.ui.todos.TodosScreen
import kotlinx.coroutines.CompletableDeferred
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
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
import java.net.InetSocketAddress
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit779UiAndViewModelTest {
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
    fun qrHintMatchesDesktopDevicesSettingsInEnglishAndGerman() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val enRes = app.createConfigurationContext(Configuration(app.resources.configuration).apply { setLocale(Locale.ENGLISH) }).resources
        val deRes = app.createConfigurationContext(Configuration(app.resources.configuration).apply { setLocale(Locale.GERMAN) }).resources

        val enHint = enRes.getString(R.string.qr_hint)
        val deHint = deRes.getString(R.string.qr_hint)
        assertTrue(enHint.contains("Settings -> Devices"))
        assertFalse(enHint.contains("Mobile"))
        assertTrue(deHint.contains("${deRes.getString(R.string.settings_heading)} -> Ger\u00e4te"))
        assertFalse(deHint.contains("Mobil"))
    }

    @Test
    fun todoCheckboxExposesCheckboxSemanticsLocalizedLabelAnd48DpTouchTarget() {
        val vm = buildViewModel()
        vm.enterOfflineDemo()
        // The seeded state shows at once; the engine only fills after the async clear and seed, which would wipe a new todo.
        waitForCondition { vm.state.value.todos.isNotEmpty() && vm.syncEngine.snapshot.value.todos.isNotEmpty() }

        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT, language = AppLanguage.EN) {
                TodosScreen(state = vm.state.value, viewModel = vm)
            }
        }
        composeRule.waitForIdle()

        val firstTodo = vm.state.value.todos.first { !it.done }
        val node = composeRule.onNodeWithTag(TestTags.todoCheckbox(firstTodo.id))
        node.assertWidthIsAtLeast(48.dp)
        node.assertHeightIsAtLeast(48.dp)
        node.assert(SemanticsMatcher.expectValue(SemanticsProperties.Role, Role.Checkbox))
        node.assert(SemanticsMatcher.expectValue(SemanticsProperties.ToggleableState, ToggleableState.Off))
        node.assert(
            SemanticsMatcher("contentDescription contains task title") { semantics ->
                semantics.config.getOrElse(SemanticsProperties.ContentDescription) { emptyList() }
                    .any { it.contains(firstTodo.title) && it.startsWith("Mark ") }
            },
        )
        node.performClick()
        waitForCondition { vm.state.value.todos.firstOrNull { it.id == firstTodo.id }?.done == true }
    }

    @Test
    fun upcomingTodoFilterMapsToWeekDueBucketNeverUpcoming() {
        val vm = buildViewModel()
        vm.enterOfflineDemo()
        // The seeded state shows at once; the engine only fills after the async clear and seed, which would wipe a new todo.
        waitForCondition { vm.state.value.todos.isNotEmpty() && vm.syncEngine.snapshot.value.todos.isNotEmpty() }
        vm.setOfflineOverride(true)
        vm.setTodoView(TodoViewFilter.UPCOMING)
        vm.addTodo("Plan quarterly review")
        waitForCondition { vm.syncEngine.snapshot.value.outbox.any { it.kind == SyncOpKind.TODO_UPSERT } }

        val op = vm.syncEngine.snapshot.value.outbox.last { it.kind == SyncOpKind.TODO_UPSERT }
        assertEquals("week", op.payload["due_bucket"]?.jsonPrimitive?.contentOrNull)
    }

    @Test
    fun pairingFromOfflineDemoClearsDemoWorkspaceBeforeSyncingWithRealHost() {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val pushedCount = java.util.concurrent.atomic.AtomicInteger(0)
        server.createContext("/api/pair/exchange") { ex ->
            val body = """{"device_token":"tona_dev_test","device_id":"dev-1"}"""
            ex.responseHeaders.add("Set-Cookie", "tona_session=s1; Path=/")
            ex.sendResponseHeaders(200, body.toByteArray().size.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.createContext("/api/devices/info") { ex ->
            val body = """{"api_version":1,"min_client_api":1,"capabilities":["sync_v1","device_tokens_v1"]}"""
            ex.sendResponseHeaders(200, body.toByteArray().size.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.createContext("/api/sync/push") { ex ->
            pushedCount.incrementAndGet()
            val body = """{"cursor":1,"results":[]}"""
            ex.sendResponseHeaders(200, body.toByteArray().size.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.createContext("/api/sync") { ex ->
            val body = """{"cursor":1,"epoch":"host-a","todos":[],"notes":[],"documents":[],"chats":[]}"""
            ex.sendResponseHeaders(200, body.toByteArray().size.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.createContext("/") { ex ->
            val body = """{"models":[],"chats":[],"todos":[],"documents":[],"tree":[]}"""
            ex.sendResponseHeaders(200, body.toByteArray().size.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.start()
        try {
            val vm = buildViewModel()
            vm.enterOfflineDemo()
            waitForCondition { vm.syncEngine.snapshot.value.todos.isNotEmpty() }
            vm.setOfflineOverride(true)
            vm.addTodo("Demo only task")
            waitForCondition { vm.syncEngine.snapshot.value.outbox.isNotEmpty() }

            vm.setOfflineOverride(false)
            vm.pairWithUrl("http://127.0.0.1:${server.address.port}/pair?token=abc123", displayName = "Host A")
            waitForCondition { !vm.state.value.offlineDemo && !vm.state.value.isBusy && vm.state.value.server.name == "Host A" }

            assertEquals("Demo outbox must be cleared before connecting to real host", 0, pushedCount.get())
            assertTrue(vm.syncEngine.snapshot.value.todos.none { it.title == "Demo only task" })
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun signOutCancelsInFlightSessionMutationsAndClearsWorkspace() {
        val pushStarted = CountDownLatch(1)
        val pushCancelled = AtomicBoolean(false)
        val neverCompletes = CompletableDeferred<Unit>()
        val blockingTransport = object : SyncTransport {
            override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                pushStarted.countDown()
                try {
                    neverCompletes.await()
                    return SyncPushResponse(emptyList(), 0L)
                } finally {
                    pushCancelled.set(true)
                }
            }

            override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                SyncDeltaResponse(cursor = since)

            override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
        }

        val vm = buildViewModel()
        vm.enterPairedWorkspaceForTest("Slow Host", blockingTransport)
        waitForCondition { vm.syncEngine.snapshot.value.todos.isNotEmpty() }

        // Start a todo mutation (triggers syncNow via launchSession) and verify signOut cancels it.
        vm.addTodo("In-flight task")
        waitForCondition { pushStarted.count == 0L }

        vm.signOut()
        waitForCondition {
            vm.state.value.showOnboarding &&
                vm.state.value.statusBanner != null &&
                pushCancelled.get()
        }

        assertTrue("signOut must cancel in-flight session sync job", pushCancelled.get())
        assertTrue(vm.syncEngine.snapshot.value.todos.isEmpty())
        assertTrue(vm.syncEngine.snapshot.value.outbox.isEmpty())

        // Also verify selectModel runs on session scope and does not crash or leak after signOut.
        val slowServer = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val modelReqReceived = CountDownLatch(1)
        slowServer.createContext("/api/models/use") { ex ->
            modelReqReceived.countDown()
            Thread.sleep(500L)
            ex.sendResponseHeaders(200, 2)
            ex.responseBody.use { it.write("{}".toByteArray()) }
        }
        slowServer.createContext("/api/session") { ex ->
            ex.sendResponseHeaders(200, 2)
            ex.responseBody.use { it.write("{}".toByteArray()) }
        }
        slowServer.start()
        try {
            vm.attachClientForTest(TonaClient("http://127.0.0.1:${slowServer.address.port}"))
            vm.selectModel(ModelOption("qwen-7b", "Qwen 7B", false))
            waitForCondition { modelReqReceived.count == 0L }
            vm.signOut()
            waitForCondition { vm.state.value.showOnboarding && vm.state.value.todos.isEmpty() }
            assertFalse(vm.state.value.isStreaming)
        } finally {
            slowServer.stop(0)
        }
    }

    private fun buildViewModel(): TonaAppViewModel {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val uiPrefs = app.getSharedPreferences("audit779_ui_${System.nanoTime()}", Context.MODE_PRIVATE)
        val sessionStore = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = false)
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("ws_${System.nanoTime()}"))
        val connectivity = StaticConnectivityObserver(initialOnline = true)
        return TonaAppViewModel(
            application = app,
            store = sessionStore,
            connectivity = connectivity,
            syncEngine = SyncEngine(wsStore, connectivity),
            enableNsdDiscovery = false,
        ).also { createdViewModels += it }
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
