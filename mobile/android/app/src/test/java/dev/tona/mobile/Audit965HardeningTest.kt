// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import android.os.Bundle
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextReplacement
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.testutil.runOffMain
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.notes.NoteDetailScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import dev.tona.mobile.ui.todos.TodoDetailScreen
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.io.File
import java.net.InetSocketAddress
import java.util.Collections
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit965HardeningTest {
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
    fun signOutRevokesDeviceEndpointAndFallsBackOn404And405() = runBlocking {
        val requests = Collections.synchronizedList(mutableListOf<String>())
        val deviceStatus = AtomicInteger(200)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val rawPath = ex.requestURI.rawPath
            requests.add("${ex.requestMethod} $rawPath")
            val code = if (rawPath.startsWith("/api/devices/")) deviceStatus.get() else 204
            val body = if (code == 200) """{"ok":true}""".toByteArray() else ByteArray(0)
            ex.sendResponseHeaders(code, if (body.isEmpty()) -1L else body.size.toLong())
            if (body.isNotEmpty()) ex.responseBody.use { it.write(body) } else ex.close()
        }
        server.start()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val client200 = TonaClient(baseUrl, cookieHeader = "tona_app_8667=c1", deviceToken = "tok-1", deviceId = "dev/42 alpha")
            client200.signOut()
            assertEquals(listOf("DELETE /api/devices/dev%2F42%20alpha"), requests.toList())
            assertEquals("", client200.currentCookie())
            assertNull(client200.currentDeviceToken())
            assertNull(client200.currentDeviceId())

            for (fallbackCode in listOf(404, 405)) {
                requests.clear()
                deviceStatus.set(fallbackCode)
                val clientFallback = TonaClient(baseUrl, cookieHeader = "tona_app_8667=c1", deviceToken = "tok-1", deviceId = "dev-99")
                clientFallback.signOut()
                assertEquals(listOf("DELETE /api/devices/dev-99", "DELETE /api/session"), requests.toList())
            }

            requests.clear()
            val legacyClient = TonaClient(baseUrl, cookieHeader = "tona_app_8667=c2")
            legacyClient.signOut()
            assertEquals(listOf("DELETE /api/session"), requests.toList())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun legacyCookieOnly401WipesCredentialsAndShare403PreservesSession() = runBlocking {
        val statusCode = AtomicInteger(401)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val code = statusCode.get()
            val errorTag = if (code == 401) "signed_out" else "forbidden"
            val body = """{"error":"$errorTag","message":"HTTP $code"}""".toByteArray()
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(code, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val revokedCount = AtomicInteger(0)
            val legacyClient = TonaClient(
                baseUrl = baseUrl,
                cookieHeader = "tona_app_8667=legacy",
                deviceToken = null,
                onAuthRevoked = { revokedCount.incrementAndGet() },
            )
            runCatching { legacyClient.listModels() }
            assertEquals("Legacy cookie-only 401 must fire onAuthRevoked once", 1, revokedCount.get())
            assertEquals("", legacyClient.currentCookie())

            runCatching { legacyClient.listModels() }
            assertEquals("Repeat 401 after credentials cleared must not re-fire", 1, revokedCount.get())

            for (code in listOf(401, 403)) {
                statusCode.set(code)
                val app = ApplicationProvider.getApplicationContext<Application>()
                val uiPrefs = app.getSharedPreferences("audit965_share_$code", Context.MODE_PRIVATE)
                val sessionStore = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = true)
                val session = StoredSession("Home", baseUrl, "tona_app_8667=legacy", "LAN")
                sessionStore.saveSession(session)
                val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("share_wipe_$code"), coalesceDelayMs = 0L)
                val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
                engine.seedWorkspace(
                    listOf(TodoItem(id = "t-priv", title = "Private task", done = false, due = "", bucket = "today", listName = "General")),
                    emptyList(),
                    emptyList(),
                    emptyList(),
                )

                val wipedCount = AtomicInteger(0)
                val shareClient = ShareBatchUploader.buildClient(session, sessionStore, engine) { wipedCount.incrementAndGet() }
                val file = File(tempFolder.newFolder("share_file_$code"), "doc.pdf").apply { writeBytes(byteArrayOf(1, 2, 3)) }
                val result = ShareBatchUploader.uploadWithOfflineFallback(
                    items = listOf(file),
                    uploadItem = { shareClient.uploadDocumentFile("doc.pdf", it) },
                    queueOffline = { throw AssertionError("Must not queue offline on HTTP $code") },
                    onAuthRevoked = {
                        if (wipedCount.get() == 0) {
                            ShareBatchUploader.wipeSessionAndWorkspace(sessionStore, engine) { wipedCount.incrementAndGet() }
                        }
                    },
                )
                assertTrue(result is ShareBatchResult.Failed && result.code == code)
                if (code == 401) {
                    assertNull("Stored session must be wiped on HTTP 401", sessionStore.loadSession())
                    assertTrue("Offline workspace must be wiped on HTTP 401", engine.visibleTodos().isEmpty())
                    assertEquals(1, wipedCount.get())
                } else {
                    assertEquals("Stored session must be preserved on HTTP 403", session, sessionStore.loadSession())
                    assertEquals("Offline workspace must be preserved on HTTP 403", 1, engine.visibleTodos().size)
                    assertEquals(0, wipedCount.get())
                }
            }
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun sessionStoreClearSessionDeletesBackingPrefsWhenSecurePrefsNull() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val rawPrefs = app.getSharedPreferences("tona_secure_session", Context.MODE_PRIVATE)
        rawPrefs.edit().putString(SessionStore.KEY_SESSION_BLOB, "v1:stale-ciphertext").commit()
        assertTrue(rawPrefs.contains(SessionStore.KEY_SESSION_BLOB))

        // Under Robolectric AndroidKeyStore is unavailable so resolvedSecurePrefs stays null.
        val store = SessionStore(app)
        assertTrue(store.keystoreUnavailable)
        store.clearSession()

        val afterPrefs = app.getSharedPreferences("tona_secure_session", Context.MODE_PRIVATE)
        assertFalse(afterPrefs.contains(SessionStore.KEY_SESSION_BLOB))
    }

    @Test
    fun shareReceiverActivityRelocksOnStopAndClearsSavedUnlockFlag() {
        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java).create().start().resume()
        val activity = controller.get()
        activity.setUnlockedForTest(unlocked = true, biometricRequired = true)
        assertTrue(activity.isUnlockedForTest)

        val outState = Bundle()
        controller.saveInstanceState(outState)
        assertFalse(
            "KEY_UNLOCKED must not persist when not changing configurations",
            outState.getBoolean(ShareReceiverActivity.KEY_UNLOCKED, true),
        )

        controller.pause().stop()
        assertFalse("Activity must re-lock on onStop when biometric lock is enabled", activity.isUnlockedForTest)
    }

    @Test
    fun noteDetailScreenCommitsPendingEditOnLifecycleStop() {
        val (vm, syncEngine) = createOfflineViewModel("autosave_note")
        val note = NoteItem(
            id = "Projects/Spec",
            path = "Projects/Spec",
            title = "Spec",
            updated = "2026-12-12",
            rev = "r1",
            versions = listOf(NoteVersion(id = "current", label = "Current", body = "Initial body", loaded = true)),
        )
        runOffMain {
            syncEngine.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())
        }
        vm.openNote(note.id)
        waitForCondition { vm.state.value.notes.any { it.id == note.id } }

        val owner = TestLifecycleOwner()
        composeRule.setContent {
            val state by vm.state.collectAsState()
            val liveNote = state.notes.firstOrNull { it.id == note.id } ?: note
            CompositionLocalProvider(LocalLifecycleOwner provides owner) {
                TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                    NoteDetailScreen(note = liveNote, showBack = false, viewModel = vm)
                }
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement("Draft saved on stop")
        composeRule.waitForIdle()

        composeRule.runOnIdle { owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_STOP) }
        composeRule.waitForIdle()
        waitForCondition {
            vm.state.value.notes.firstOrNull { it.id == note.id }?.versions?.lastOrNull()?.body == "Draft saved on stop"
        }
        val savedNote = vm.state.value.notes.firstOrNull { it.id == note.id }
        assertEquals("Draft saved on stop", savedNote?.versions?.lastOrNull()?.body)
    }

    @Test
    fun todoDetailScreenCommitsPendingTitleOnLifecycleStop() {
        val (vm, syncEngine) = createOfflineViewModel("autosave_todo")
        val todo = TodoItem(
            id = "todo-1",
            title = "Original title",
            done = false,
            due = "",
            bucket = "today",
            listName = "General",
        )
        runOffMain {
            syncEngine.seedWorkspace(listOf(todo), emptyList(), emptyList(), emptyList())
        }
        waitForCondition { vm.state.value.todos.any { it.id == todo.id } }

        val owner = TestLifecycleOwner()
        composeRule.setContent {
            val state by vm.state.collectAsState()
            val liveTodo = state.todos.firstOrNull { it.id == todo.id } ?: todo
            CompositionLocalProvider(LocalLifecycleOwner provides owner) {
                TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                    TodoDetailScreen(
                        item = liveTodo,
                        showBack = false,
                        hostOnlyDisabled = true,
                        viewModel = vm,
                        onJumpSource = { _, _ -> },
                    )
                }
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Original title").performTextReplacement("Updated title on stop")
        composeRule.waitForIdle()

        composeRule.runOnIdle { owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_STOP) }
        composeRule.waitForIdle()
        waitForCondition {
            vm.state.value.todos.firstOrNull { it.id == todo.id }?.title == "Updated title on stop"
        }
        val savedTodo = vm.state.value.todos.firstOrNull { it.id == todo.id }
        assertEquals("Updated title on stop", savedTodo?.title)
    }

    private fun createOfflineViewModel(folderName: String): Pair<TonaAppViewModel, SyncEngine> {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder(folderName), coalesceDelayMs = 0L)
        val uiPrefs = app.getSharedPreferences("audit965_${folderName}_${System.nanoTime()}", Context.MODE_PRIVATE)
        val syncEngine = SyncEngine(wsStore, StaticConnectivityObserver(false))
        val vm = TonaAppViewModel(
            application = app,
            store = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = false),
            connectivity = StaticConnectivityObserver(false),
            syncEngine = syncEngine,
            enableNsdDiscovery = false,
            ownsConnectivity = false,
        ).also { createdViewModels.add(it) }
        vm.enterOfflineDemo()
        waitForCondition { !vm.state.value.showOnboarding && vm.syncEngine.visibleNotes().isNotEmpty() }
        return vm to syncEngine
    }

    private class TestLifecycleOwner : LifecycleOwner {
        val registry = LifecycleRegistry(this).apply { currentState = Lifecycle.State.RESUMED }
        override val lifecycle: Lifecycle get() = registry
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Condition not satisfied within $timeoutMs ms")
            ShadowLooper.idleMainLooper()
            Thread.sleep(10L)
        }
        ShadowLooper.idleMainLooper()
    }
}
