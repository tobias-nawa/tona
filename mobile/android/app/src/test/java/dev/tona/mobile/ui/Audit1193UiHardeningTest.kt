// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.app.Application
import android.content.Context
import android.view.WindowManager
import androidx.biometric.BiometricManager
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextReplacement
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.MainActivity
import dev.tona.mobile.R
import dev.tona.mobile.ShareReceiverActivity
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.BiometricPolicy
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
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
import dev.tona.mobile.testutil.runOffMain
import dev.tona.mobile.ui.notes.NoteDetailScreen
import dev.tona.mobile.ui.settings.SettingsScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1193UiHardeningTest {
    @get:Rule
    val composeRule = createComposeRule()

    @get:Rule
    val tempFolder = TemporaryFolder()

    private val createdViewModels = mutableListOf<TonaAppViewModel>()

    @After
    fun tearDown(): Unit = runBlocking {
        BiometricPolicy.availabilityCheckOverrideForTest = null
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

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private fun testPrefs(name: String) = app().getSharedPreferences(name, Context.MODE_PRIVATE).apply {
        edit().clear().commit()
    }

    @Test
    fun noteAutosaveOnStopAdvancesBaseRevWithoutFalseConflict() {
        val pushedBaseRevs = mutableListOf<Long>()
        val revCounter = AtomicInteger(5)
        val transport = object : SyncTransport {
            override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                val results = ops.map { op ->
                    if (op.kind == SyncOpKind.NOTE_SAVE) pushedBaseRevs += op.baseRev
                    SyncPushOpResult(op.opId, "applied", rev = revCounter.incrementAndGet().toLong())
                }
                return SyncPushResponse(results = results, serverCursor = revCounter.get().toLong())
            }

            override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = SyncDeltaResponse(cursor = since)
            override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
        }
        val noteV5 = NoteItem(
            id = "n-1",
            path = "ops/note.md",
            title = "Note",
            updated = "Today",
            rev = "sha-5",
            syncRev = 5L,
            versions = listOf(NoteVersion("current", "Current", "Base v5", loaded = true)),
        )
        val store = SessionStore(null, testPrefs("a1193_ui_f3_${System.nanoTime()}"), keystoreUnavailable = true)
        val conn = StaticConnectivityObserver(true)
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("a1193_ui_f3_ws"), coalesceDelayMs = 0L)
        wsStore.save(WorkspaceSnapshot(syncCursor = 5L, syncEpoch = "ep-1193"))
        val engine = SyncEngine(
            wsStore,
            conn,
            ioDispatcher = Dispatchers.Unconfined,
        )
        val vm = TonaAppViewModel(app(), store, conn, engine, enableNsdDiscovery = false).also { createdViewModels += it }
        vm.enterPairedWorkspaceForTest("Mac", transport)
        // The workspace seed runs asynchronously; wait for it so it cannot overwrite the test's own seed.
        waitForCondition { !vm.state.value.showOnboarding && engine.visibleTodos().isNotEmpty() }
        runOffMain { engine.seedWorkspace(emptyList(), listOf(noteV5), emptyList(), emptyList()) }
        waitForCondition { vm.state.value.notes.any { it.id == "n-1" } }

        val lifecycleOwner = object : LifecycleOwner {
            val registry = LifecycleRegistry(this).apply { currentState = Lifecycle.State.RESUMED }
            override val lifecycle: Lifecycle = registry
        }
        var activeNote by mutableStateOf(vm.state.value.notes.first { it.id == "n-1" })
        composeRule.setContent {
            CompositionLocalProvider(LocalLifecycleOwner provides lifecycleOwner) {
                TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                    NoteDetailScreen(note = activeNote, showBack = true, viewModel = vm)
                }
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement("Part 1")
        composeRule.waitForIdle()

        composeRule.runOnUiThread { lifecycleOwner.registry.handleLifecycleEvent(Lifecycle.Event.ON_STOP) }
        waitForCondition {
            pushedBaseRevs.size == 1 &&
                vm.state.value.notes.firstOrNull { it.id == "n-1" }?.let { !it.pendingSync && it.syncRev == 6L } == true
        }
        composeRule.runOnUiThread { activeNote = vm.state.value.notes.first { it.id == "n-1" } }
        composeRule.waitForIdle()

        composeRule.runOnUiThread { lifecycleOwner.registry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME) }
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement("Part 1 + Part 2")
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        waitForCondition { pushedBaseRevs.size == 2 }
        assertEquals(listOf(5L, 6L), pushedBaseRevs)
    }

    @Test
    fun biometricFlagSecureAppliedInMainAndShareActivities() {
        val graph = TonaAppGraph.get(app())
        graph.sessionStore.setBiometricEnabled(true)

        val mainCtrl = Robolectric.buildActivity(MainActivity::class.java).setup()
        // The flag must be set from the stored setting before the first frame, while the bootstrap is still running.
        assertSecure(mainCtrl.get().window.attributes.flags, "before the bootstrap finished", graph)
        // It must stay set once the bootstrap has published its state, which re-applies the flag from that state.
        val mainVm = ViewModelProvider(mainCtrl.get())[TonaAppViewModel::class.java]
        val deadline = System.nanoTime() + 30_000L * 1_000_000L
        while (mainVm.state.value.isInitializing && System.nanoTime() < deadline) {
            ShadowLooper.idleMainLooper()
            Thread.sleep(10L)
        }
        ShadowLooper.idleMainLooper()
        assertFalse("bootstrap did not finish", mainVm.state.value.isInitializing)
        assertSecure(mainCtrl.get().window.attributes.flags, "after the bootstrap finished", graph)
        mainCtrl.pause().stop().destroy()

        val shareCtrl = Robolectric.buildActivity(ShareReceiverActivity::class.java).setup()
        val shareFlags = shareCtrl.get().window.attributes.flags
        assertTrue(
            "ShareReceiverActivity must set FLAG_SECURE when biometric lock enabled",
            (shareFlags and WindowManager.LayoutParams.FLAG_SECURE) != 0,
        )
        shareCtrl.get().setUnlockedForTest(unlocked = true, biometricRequired = false)
        assertEquals(0, shareCtrl.get().window.attributes.flags and WindowManager.LayoutParams.FLAG_SECURE)
        shareCtrl.pause().stop().destroy()
    }

    private fun assertSecure(flags: Int, phase: String, graph: TonaAppGraph) = assertTrue(
        "MainActivity must set FLAG_SECURE when biometric lock enabled, $phase (flags=$flags, " +
            "bio=${graph.sessionStore.isBiometricEnabled()})",
        (flags and WindowManager.LayoutParams.FLAG_SECURE) != 0,
    )

    @Test
    fun biometricPreflightRejectsUnavailableHardwareAndSupportsLegacySdkRecovery() {
        val legacyAuth = BiometricPolicy.allowedAuthenticators(sdkInt = 28)
        assertEquals(
            BiometricManager.Authenticators.BIOMETRIC_WEAK or BiometricManager.Authenticators.DEVICE_CREDENTIAL,
            legacyAuth,
        )
        val modernAuth = BiometricPolicy.allowedAuthenticators(sdkInt = 30)
        assertTrue((modernAuth and BiometricManager.Authenticators.BIOMETRIC_STRONG) != 0)

        assertTrue(BiometricPolicy.shouldAutoUnlock(BiometricManager.BIOMETRIC_ERROR_NO_HARDWARE, deviceSecure = false))
        assertFalse(BiometricPolicy.shouldAutoUnlock(BiometricManager.BIOMETRIC_ERROR_NO_HARDWARE, deviceSecure = true))
        assertFalse(BiometricPolicy.shouldAutoUnlock(BiometricManager.BIOMETRIC_ERROR_HW_UNAVAILABLE, deviceSecure = false))

        val store = SessionStore(null, testPrefs("a1193_ui_f6_${System.nanoTime()}"), keystoreUnavailable = true)
        val engine = SyncEngine(
            OfflineWorkspaceStore(tempFolder.newFolder("a1193_ui_f6_ws"), coalesceDelayMs = 0L),
            StaticConnectivityObserver(false),
            ioDispatcher = Dispatchers.Unconfined,
        )
        val vm = TonaAppViewModel(app(), store, StaticConnectivityObserver(false), engine, enableNsdDiscovery = false)
            .also { createdViewModels += it }
        vm.enterOfflineDemo()
        waitForCondition { !vm.state.value.showOnboarding }

        BiometricPolicy.availabilityCheckOverrideForTest = { BiometricManager.BIOMETRIC_ERROR_NO_HARDWARE }
        composeRule.setContent {
            val uiState by vm.state.collectAsState()
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                SettingsScreen(state = uiState, viewModel = vm)
            }
        }
        composeRule.onNodeWithTag(TestTags.SETTINGS_BIOMETRIC_TOGGLE).performScrollTo().performClick()
        composeRule.waitForIdle()
        assertFalse("Unavailable biometric hardware must not enable lock", vm.state.value.biometricEnabled)
        assertEquals(app().getString(R.string.biometric_unavailable_error), vm.state.value.statusBanner)

        BiometricPolicy.availabilityCheckOverrideForTest = { BiometricManager.BIOMETRIC_SUCCESS }
        composeRule.onNodeWithTag(TestTags.SETTINGS_BIOMETRIC_TOGGLE).performScrollTo().performClick()
        composeRule.waitForIdle()
        assertTrue(vm.state.value.biometricEnabled)
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Condition not satisfied within $timeoutMs ms")
            ShadowLooper.idleMainLooper()
            Thread.sleep(15L)
        }
        ShadowLooper.idleMainLooper()
    }
}
