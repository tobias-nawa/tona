// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.app.Application
import android.content.Context
import android.net.Uri
import androidx.activity.compose.LocalActivityResultRegistryOwner
import androidx.activity.result.ActivityResultRegistry
import androidx.activity.result.ActivityResultRegistryOwner
import androidx.activity.result.contract.ActivityResultContract
import androidx.compose.material3.windowsizeclass.WindowWidthSizeClass
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.core.app.ActivityOptionsCompat
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.R
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.data.MainTab
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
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
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.io.ByteArrayInputStream
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1096UiHardeningTest {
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
    fun pickedChatAttachmentSurvivesBiometricLockUnlockAndCancelsOnSignOut() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val prefs = app.getSharedPreferences("a1096_ui_attach_${System.nanoTime()}", Context.MODE_PRIVATE)
        val store = SessionStore(null, prefs, keystoreUnavailable = true)
        val engine = SyncEngine(
            OfflineWorkspaceStore(tempFolder.newFolder("a1096_ui_ws"), coalesceDelayMs = 0L),
            StaticConnectivityObserver(true),
            ioDispatcher = Dispatchers.Unconfined,
        )
        val vm = TonaAppViewModel(app, store, StaticConnectivityObserver(true), engine, enableNsdDiscovery = false)
        createdViewModels += vm
        vm.enterOfflineDemo()
        vm.setBiometricEnabled(true)
        waitForCondition { !vm.state.value.showOnboarding && vm.state.value.biometricEnabled }

        val pickedUri = Uri.parse("content://com.external.provider/receipt-1096.pdf")
        shadowOf(app.contentResolver).registerInputStream(pickedUri, ByteArrayInputStream("PDF-BYTES".toByteArray()))

        val pendingRequestCode = AtomicInteger(-1)
        val registry = object : ActivityResultRegistry() {
            override fun <I, O> onLaunch(
                requestCode: Int,
                contract: ActivityResultContract<I, O>,
                input: I,
                options: ActivityOptionsCompat?,
            ) {
                pendingRequestCode.set(requestCode)
            }
        }
        val owner = object : ActivityResultRegistryOwner {
            override val activityResultRegistry: ActivityResultRegistry = registry
        }

        composeRule.setContent {
            CompositionLocalProvider(LocalActivityResultRegistryOwner provides owner) {
                TonaAppRoot(
                    viewModel = vm,
                    widthSizeClass = WindowWidthSizeClass.Compact,
                    onRequestBiometricUnlock = {},
                )
            }
        }
        composeRule.waitForIdle()
        val initialDocCount = vm.state.value.documents.size

        // Open Attach bottom sheet and tap "Choose file".
        composeRule.onNodeWithContentDescription(app.getString(R.string.attach_title)).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText(app.getString(R.string.attach_pick_file)).performClick()
        composeRule.waitForIdle()
        assertTrue("File picker launcher must have been invoked", pendingRequestCode.get() >= 0)

        // Simulate MainActivity.onStop() locking the app while system picker is open.
        vm.lockIfBiometricEnabled()
        composeRule.waitForIdle()
        composeRule.onNodeWithText(app.getString(R.string.biometric_locked_title)).assertIsDisplayed()

        // Picker returns the URI while BiometricLockScreen is showing.
        registry.dispatchResult(pendingRequestCode.get(), pickedUri)
        composeRule.waitForIdle()
        assertEquals("Attachment must wait until biometric unlock", initialDocCount, vm.state.value.documents.size)

        // Unlock biometric -> pending attachment is uploaded cleanly.
        vm.unlockBiometric()
        waitForCondition { vm.state.value.documents.size == initialDocCount + 1 }
        composeRule.waitForIdle()
        assertEquals(MainTab.DOCS, vm.state.value.activeTab)

        // Second attachment while locked must be cancelled if user signs out before unlocking.
        val countBeforeSecond = vm.state.value.documents.size
        shadowOf(app.contentResolver).registerInputStream(pickedUri, ByteArrayInputStream("SECOND".toByteArray()))
        vm.lockIfBiometricEnabled()
        vm.handlePickedAttachment(pickedUri, "application/pdf")
        vm.signOut()
        waitForCondition { vm.state.value.showOnboarding }
        assertTrue("Signed-out workspace must not receive cancelled attachment", vm.state.value.documents.isEmpty())
        assertTrue(countBeforeSecond > 0)
    }

    @Test
    fun onboardingQrButtonRemainsEnabledAfterOpenOnboardingInterruptsBusyState() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val prefs = app.getSharedPreferences("a1096_ui_busy_${System.nanoTime()}", Context.MODE_PRIVATE)
        val store = SessionStore(null, prefs, keystoreUnavailable = true)
        val engine = SyncEngine(
            OfflineWorkspaceStore(tempFolder.newFolder("a1096_ui_busy_ws"), coalesceDelayMs = 0L),
            StaticConnectivityObserver(true),
            ioDispatcher = Dispatchers.Unconfined,
        )
        val vm = TonaAppViewModel(app, store, StaticConnectivityObserver(true), engine, enableNsdDiscovery = false)
        createdViewModels += vm
        vm.enterOfflineDemo()
        waitForCondition { !vm.state.value.showOnboarding }
        vm.openOnboarding()
        waitForCondition { vm.state.value.showOnboarding }
        assertFalse(vm.state.value.isBusy)

        composeRule.setContent {
            TonaAppRoot(
                viewModel = vm,
                widthSizeClass = WindowWidthSizeClass.Compact,
                onRequestBiometricUnlock = {},
            )
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText(app.getString(R.string.scan_qr_code)).assertIsDisplayed().assertIsEnabled()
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
