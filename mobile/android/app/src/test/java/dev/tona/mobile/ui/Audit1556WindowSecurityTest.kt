// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import android.app.Application
import android.content.Context
import android.view.WindowManager
import androidx.lifecycle.ViewModelProvider
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.MainActivity
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Runnable
import kotlin.coroutines.CoroutineContext
import org.junit.Rule
import org.junit.rules.TemporaryFolder
import org.junit.After
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1556WindowSecurityTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    /** Parks the first task (the bootstrap read) until released and runs every later task inline. */
    private class ParkFirstTask : CoroutineDispatcher() {
        private var parked: Runnable? = null
        private var taken = false

        override fun dispatch(context: CoroutineContext, block: Runnable) {
            if (!taken) {
                taken = true
                parked = block
            } else {
                block.run()
            }
        }

        fun release() = parked?.run()
    }

    private val viewModels = mutableListOf<TonaAppViewModel>()

    @After
    fun tearDown() {
        viewModels.forEach { vm ->
            val job = vm.cancelForTest() ?: return@forEach
            val deadline = System.nanoTime() + 5_000L * 1_000_000L
            while (!job.isCompleted && System.nanoTime() < deadline) {
                ShadowLooper.idleMainLooper()
                Thread.sleep(10L)
            }
        }
        viewModels.clear()
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    private fun isSecure(flags: Int) = (flags and WindowManager.LayoutParams.FLAG_SECURE) != 0

    @Test
    fun revocationDuringStartupKeepsFlagSecureWhileTheLockIsOn() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val graph = TonaAppGraph.get(app)
        graph.sessionStore.setBiometricEnabled(true)

        val ctrl = Robolectric.buildActivity(MainActivity::class.java).setup()
        try {
            assertTrue("before the revocation", isSecure(ctrl.get().window.attributes.flags))

            // A revoked session ends the initialization with the state of the revocation, not the bootstrap state.
            graph.sessionStore.notifyAuthRevoked()
            val vm = ViewModelProvider(ctrl.get())[TonaAppViewModel::class.java]
            viewModels += vm
            val deadline = System.nanoTime() + 30_000L * 1_000_000L
            while (vm.state.value.isInitializing && System.nanoTime() < deadline) {
                ShadowLooper.idleMainLooper()
                Thread.sleep(10L)
            }
            ShadowLooper.idleMainLooper()
            assertFalse("initialization did not end", vm.state.value.isInitializing)
            assertTrue("the state must keep the stored lock setting", vm.state.value.biometricEnabled)
            assertTrue("after the revocation", isSecure(ctrl.get().window.attributes.flags))
        } finally {
            ctrl.pause().stop().destroy()
        }
    }

    @Test
    fun revocationBeforeTheBootstrapFinishedKeepsTheStoredLockSetting() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val prefs = app.getSharedPreferences("a1556_ui_${System.nanoTime()}", Context.MODE_PRIVATE)
        prefs.edit().clear().commit()
        val io = ParkFirstTask()
        try {
            val store = SessionStore(securePrefs = null, uiPrefs = prefs, keystoreUnavailable = false, ioDispatcher = io)
            store.setBiometricEnabled(true)
            val connectivity = StaticConnectivityObserver(true)
            val engine = SyncEngine(OfflineWorkspaceStore(tempFolder.newFolder("a1556_ws"), coalesceDelayMs = 0L), connectivity)
            val vm = TonaAppViewModel(app, store, connectivity, engine, enableNsdDiscovery = false)
            viewModels += vm
            assertTrue(vm.state.value.isInitializing)

            store.notifyAuthRevoked()
            val deadline = System.nanoTime() + 30_000L * 1_000_000L
            while (vm.state.value.isInitializing && System.nanoTime() < deadline) {
                ShadowLooper.idleMainLooper()
                Thread.sleep(10L)
            }
            ShadowLooper.idleMainLooper()
            assertFalse("the revocation did not end the initialization", vm.state.value.isInitializing)
            // MainActivity applies FLAG_SECURE from this field once the initialization has ended.
            assertTrue("the state must keep the stored lock setting", vm.state.value.biometricEnabled)
        } finally {
            io.release()
            prefs.edit().clear().commit()
        }
    }
}
