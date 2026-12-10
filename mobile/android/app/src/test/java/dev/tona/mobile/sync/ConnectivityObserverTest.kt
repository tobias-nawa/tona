// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import android.app.Application
import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.TonaAppGraph
import org.junit.After
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowNetworkCapabilities

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class ConnectivityObserverTest {

    @After
    fun tearDown() {
        TonaAppGraph.resetForTest()
    }

    // MOB-P0-04: Airplane mode (activeNetwork == null) and missing capabilities must report offline.
    @Test
    fun reportsOfflineInAirplaneModeAndWhenCapabilitiesAreMissing() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val cm = app.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val shadowCm = shadowOf(cm)

        // Unit-test fallback when ConnectivityManager is absent remains online.
        val nullCmObserver = AndroidConnectivityObserver(cm = null, registerCallback = false)
        assertTrue(nullCmObserver.isOnline.value)

        // Active network with NET_CAPABILITY_INTERNET reports online.
        val active = cm.activeNetwork
        assertNotNull("Robolectric should provide a default active network", active)
        val internetCaps = ShadowNetworkCapabilities.newInstance()
        shadowOf(internetCaps).addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        shadowCm.setNetworkCapabilities(active, internetCaps)
        val onlineObserver = AndroidConnectivityObserver(cm = cm, registerCallback = false)
        assertTrue(onlineObserver.isOnline.value)

        // Network capabilities without NET_CAPABILITY_INTERNET report offline.
        val noInternetCaps = ShadowNetworkCapabilities.newInstance()
        shadowCm.setNetworkCapabilities(active, noInternetCaps)
        val noInternetObserver = AndroidConnectivityObserver(cm = cm, registerCallback = false)
        assertFalse("Network without NET_CAPABILITY_INTERNET must report offline", noInternetObserver.isOnline.value)

        // Missing capabilities (getNetworkCapabilities == null) reports offline.
        shadowCm.setNetworkCapabilities(active, null)
        val nullCapsObserver = AndroidConnectivityObserver(cm = cm, registerCallback = false)
        assertFalse("Null capabilities must report offline", nullCapsObserver.isOnline.value)

        // onLost transitions observer offline when capabilities are gone.
        onlineObserver.callback.onLost(active!!)
        assertFalse("onLost must transition observer offline", onlineObserver.isOnline.value)

        // Airplane mode: activeNetwork == null must report offline (false).
        shadowCm.setDefaultNetworkActive(false)
        shadowCm.setActiveNetworkInfo(null)
        shadowCm.clearAllNetworks()
        val airplaneObserver = AndroidConnectivityObserver(cm = cm, registerCallback = false)
        assertFalse("Airplane mode (activeNetwork == null) must report offline", airplaneObserver.isOnline.value)
    }

    // MOB-P0-03: Application-scoped TonaAppGraph shares a single OfflineWorkspaceStore and SyncEngine.
    @Test
    fun appGraphSharesSingleStoreAndSyncEngineAcrossCallers() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val first = TonaAppGraph.get(app)
        val second = TonaAppGraph.get(app)
        assertSame(first, second)
        assertSame(first.offlineStore, second.offlineStore)
        assertSame(first.syncEngine, second.syncEngine)
        assertSame(first.sessionStore, second.sessionStore)
    }
}
