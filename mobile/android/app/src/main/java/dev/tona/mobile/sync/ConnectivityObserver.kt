// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

interface ConnectivityObserver {
    val isOnline: StateFlow<Boolean>

    fun setOfflineOverride(offline: Boolean?)

    fun stop()
}

class AndroidConnectivityObserver(context: Context) : ConnectivityObserver {
    private val appContext = context.applicationContext
    private val cm = appContext.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
    private var networkOnline: Boolean = queryCurrentOnline()
    private var overrideOffline: Boolean? = null

    private val _isOnline = MutableStateFlow(networkOnline)
    override val isOnline: StateFlow<Boolean> = _isOnline.asStateFlow()

    private val callback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            networkOnline = true
            publish()
        }

        override fun onLost(network: Network) {
            networkOnline = queryCurrentOnline()
            publish()
        }

        override fun onCapabilitiesChanged(network: Network, caps: NetworkCapabilities) {
            networkOnline = caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
            publish()
        }
    }

    init {
        runCatching { cm?.registerDefaultNetworkCallback(callback) }
    }

    override fun setOfflineOverride(offline: Boolean?) {
        overrideOffline = offline
        publish()
    }

    override fun stop() {
        runCatching { cm?.unregisterNetworkCallback(callback) }
    }

    private fun publish() {
        val effective = when (overrideOffline) {
            true -> false
            false -> true
            null -> networkOnline
        }
        _isOnline.value = effective
    }

    private fun queryCurrentOnline(): Boolean = runCatching {
        val active = cm?.activeNetwork ?: return true
        val caps = cm.getNetworkCapabilities(active) ?: return true
        caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
    }.getOrDefault(true)
}

class StaticConnectivityObserver(initialOnline: Boolean = true) : ConnectivityObserver {
    private val _isOnline = MutableStateFlow(initialOnline)
    override val isOnline: StateFlow<Boolean> = _isOnline.asStateFlow()

    override fun setOfflineOverride(offline: Boolean?) {
        _isOnline.value = when (offline) {
            true -> false
            false -> true
            null -> true
        }
    }

    override fun stop() = Unit
}
