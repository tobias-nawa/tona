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

class AndroidConnectivityObserver internal constructor(
    private val cm: ConnectivityManager?,
    registerCallback: Boolean = true,
) : ConnectivityObserver {
    constructor(context: Context) : this(
        cm = context.applicationContext.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager,
        registerCallback = true,
    )

    @Volatile
    private var networkOnline: Boolean = queryCurrentOnline()

    @Volatile
    private var overrideOffline: Boolean? = null

    private val _isOnline = MutableStateFlow(networkOnline)
    override val isOnline: StateFlow<Boolean> = _isOnline.asStateFlow()

    internal val callback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            networkOnline = runCatching {
                cm?.getNetworkCapabilities(network)?.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
            }.getOrNull() ?: true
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
        if (registerCallback) {
            runCatching { cm?.registerDefaultNetworkCallback(callback) }
        }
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

    internal fun queryCurrentOnline(): Boolean {
        val manager = cm ?: return true
        return runCatching {
            val active = manager.activeNetwork ?: return false
            val caps = manager.getNetworkCapabilities(active) ?: return false
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        }.getOrDefault(false)
    }
}

class StaticConnectivityObserver(private val initialOnline: Boolean = true) : ConnectivityObserver {
    private val _isOnline = MutableStateFlow(initialOnline)
    override val isOnline: StateFlow<Boolean> = _isOnline.asStateFlow()

    override fun setOfflineOverride(offline: Boolean?) {
        _isOnline.value = when (offline) {
            true -> false
            false -> true
            null -> initialOnline
        }
    }

    override fun stop() = Unit
}
