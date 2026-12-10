// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.os.Build
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import java.util.Collections
import java.util.concurrent.Executor
import java.util.concurrent.Executors

object NsdDiscovery {
    const val SERVICE_TYPE = "_tona._tcp."

    fun discoverServers(context: Context): Flow<List<DiscoveredServer>> = callbackFlow {
        val nsdManager = context.applicationContext.getSystemService(Context.NSD_SERVICE) as? NsdManager
        if (nsdManager == null) {
            trySend(emptyList())
            close()
            return@callbackFlow
        }
        val executor = Executors.newSingleThreadExecutor()
        val foundLock = Any()
        val found = LinkedHashMap<String, DiscoveredServer>()
        val activeCallbacks: MutableSet<Any> = Collections.synchronizedSet(LinkedHashSet())

        fun emitCurrent() {
            val snapshot = synchronized(foundLock) { found.values.toList() }
            trySend(snapshot)
        }

        val listener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) = Unit

            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                if (!serviceInfo.serviceType.contains("_tona")) return
                resolveService(nsdManager, serviceInfo, executor, activeCallbacks) { server ->
                    synchronized(foundLock) {
                        found[server.hostLabel] = server
                    }
                    emitCurrent()
                }
            }

            override fun onServiceLost(serviceInfo: NsdServiceInfo) {
                synchronized(foundLock) {
                    found.values.removeAll { it.name == serviceInfo.serviceName }
                }
                emitCurrent()
            }

            override fun onDiscoveryStopped(serviceType: String) = Unit

            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                runCatching { nsdManager.stopServiceDiscovery(this) }
            }

            // Do not call stopServiceDiscovery recursively when stopping has already failed.
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) = Unit
        }

        runCatching {
            nsdManager.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, listener)
        }

        awaitClose {
            unregisterActiveCallbacks(nsdManager, activeCallbacks)
            runCatching { nsdManager.stopServiceDiscovery(listener) }
            executor.shutdownNow()
        }
    }

    private fun unregisterActiveCallbacks(nsdManager: NsdManager, activeCallbacks: MutableSet<Any>) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return
        val pending = synchronized(activeCallbacks) {
            val copy = activeCallbacks.toList()
            activeCallbacks.clear()
            copy
        }
        for (item in pending) {
            val cb = item as? NsdManager.ServiceInfoCallback ?: continue
            runCatching { nsdManager.unregisterServiceInfoCallback(cb) }
        }
    }

    @Suppress("DEPRECATION")
    private fun resolveService(
        nsdManager: NsdManager,
        serviceInfo: NsdServiceInfo,
        executor: Executor,
        activeCallbacks: MutableSet<Any>,
        onResolved: (DiscoveredServer) -> Unit,
    ) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val callback = object : NsdManager.ServiceInfoCallback {
                override fun onServiceInfoCallbackRegistrationFailed(errorCode: Int) {
                    activeCallbacks.remove(this)
                }

                override fun onServiceUpdated(info: NsdServiceInfo) {
                    val host = info.hostAddresses.firstOrNull()?.hostAddress ?: return
                    val port = info.port.takeIf { it > 0 } ?: 8667
                    onResolved(
                        DiscoveredServer(
                            name = info.serviceName.ifBlank { "Tona Server" },
                            host = host,
                            port = port,
                            transport = "LAN",
                        ),
                    )
                    activeCallbacks.remove(this)
                    runCatching { nsdManager.unregisterServiceInfoCallback(this) }
                }

                override fun onServiceLost() = Unit

                override fun onServiceInfoCallbackUnregistered() {
                    activeCallbacks.remove(this)
                }
            }
            activeCallbacks.add(callback)
            val registered = runCatching {
                nsdManager.registerServiceInfoCallback(serviceInfo, executor, callback)
            }.isSuccess
            if (!registered) {
                activeCallbacks.remove(callback)
            }
            return
        }
        nsdManager.resolveService(
            serviceInfo,
            object : NsdManager.ResolveListener {
                override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) = Unit

                override fun onServiceResolved(info: NsdServiceInfo) {
                    val host = info.host?.hostAddress ?: return
                    val port = info.port.takeIf { it > 0 } ?: 8667
                    onResolved(
                        DiscoveredServer(
                            name = info.serviceName.ifBlank { "Tona Server" },
                            host = host,
                            port = port,
                            transport = "LAN",
                        ),
                    )
                }
            },
        )
    }
}
