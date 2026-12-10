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

        fun emitCurrent() {
            val snapshot = synchronized(foundLock) { found.values.toList() }
            trySend(snapshot)
        }

        val listener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) = Unit

            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                if (!serviceInfo.serviceType.contains("_tona")) return
                resolveService(nsdManager, serviceInfo, executor) { server ->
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

            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {
                runCatching { nsdManager.stopServiceDiscovery(this) }
            }
        }

        runCatching {
            nsdManager.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, listener)
        }

        awaitClose {
            runCatching { nsdManager.stopServiceDiscovery(listener) }
            executor.shutdownNow()
        }
    }

    @Suppress("DEPRECATION")
    private fun resolveService(
        nsdManager: NsdManager,
        serviceInfo: NsdServiceInfo,
        executor: java.util.concurrent.Executor,
        onResolved: (DiscoveredServer) -> Unit,
    ) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val callback = object : NsdManager.ServiceInfoCallback {
                override fun onServiceInfoCallbackRegistrationFailed(errorCode: Int) = Unit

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
                    runCatching { nsdManager.unregisterServiceInfoCallback(this) }
                }

                override fun onServiceLost() = Unit

                override fun onServiceInfoCallbackUnregistered() = Unit
            }
            runCatching { nsdManager.registerServiceInfoCallback(serviceInfo, executor, callback) }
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
