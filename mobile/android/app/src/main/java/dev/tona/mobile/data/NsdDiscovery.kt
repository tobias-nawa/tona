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
import java.net.Inet4Address
import java.net.Inet6Address
import java.net.InetAddress
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

object NsdDiscovery {
    const val SERVICE_TYPE = "_tona._tcp."

    internal class CallbackRegistry<T : Any> {
        private val activeCallbacks = LinkedHashSet<T>()
        private var closed = false

        fun isClosed(): Boolean = synchronized(activeCallbacks) { closed }

        fun register(
            callback: T,
            registerAction: () -> Unit,
            unregisterAction: (T) -> Unit,
        ): Boolean {
            val added = synchronized(activeCallbacks) {
                if (closed) return false
                activeCallbacks.add(callback)
                true
            }
            if (!added) return false
            val ok = runCatching(registerAction).isSuccess
            if (!ok) {
                synchronized(activeCallbacks) { activeCallbacks.remove(callback) }
                return false
            }
            val closedWhileRegistering = synchronized(activeCallbacks) {
                if (closed) {
                    activeCallbacks.remove(callback)
                    true
                } else {
                    false
                }
            }
            if (closedWhileRegistering) {
                runCatching { unregisterAction(callback) }
                return false
            }
            return true
        }

        fun remove(callback: T) {
            synchronized(activeCallbacks) { activeCallbacks.remove(callback) }
        }

        fun closeAndDrain(
            stopDiscovery: () -> Unit,
            unregisterCallback: (T) -> Unit,
            shutdownExecutor: () -> Unit,
        ) {
            runCatching(stopDiscovery)
            val pending = synchronized(activeCallbacks) {
                closed = true
                val copy = activeCallbacks.toList()
                activeCallbacks.clear()
                copy
            }
            for (cb in pending) {
                runCatching { unregisterCallback(cb) }
            }
            shutdownExecutor()
        }
    }

    fun discoverServers(context: Context): Flow<List<DiscoveredServer>> = callbackFlow {
        val nsdManager = context.applicationContext.getSystemService(Context.NSD_SERVICE) as? NsdManager
        if (nsdManager == null) {
            trySend(emptyList())
            close()
            return@callbackFlow
        }
        val executor = Executors.newSingleThreadScheduledExecutor()
        val foundLock = Any()
        val found = LinkedHashMap<String, DiscoveredServer>()
        val registry = CallbackRegistry<Any>()

        fun emitCurrent() {
            val snapshot = synchronized(foundLock) { found.values.toList() }
            trySend(snapshot)
        }

        fun publish(server: DiscoveredServer) {
            if (registry.isClosed()) return
            synchronized(foundLock) { found[server.hostLabel] = server }
            emitCurrent()
        }

        val legacyQueue = NsdResolveQueue(
            startResolve = { info, cb -> @Suppress("DEPRECATION") nsdManager.resolveService(info, cb) },
            schedule = { delayMs, task ->
                runCatching { executor.schedule(task, delayMs, TimeUnit.MILLISECONDS) }
            },
            isClosed = registry::isClosed,
            onResolved = { info -> legacyServer(info)?.let(::publish) },
        )

        val listener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) = Unit

            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                if (registry.isClosed() || !serviceInfo.serviceType.contains("_tona")) return
                resolveService(nsdManager, serviceInfo, executor, registry, legacyQueue, ::publish)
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
            registry.closeAndDrain(
                stopDiscovery = { nsdManager.stopServiceDiscovery(listener) },
                unregisterCallback = { item -> unregisterCallbackItem(nsdManager, item) },
                shutdownExecutor = { executor.shutdownNow() },
            )
        }
    }

    private fun unregisterCallbackItem(nsdManager: NsdManager, item: Any) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return
        val cb = item as? NsdManager.ServiceInfoCallback ?: return
        nsdManager.unregisterServiceInfoCallback(cb)
    }

    private fun resolveService(
        nsdManager: NsdManager,
        serviceInfo: NsdServiceInfo,
        executor: Executor,
        registry: CallbackRegistry<Any>,
        legacyQueue: NsdResolveQueue,
        onResolved: (DiscoveredServer) -> Unit,
    ) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val callback = object : NsdManager.ServiceInfoCallback {
                override fun onServiceInfoCallbackRegistrationFailed(errorCode: Int) {
                    registry.remove(this)
                }

                override fun onServiceUpdated(info: NsdServiceInfo) {
                    val host = selectBestHost(info.hostAddresses) ?: return
                    val port = info.port.takeIf { it > 0 } ?: 8667
                    onResolved(
                        DiscoveredServer(
                            name = info.serviceName.ifBlank { "Tona Server" },
                            host = host,
                            port = port,
                            transport = "LAN",
                        ),
                    )
                    registry.remove(this)
                    runCatching { nsdManager.unregisterServiceInfoCallback(this) }
                }

                override fun onServiceLost() = Unit

                override fun onServiceInfoCallbackUnregistered() {
                    registry.remove(this)
                }
            }
            registry.register(
                callback = callback,
                registerAction = { nsdManager.registerServiceInfoCallback(serviceInfo, executor, callback) },
                unregisterAction = { cb -> unregisterCallbackItem(nsdManager, cb) },
            )
            return
        }
        if (registry.isClosed()) return
        legacyQueue.enqueue(serviceInfo)
    }

    internal fun legacyServer(info: NsdServiceInfo): DiscoveredServer? {
        val host = selectBestHost(listOfNotNull(info.host)) ?: return null
        val port = info.port.takeIf { it > 0 } ?: 8667
        return DiscoveredServer(
            name = info.serviceName.ifBlank { "Tona Server" },
            host = host,
            port = port,
            transport = "LAN",
        )
    }

    internal fun selectBestHost(addresses: List<InetAddress>): String? {
        val chosen = addresses.firstOrNull { it is Inet4Address && !it.hostAddress.isNullOrBlank() }
            ?: addresses.firstOrNull { it is Inet6Address && !it.isLinkLocalAddress && !it.hostAddress.isNullOrBlank() }
            ?: addresses.firstOrNull { !it.hostAddress.isNullOrBlank() }
            ?: return null
        return stripScopeZone(chosen.hostAddress.orEmpty()).ifBlank { null }
    }

    internal fun stripScopeZone(rawHost: String): String =
        rawHost.trim().trim('[', ']').substringBefore('%')
}
