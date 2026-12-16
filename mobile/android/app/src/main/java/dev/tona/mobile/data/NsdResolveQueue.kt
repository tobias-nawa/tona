// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo

/**
 * Runs legacy (below API 34) `NsdManager.resolveService` calls one at a time. Those releases
 * accept a single active resolve per client and fail the rest with FAILURE_ALREADY_ACTIVE, so
 * with two servers on the network the second one would silently never appear.
 */
internal class NsdResolveQueue(
    private val startResolve: (NsdServiceInfo, NsdManager.ResolveListener) -> Unit,
    private val schedule: (delayMs: Long, task: () -> Unit) -> Unit,
    private val isClosed: () -> Boolean,
    private val onResolved: (NsdServiceInfo) -> Unit,
) {
    private class Entry(val info: NsdServiceInfo, val attempts: Int)

    private val lock = Any()
    private val pending = ArrayDeque<Entry>()
    private var busy = false

    fun enqueue(info: NsdServiceInfo) = enqueue(Entry(info, 0))

    private fun enqueue(entry: Entry) {
        synchronized(lock) { pending.addLast(entry) }
        pump()
    }

    private fun pump() {
        val entry = synchronized(lock) {
            if (busy || pending.isEmpty() || isClosed()) return
            busy = true
            pending.removeFirst()
        }
        val listener = object : NsdManager.ResolveListener {
            override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) = fail(entry)

            override fun onServiceResolved(info: NsdServiceInfo) {
                finish()
                onResolved(info)
            }
        }
        if (runCatching { startResolve(entry.info, listener) }.isFailure) fail(entry)
    }

    private fun fail(entry: Entry) {
        if (entry.attempts < MAX_RETRIES && !isClosed()) {
            val next = Entry(entry.info, entry.attempts + 1)
            schedule(BACKOFF_BASE_MS shl entry.attempts) { enqueue(next) }
        }
        finish()
    }

    private fun finish() {
        synchronized(lock) { busy = false }
        pump()
    }

    companion object {
        // Bounded: three retries at 0.5 s, 1 s, 2 s cover a busy NsdManager without hammering it.
        internal const val MAX_RETRIES = 3
        internal const val BACKOFF_BASE_MS = 500L
    }
}
