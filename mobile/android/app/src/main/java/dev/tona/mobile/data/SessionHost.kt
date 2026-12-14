// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicLong

/**
 * Shared state and session-scoped coroutine lifecycle host composed by [TonaAppViewModel]
 * and injected into its feature-scoped coordinators.
 */
internal class SessionHost(
    val scope: CoroutineScope,
    val state: MutableStateFlow<TonaUiState>,
    val streamingText: MutableStateFlow<String>,
    val docPreview: MutableStateFlow<DocumentPreviewData?>,
    private val stringProvider: (Int) -> String,
    val pairedBannerOf: (String, String) -> String,
) {
    @Volatile
    var client: TonaClient? = null

    private val sessionLock = Any()
    private val _sessionGeneration = AtomicLong(0L)
    private var sessionJob = SupervisorJob(scope.coroutineContext[Job])
    private val resetCallbacks = mutableListOf<() -> Unit>()

    val sessionGeneration: Long
        get() = _sessionGeneration.get()

    fun registerSessionReset(callback: () -> Unit) {
        synchronized(sessionLock) { resetCallbacks += callback }
    }

    fun str(resId: Int): String = stringProvider(resId)

    fun replaceClient(next: TonaClient?): TonaClient? {
        val previous = synchronized(sessionLock) {
            val prev = client
            client = next
            prev
        }
        if (previous != null && previous !== next) {
            previous.detach()
        }
        return previous
    }

    fun isCurrentSession(generation: Long, expectedClient: TonaClient? = null): Boolean {
        if (_sessionGeneration.get() != generation) return false
        if (expectedClient != null && (client !== expectedClient || expectedClient.isDetached())) {
            return false
        }
        return true
    }

    fun launchSession(block: suspend () -> Unit): Job {
        val parent = synchronized(sessionLock) { sessionJob }
        return scope.launch(parent) { block() }
    }

    fun cancelSessionJobs() {
        val callbacks: List<() -> Unit>
        synchronized(sessionLock) {
            _sessionGeneration.incrementAndGet()
            sessionJob.cancel()
            sessionJob = SupervisorJob(scope.coroutineContext[Job])
            callbacks = resetCallbacks.toList()
        }
        callbacks.forEach { it() }
        streamingText.value = ""
        docPreview.value = null
    }
}
