// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch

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
    private var sessionJob = SupervisorJob(scope.coroutineContext[Job])
    private val resetCallbacks = mutableListOf<() -> Unit>()

    fun registerSessionReset(callback: () -> Unit) {
        synchronized(sessionLock) { resetCallbacks += callback }
    }

    fun str(resId: Int): String = stringProvider(resId)

    fun launchSession(block: suspend () -> Unit): Job {
        val parent = synchronized(sessionLock) { sessionJob }
        return scope.launch(parent) { block() }
    }

    fun cancelSessionJobs() {
        val callbacks: List<() -> Unit>
        synchronized(sessionLock) {
            sessionJob.cancel()
            sessionJob = SupervisorJob(scope.coroutineContext[Job])
            callbacks = resetCallbacks.toList()
        }
        callbacks.forEach { it() }
        streamingText.value = ""
        docPreview.value = null
    }
}
