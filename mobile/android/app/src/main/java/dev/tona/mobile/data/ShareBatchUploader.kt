// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking

internal sealed interface ShareBatchResult {
    data object AllUploaded : ShareBatchResult

    data class QueuedRemainder(val uploadedCount: Int, val queuedCount: Int) : ShareBatchResult

    data class Failed(val uploadedCount: Int, val code: Int, val message: String) : ShareBatchResult
}

/**
 * Uploads shared items sequentially. If item `i` fails with a transient error, ONLY the
 * un-uploaded remainder (`items.subList(i, items.size)`) is queued offline so already-uploaded
 * files are never duplicated. Auth and permanent client errors (`400`, `401`, `403`, `413`, `415`,
 * `422`) fail immediately without queueing offline. [CancellationException] always propagates.
 */
internal object ShareBatchUploader {
    internal val NON_QUEUEABLE_HTTP_CODES = setOf(400, 401, 403, 413, 415, 422)

    fun buildClient(
        session: StoredSession,
        sessionStore: SessionStore,
        syncEngine: SyncEngine,
        stringProvider: (Int) -> String = { "" },
        onRevoked: () -> Unit = {},
    ): TonaClient = TonaClient(
        baseUrl = session.baseUrl,
        cookieHeader = session.cookieHeader,
        deviceToken = session.deviceToken,
        deviceId = session.deviceId,
        onSessionRefreshed = { auth ->
            sessionStore.saveSession(
                session.copy(
                    cookieHeader = auth.cookieHeader,
                    deviceToken = auth.deviceToken ?: session.deviceToken,
                    deviceId = auth.deviceId ?: session.deviceId,
                ),
            )
        },
        onAuthRevoked = {
            sessionStore.clearSession()
            syncEngine.attachTransport(null)
            runBlocking { syncEngine.clearLocalWorkspace() }
            sessionStore.notifyAuthRevoked()
            onRevoked()
        },
    ).also { it.stringProvider = stringProvider }

    suspend fun wipeSessionAndWorkspace(
        sessionStore: SessionStore,
        syncEngine: SyncEngine,
        onRevoked: () -> Unit = {},
    ) {
        sessionStore.clearSessionAsync()
        syncEngine.attachTransport(null)
        syncEngine.clearLocalWorkspace()
        sessionStore.notifyAuthRevoked()
        onRevoked()
    }

    suspend fun <T> uploadWithOfflineFallback(
        items: List<T>,
        uploadItem: suspend (T) -> Unit,
        queueOffline: suspend (List<T>) -> Unit,
        onAuthRevoked: suspend () -> Unit = {},
    ): ShareBatchResult {
        var failedAt = -1
        for (idx in items.indices) {
            try {
                uploadItem(items[idx])
            } catch (e: CancellationException) {
                throw e
            } catch (e: TonaApiException) {
                if (e.code == 401 || e.code == 403) {
                    onAuthRevoked()
                }
                if (e.code in NON_QUEUEABLE_HTTP_CODES) {
                    return ShareBatchResult.Failed(
                        uploadedCount = idx,
                        code = e.code,
                        message = e.message.orEmpty().ifBlank { "HTTP ${e.code}" },
                    )
                }
                failedAt = idx
                break
            } catch (_: Exception) {
                failedAt = idx
                break
            }
        }
        if (failedAt < 0) {
            return ShareBatchResult.AllUploaded
        }
        val remainder = items.subList(failedAt, items.size)
        queueOffline(remainder)
        return ShareBatchResult.QueuedRemainder(uploadedCount = failedAt, queuedCount = remainder.size)
    }
}
