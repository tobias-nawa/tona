// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import java.util.concurrent.atomic.AtomicReference

internal sealed interface ShareBatchResult {
    data object AllUploaded : ShareBatchResult

    data class QueuedRemainder(val uploadedCount: Int, val queuedCount: Int) : ShareBatchResult

    data class Failed(
        val uploadedCount: Int,
        val code: Int,
        val message: String,
        val authRevoked: Boolean = code == 401,
    ) : ShareBatchResult
}

internal sealed interface OfflineQueueOutcome {
    data class Queued(val count: Int) : OfflineQueueOutcome

    data object SessionMismatch : OfflineQueueOutcome

    data class Failed(val message: String, val queuedCount: Int = 0) : OfflineQueueOutcome
}

internal data class OfflineQueueTarget(
    val sessionStore: SessionStore,
    val syncEngine: SyncEngine,
    val baseUrl: String,
    val deviceId: String?,
    val syncGen: Long,
)

/**
 * Uploads shared items sequentially. If item `i` fails with a transient error, ONLY the
 * un-uploaded remainder (`items.subList(i, items.size)`) is queued offline so already-uploaded
 * files are never duplicated. Auth and permanent client errors (`400`, `401`, `403`, `413`, `415`,
 * `422`, and `409` idempotency conflicts) fail immediately without queueing offline. [CancellationException] always propagates.
 */
internal object ShareBatchUploader {
    internal val NON_QUEUEABLE_HTTP_CODES = setOf(400, 401, 403, 409, 413, 415, 422)

    fun buildClient(
        session: StoredSession,
        sessionStore: SessionStore,
        syncEngine: SyncEngine,
        stringProvider: (Int) -> String = { "" },
        onRevoked: () -> Unit = {},
    ): TonaClient {
        val clientRef = AtomicReference<TonaClient?>(null)
        val expectedDeviceId = AtomicReference<String?>(session.deviceId)
        val expectedDeviceToken = AtomicReference<String?>(session.deviceToken)
        val client = TonaClient(
            baseUrl = session.baseUrl,
            cookieHeader = session.cookieHeader,
            deviceToken = session.deviceToken,
            deviceId = session.deviceId,
            onSessionRefreshed = { auth ->
                val self = clientRef.get()
                if (self != null && !self.isDetached()) {
                    val nextToken = auth.deviceToken ?: expectedDeviceToken.get()
                    val nextId = auth.deviceId ?: expectedDeviceId.get()
                    val updated = session.copy(
                        cookieHeader = auth.cookieHeader,
                        deviceToken = nextToken,
                        deviceId = nextId,
                        tokenlessLan = session.tokenlessLan && auth.cookieHeader.isBlank() && nextToken == null,
                    )
                    if (sessionStore.saveSessionIfMatching(updated, session.baseUrl, expectedDeviceId.get())) {
                        expectedDeviceId.set(nextId)
                        expectedDeviceToken.set(nextToken)
                    }
                }
            },
            onAuthRevoked = {
                val self = clientRef.get()
                if (self != null && !self.isDetached()) {
                    val devId = self.lastKnownDeviceId() ?: expectedDeviceId.get()
                    val devToken = self.lastKnownDeviceToken()
                    val cleared = sessionStore.clearSessionIfMatching(session.baseUrl, devId, expectedDeviceToken = devToken)
                    if (cleared) {
                        syncEngine.attachTransport(null)
                        runBlocking { syncEngine.clearLocalWorkspace() }
                        sessionStore.notifyAuthRevoked()
                        onRevoked()
                    }
                }
            },
        )
        client.stringProvider = stringProvider
        client.sessionStore = sessionStore
        client.tokenlessLan = session.tokenlessLan
        clientRef.set(client)
        return client
    }

    suspend fun wipeSessionAndWorkspace(
        sessionStore: SessionStore,
        syncEngine: SyncEngine,
        expectedSession: StoredSession? = null,
        onRevoked: () -> Unit = {},
    ) {
        if (expectedSession != null) {
            val cleared = sessionStore.clearSessionIfMatchingAsync(
                expectedBaseUrl = expectedSession.baseUrl,
                expectedDeviceId = expectedSession.deviceId,
                expectedDeviceToken = expectedSession.deviceToken,
            )
            if (!cleared && sessionStore.loadSessionAsync() != null) {
                return
            }
        } else {
            sessionStore.clearSessionAsync()
        }
        syncEngine.attachTransport(null)
        syncEngine.clearLocalWorkspace()
        sessionStore.notifyAuthRevoked()
        onRevoked()
    }

    suspend fun <T> uploadWithOfflineFallback(
        items: List<T>,
        uploadItem: suspend (T) -> Unit,
        queueOffline: suspend (List<T>) -> OfflineQueueOutcome,
        onAuthRevoked: suspend () -> Unit = {},
        onItemSettled: (T) -> Unit = {},
    ): ShareBatchResult {
        var failedAt = -1
        for (idx in items.indices) {
            try {
                uploadItem(items[idx])
                onItemSettled(items[idx])
            } catch (e: CancellationException) {
                throw e
            } catch (e: TonaApiException) {
                val revoked = e.code == 401 && e.isAuthRevoked
                if (revoked) {
                    onAuthRevoked()
                }
                if (e.code in NON_QUEUEABLE_HTTP_CODES) {
                    return ShareBatchResult.Failed(
                        uploadedCount = idx,
                        code = e.code,
                        message = e.message.orEmpty().ifBlank { "HTTP ${e.code}" },
                        authRevoked = revoked,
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
        val queueOutcome = queueOffline(remainder)
        val queuedCount = when (queueOutcome) {
            is OfflineQueueOutcome.Queued -> queueOutcome.count
            is OfflineQueueOutcome.Failed -> queueOutcome.queuedCount
            OfflineQueueOutcome.SessionMismatch -> 0
        }.coerceIn(0, remainder.size)
        for (offset in 0 until queuedCount) {
            onItemSettled(remainder[offset])
        }
        return mapOfflineQueueOutcome(queueOutcome, remainder.size, uploadedPrefix = failedAt)
    }

    suspend fun queueItemsOffline(
        target: OfflineQueueTarget,
        items: List<PendingShareItem>,
        onItemSettled: (PendingShareItem) -> Unit = {},
    ): OfflineQueueOutcome {
        var queuedCount = 0
        for (item in items) {
            if (!target.sessionStore.matchesSession(target.baseUrl, target.deviceId)) {
                return OfflineQueueOutcome.SessionMismatch
            }
            val result = suspendRunCatching {
                target.syncEngine.queueUploadFile(
                    filename = item.filename,
                    mimeType = item.mimeType,
                    sourceFile = item.spooledFile,
                    idempotencyKey = item.idempotencyKey,
                    suggestedFolder = item.suggestedFolder,
                    expectedGeneration = target.syncGen,
                )
            }
            val err = result.exceptionOrNull()
            if (err != null) {
                return OfflineQueueOutcome.Failed(err.message.orEmpty(), queuedCount = queuedCount)
            }
            if (result.getOrNull() == null) {
                return OfflineQueueOutcome.SessionMismatch
            }
            queuedCount += 1
            onItemSettled(item)
        }
        return OfflineQueueOutcome.Queued(queuedCount)
    }

    internal fun mapOfflineQueueOutcome(
        outcome: OfflineQueueOutcome,
        expectedCount: Int,
        uploadedPrefix: Int = 0,
    ): ShareBatchResult = when (outcome) {
        is OfflineQueueOutcome.Queued -> {
            if (outcome.count >= expectedCount) {
                ShareBatchResult.QueuedRemainder(uploadedCount = uploadedPrefix, queuedCount = outcome.count)
            } else {
                ShareBatchResult.Failed(uploadedCount = uploadedPrefix + outcome.count, code = 0, message = "")
            }
        }
        OfflineQueueOutcome.SessionMismatch -> ShareBatchResult.Failed(uploadedCount = uploadedPrefix, code = 401, message = "")
        is OfflineQueueOutcome.Failed -> ShareBatchResult.Failed(
            uploadedCount = uploadedPrefix + outcome.queuedCount,
            code = 0,
            message = outcome.message,
        )
    }
}
