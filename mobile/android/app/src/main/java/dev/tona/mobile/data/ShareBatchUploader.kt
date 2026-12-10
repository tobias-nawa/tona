// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import kotlinx.coroutines.CancellationException

internal sealed interface ShareBatchResult {
    data object AllUploaded : ShareBatchResult

    data class QueuedRemainder(val uploadedCount: Int, val queuedCount: Int) : ShareBatchResult
}

/**
 * Uploads shared items sequentially. If item `i` fails with a non-cancellation error, ONLY the
 * un-uploaded remainder (`items.subList(i, items.size)`) is queued offline so already-uploaded
 * files are never duplicated. [CancellationException] always propagates immediately.
 */
internal object ShareBatchUploader {
    suspend fun <T> uploadWithOfflineFallback(
        items: List<T>,
        uploadItem: suspend (T) -> Unit,
        queueOffline: suspend (List<T>) -> Unit,
    ): ShareBatchResult {
        var failedAt = -1
        for (idx in items.indices) {
            try {
                uploadItem(items[idx])
            } catch (e: CancellationException) {
                throw e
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
