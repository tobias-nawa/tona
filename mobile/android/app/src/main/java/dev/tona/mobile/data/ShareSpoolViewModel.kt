// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.lifecycle.ViewModel
import java.io.File
import java.util.Collections

/**
 * Retains spooled share payloads across configuration changes (such as screen rotation)
 * so [dev.tona.mobile.ShareReceiverActivity] never re-spools multi-megabyte files or leaks
 * orphaned temp files on recreate, and cleans up all tracked temp files when finished.
 */
internal class ShareSpoolViewModel : ViewModel() {
    @Volatile
    var extracted: Boolean = false
        private set

    @Volatile
    var items: List<PendingShareItem> = emptyList()
        private set

    private val trackedFiles: MutableList<File> = Collections.synchronizedList(mutableListOf())

    fun trackFile(file: File) {
        trackedFiles.add(file)
    }

    fun untrackAndDelete(file: File) {
        trackedFiles.remove(file)
        runCatching { file.delete() }
    }

    fun setExtractedItems(result: List<PendingShareItem>) {
        items = result
        extracted = true
    }

    fun clearAndReset(): Int {
        items = emptyList()
        extracted = false
        return clearTrackedFilesSync()
    }

    fun activeFilePaths(): Set<String> = synchronized(trackedFiles) {
        trackedFiles.map { it.absolutePath }.toSet()
    }

    internal fun clearTrackedFilesSync(): Int {
        val toDelete = synchronized(trackedFiles) {
            val copy = trackedFiles.toList()
            trackedFiles.clear()
            copy
        }
        var deleted = 0
        for (file in toDelete) {
            if (runCatching { file.delete() }.getOrDefault(false)) {
                deleted++
            }
        }
        return deleted
    }

    override fun onCleared() {
        super.onCleared()
        val toDelete = synchronized(trackedFiles) {
            val copy = trackedFiles.toList()
            trackedFiles.clear()
            copy
        }
        if (toDelete.isNotEmpty()) {
            Thread { toDelete.forEach { runCatching { it.delete() } } }.start()
        }
    }

    companion object {
        internal const val DEFAULT_STALE_AGE_MS = 60L * 60L * 1000L

        internal fun pruneStaleSpoolFiles(
            spoolDir: File,
            keepPaths: Set<String> = emptySet(),
            nowMs: Long = System.currentTimeMillis(),
            maxAgeMs: Long = DEFAULT_STALE_AGE_MS,
        ): Int {
            val children = spoolDir.listFiles() ?: return 0
            val cutoff = nowMs - maxAgeMs
            var removed = 0
            for (file in children) {
                if (!file.isFile) continue
                if (file.absolutePath in keepPaths) continue
                if (file.lastModified() <= cutoff && runCatching { file.delete() }.getOrDefault(false)) {
                    removed++
                }
            }
            return removed
        }
    }
}
