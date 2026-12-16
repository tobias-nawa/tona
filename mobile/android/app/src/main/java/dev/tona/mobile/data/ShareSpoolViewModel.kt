// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.lifecycle.ViewModel
import java.io.File
import java.util.Collections
import java.util.UUID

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
    var completed: Boolean = false
        private set

    @Volatile
    var items: List<PendingShareItem> = emptyList()
        private set

    @Volatile
    var skipped: ShareSkipSummary = ShareSkipSummary.NONE
        private set

    /** Own subdirectory name, so another share sheet instance never sees or deletes these files. */
    val spoolId: String = "share-" + UUID.randomUUID().toString()

    private val itemsLock = Any()
    private val trackedFiles: MutableList<File> = Collections.synchronizedList(mutableListOf())

    fun trackFile(file: File) {
        trackedFiles.add(file)
        ShareSpoolRegistry.register(file)
    }

    fun untrackAndDelete(file: File) {
        trackedFiles.remove(file)
        ShareSpoolRegistry.deleteAndRelease(file)
    }

    fun setExtractedItems(result: List<PendingShareItem>, skippedItems: ShareSkipSummary = ShareSkipSummary.NONE) {
        synchronized(itemsLock) {
            items = result
            skipped = skippedItems
            extracted = true
            completed = false
        }
    }

    fun markCompleted() {
        synchronized(itemsLock) {
            completed = true
        }
    }

    fun pruneUploadedItems(count: Int): Pair<List<PendingShareItem>, List<File>> {
        val (remainder, filesToDelete) = synchronized(itemsLock) {
            val current = items
            val safeCount = count.coerceIn(0, current.size)
            if (safeCount == 0) return current to emptyList()
            val uploaded = current.subList(0, safeCount)
            val remaining = current.subList(safeCount, current.size).toList()
            items = remaining
            if (remaining.isEmpty()) {
                completed = true
            }
            remaining to uploaded.map { it.spooledFile }
        }
        untrackPaths(filesToDelete)
        return remainder to filesToDelete
    }

    fun pruneSettledItems(settled: Collection<PendingShareItem>): Pair<List<PendingShareItem>, List<File>> {
        if (settled.isEmpty()) return items to emptyList()
        val settledPaths = settled.map { it.spooledFile.absolutePath }.toSet()
        val (remainder, filesToDelete) = synchronized(itemsLock) {
            val current = items
            val removed = current.filter { it.spooledFile.absolutePath in settledPaths }
            if (removed.isEmpty()) return current to emptyList()
            val remaining = current.filterNot { it.spooledFile.absolutePath in settledPaths }
            items = remaining
            if (remaining.isEmpty()) {
                completed = true
            }
            remaining to removed.map { it.spooledFile }
        }
        untrackPaths(filesToDelete)
        return remainder to filesToDelete
    }

    fun clearAndReset(): Int {
        synchronized(itemsLock) {
            items = emptyList()
            extracted = false
            completed = false
        }
        return clearTrackedFilesSync()
    }

    private fun untrackPaths(files: List<File>) {
        val deletePaths = files.map { it.absolutePath }.toSet()
        synchronized(trackedFiles) {
            trackedFiles.removeAll { it.absolutePath in deletePaths }
        }
        ShareSpoolRegistry.releaseAll(files)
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
        ShareSpoolRegistry.releaseAll(toDelete)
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
        ShareSpoolRegistry.releaseAll(toDelete)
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
                if (file.isDirectory) {
                    // Per-owner subdirectories: prune their stale files, drop them once empty.
                    removed += pruneStaleSpoolFiles(file, keepPaths, nowMs, maxAgeMs)
                    if (file.lastModified() <= cutoff && file.list()?.isEmpty() == true) {
                        runCatching { file.delete() }
                    }
                    continue
                }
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
