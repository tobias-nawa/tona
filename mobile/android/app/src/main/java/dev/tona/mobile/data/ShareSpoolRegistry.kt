// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import java.io.File
import java.util.concurrent.ConcurrentHashMap

/**
 * Process-wide set of spool files that a live owner still needs. Every share sheet instance and
 * the chat picker spool into one cache directory, so the stale-file prune must know about files it
 * did not create itself.
 */
internal object ShareSpoolRegistry {
    private val live: MutableSet<String> = ConcurrentHashMap.newKeySet()

    fun register(file: File) {
        live.add(file.absolutePath)
    }

    fun release(file: File) {
        live.remove(file.absolutePath)
    }

    fun releaseAll(files: Collection<File>) {
        files.forEach { release(it) }
    }

    fun livePaths(): Set<String> = live.toSet()

    fun deleteAndRelease(file: File) {
        release(file)
        runCatching { file.delete() }
    }

    internal fun clearForTest() = live.clear()
}
