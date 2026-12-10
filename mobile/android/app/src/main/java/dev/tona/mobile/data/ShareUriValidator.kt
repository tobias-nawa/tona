// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.content.ContentResolver
import java.io.ByteArrayOutputStream
import java.io.InputStream

/**
 * Security validator for Android Share Intent URIs and stream reads (TONA-2026-12-A2-002).
 *
 * Enforces `content://` scheme only, rejects our own app's authority/storage, and bounds reads
 * to [MAX_SHARE_BYTES] (50 MiB) to prevent arbitrary private file reads and memory exhaustion.
 */
object ShareUriValidator {
    const val MAX_SHARE_BYTES: Long = 50L * 1024L * 1024L
    private const val CHUNK_SIZE = 16 * 1024

    fun isAllowedUri(scheme: String?, authority: String?, ownPackageName: String): Boolean {
        if (!scheme.equals(ContentResolver.SCHEME_CONTENT, ignoreCase = true)) {
            return false
        }
        val auth = authority?.trim()?.lowercase().orEmpty()
        if (auth.isEmpty()) return false
        val own = ownPackageName.trim().lowercase()
        if (own.isNotEmpty() && (auth == own || auth.startsWith("$own."))) {
            return false
        }
        return true
    }

    /**
     * Reads at most [maxBytes] from [input]. Returns `null` if the stream exceeds [maxBytes].
     */
    fun readBoundedBytes(input: InputStream, maxBytes: Long = MAX_SHARE_BYTES): ByteArray? {
        require(maxBytes >= 0L) { "maxBytes must be non-negative" }
        val out = ByteArrayOutputStream()
        val buf = ByteArray(CHUNK_SIZE)
        var total = 0L
        while (true) {
            val read = input.read(buf)
            if (read <= 0) break
            total += read.toLong()
            if (total > maxBytes) {
                return null
            }
            out.write(buf, 0, read)
        }
        return out.toByteArray()
    }
}
