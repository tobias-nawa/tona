// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.content.ContentResolver
import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream

internal data class PickedAttachment(
    val filename: String,
    val mimeType: String,
    val bytes: ByteArray,
)

/**
 * Security validator for Android Share Intent URIs and stream reads (TONA-2026-12-A2-002).
 *
 * Enforces `content://` scheme only, rejects our own app's authority/storage, and bounds per-file
 * reads to [MAX_SHARE_BYTES] (50 MiB), batch item counts to [MAX_SHARE_ITEMS] (10), and aggregate
 * batch bytes to [MAX_AGGREGATE_SHARE_BYTES] (100 MiB).
 */
object ShareUriValidator {
    const val MAX_SHARE_BYTES: Long = 50L * 1024L * 1024L
    const val MAX_SHARE_ITEMS: Int = 10
    const val MAX_AGGREGATE_SHARE_BYTES: Long = 100L * 1024L * 1024L
    private const val CHUNK_SIZE = 16 * 1024

    fun isAllowedUri(scheme: String?, authority: String?, ownPackageName: String): Boolean {
        if (!scheme.equals(ContentResolver.SCHEME_CONTENT, ignoreCase = true)) {
            return false
        }
        val auth = authority?.trim()?.lowercase().orEmpty()
        if (auth.isEmpty()) return false
        val hostAuth = extractValidatedHostAuthority(auth) ?: return false
        val baseHost = hostAuth.substringBefore(':')
        val own = ownPackageName.trim().lowercase()
        if (own.isNotEmpty() && (baseHost == own || baseHost.startsWith("$own."))) {
            return false
        }
        return true
    }

    private fun extractValidatedHostAuthority(auth: String): String? {
        val atIdx = auth.indexOf('@')
        val hostAuth = if (atIdx >= 0) {
            if (auth.lastIndexOf('@') != atIdx) return null
            val userInfo = auth.substring(0, atIdx)
            if (userInfo.isEmpty() || !userInfo.all { it in '0'..'9' }) return null
            auth.substring(atIdx + 1)
        } else {
            auth
        }
        if (hostAuth.isEmpty() || hostAuth.any { it.isWhitespace() }) return null
        return hostAuth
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

    /**
     * Spools at most [maxBytes] from [input] directly into [targetFile] without buffering the full
     * payload in memory. Returns the byte count written, or `null` (and deletes [targetFile]) if
     * the stream exceeds [maxBytes].
     */
    fun copyBoundedToFile(
        input: InputStream,
        targetFile: File,
        maxBytes: Long = MAX_SHARE_BYTES,
    ): Long? {
        require(maxBytes >= 0L) { "maxBytes must be non-negative" }
        val buf = ByteArray(CHUNK_SIZE)
        var total = 0L
        var exceeded = false
        try {
            FileOutputStream(targetFile).use { out ->
                while (true) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    total += read.toLong()
                    if (total > maxBytes) {
                        exceeded = true
                        break
                    }
                    out.write(buf, 0, read)
                }
                if (!exceeded) {
                    out.flush()
                }
            }
            if (exceeded) {
                runCatching { targetFile.delete() }
                return null
            }
            return total
        } catch (err: Exception) {
            runCatching { targetFile.delete() }
            throw err
        }
    }

    internal fun readPickedUri(context: Context, uri: Uri, fallbackMime: String): PickedAttachment? {
        if (!isAllowedUri(uri.scheme, uri.authority, context.packageName)) return null
        val bytes = runCatching {
            context.contentResolver.openInputStream(uri)?.use { readBoundedBytes(it) }
        }.getOrNull() ?: return null
        val displayName = runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull()
        val mime = runCatching { context.contentResolver.getType(uri) }.getOrNull() ?: fallbackMime
        val fallbackName = if (mime.startsWith("image/")) "attached-photo.jpg" else "attached-document.pdf"
        return PickedAttachment(
            filename = displayName?.ifBlank { null } ?: fallbackName,
            mimeType = mime,
            bytes = bytes,
        )
    }
}
