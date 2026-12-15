// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Parcelable
import android.provider.OpenableColumns
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.ShareUriValidator
import java.io.ByteArrayInputStream
import java.io.File
import java.util.Locale

/**
 * Extracts and spools incoming Android Share Intent attachments to private temp files while
 * isolating malformed third-party extras and transient filesystem I/O failures.
 */
internal object ShareIntentExtractor {
    fun extractSharedItems(
        context: Context,
        spoolViewModel: ShareSpoolViewModel,
        intent: Intent?,
        isActive: () -> Boolean = { true },
    ): List<PendingShareItem> {
        if (intent == null || !isActive()) return emptyList()
        val spoolDir = File(context.cacheDir, ShareReceiverActivity.SPOOL_DIR_NAME).apply { mkdirs() }
        ShareSpoolViewModel.pruneStaleSpoolFiles(spoolDir, keepPaths = spoolViewModel.activeFilePaths())
        val uris = mutableListOf<Uri>()
        when (intent.action) {
            Intent.ACTION_SEND -> {
                parcelableUri(intent, Intent.EXTRA_STREAM)?.let { uris.add(it) }
                if (uris.isEmpty()) {
                    return extractSharedTextIfPresent(intent, spoolDir, spoolViewModel, isActive)
                }
            }
            Intent.ACTION_SEND_MULTIPLE -> uris.addAll(
                parcelableUriList(intent, Intent.EXTRA_STREAM).take(ShareUriValidator.MAX_SHARE_ITEMS),
            )
        }
        return spoolUriList(context, spoolViewModel, intent, uris, spoolDir, isActive)
    }

    private fun extractSharedTextIfPresent(
        intent: Intent,
        spoolDir: File,
        spoolViewModel: ShareSpoolViewModel,
        isActive: () -> Boolean,
    ): List<PendingShareItem> {
        val plain = runCatching { intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString() }.getOrNull()
        if (plain.isNullOrBlank() || !isActive()) return emptyList()
        val item = spoolSharedText(plain, spoolDir, spoolViewModel) ?: return emptyList()
        if (!isActive()) {
            spoolViewModel.untrackAndDelete(item.spooledFile)
            return emptyList()
        }
        return listOf(item)
    }

    private fun spoolUriList(
        context: Context,
        spoolViewModel: ShareSpoolViewModel,
        intent: Intent,
        uris: List<Uri>,
        spoolDir: File,
        isActive: () -> Boolean,
    ): List<PendingShareItem> {
        var remainingBudget = ShareUriValidator.MAX_AGGREGATE_SHARE_BYTES
        val extracted = mutableListOf<PendingShareItem>()
        val fallbackMime = runCatching { intent.type }.getOrNull()?.trim()?.ifBlank { null }
            ?: "application/octet-stream"
        for (uri in uris.take(ShareUriValidator.MAX_SHARE_ITEMS)) {
            if (remainingBudget <= 0L) break
            if (!isActive()) {
                extracted.forEach { spoolViewModel.untrackAndDelete(it.spooledFile) }
                return emptyList()
            }
            val perFileLimit = minOf(ShareUriValidator.MAX_SHARE_BYTES, remainingBudget)
            val item = spoolUri(context, spoolViewModel, uri, fallbackMime, spoolDir, perFileLimit) ?: continue
            if (!isActive()) {
                spoolViewModel.untrackAndDelete(item.spooledFile)
                extracted.forEach { spoolViewModel.untrackAndDelete(it.spooledFile) }
                return emptyList()
            }
            remainingBudget -= item.sizeBytes
            extracted.add(item)
        }
        return extracted
    }

    internal fun spoolSharedText(
        plain: String,
        spoolDir: File,
        spoolViewModel: ShareSpoolViewModel,
    ): PendingShareItem? {
        val bytes = plain.toByteArray(Charsets.UTF_8)
        if (bytes.size.toLong() > ShareUriValidator.MAX_SHARE_BYTES) return null
        var createdFile: File? = null
        val written = runCatching {
            val file = createSpoolFile(spoolDir, spoolViewModel)
            createdFile = file
            ShareUriValidator.copyBoundedToFile(
                ByteArrayInputStream(bytes),
                file,
                ShareUriValidator.MAX_SHARE_BYTES,
            )
        }.getOrNull()
        val target = createdFile
        if (written == null || target == null) {
            if (target != null) spoolViewModel.untrackAndDelete(target)
            return null
        }
        return PendingShareItem("shared-note.txt", "text/plain", written, target)
    }

    @Suppress("DEPRECATION")
    internal fun parcelableUri(intent: Intent, key: String): Uri? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(key, Uri::class.java)
        } else {
            intent.getParcelableExtra<Parcelable>(key) as? Uri
        }
    }.getOrNull()

    @Suppress("DEPRECATION")
    internal fun parcelableUriList(intent: Intent, key: String): List<Uri> = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableArrayListExtra(key, Uri::class.java).orEmpty().filterIsInstance<Uri>()
        } else {
            (intent.extras?.get(key) as? ArrayList<*>).orEmpty().filterIsInstance<Uri>()
        }
    }.getOrDefault(emptyList())

    private fun createSpoolFile(spoolDir: File, spoolViewModel: ShareSpoolViewModel): File {
        val file = File.createTempFile("share-", ".bin", spoolDir)
        file.setReadable(false, false)
        file.setWritable(false, false)
        file.setReadable(true, true)
        file.setWritable(true, true)
        spoolViewModel.trackFile(file)
        return file
    }

    private fun spoolUri(
        context: Context,
        spoolViewModel: ShareSpoolViewModel,
        uri: Uri,
        fallbackMime: String,
        spoolDir: File,
        maxBytes: Long,
    ): PendingShareItem? {
        if (!ShareUriValidator.isAllowedUri(uri.scheme, uri.authority, context.packageName)) {
            return null
        }
        val target = runCatching { createSpoolFile(spoolDir, spoolViewModel) }.getOrNull() ?: return null
        val written = runCatching {
            context.contentResolver.openInputStream(uri)?.use {
                ShareUriValidator.copyBoundedToFile(it, target, maxBytes)
            }
        }.getOrNull()
        if (written == null) {
            spoolViewModel.untrackAndDelete(target)
            return null
        }
        val mime = runCatching { context.contentResolver.getType(uri) }
            .getOrNull()
            ?.trim()
            ?.ifBlank { null }
            ?: fallbackMime
        val filename = queryDisplayName(context, uri)?.trim()?.ifBlank { null }
            ?: defaultFilenameForMime(mime)
        return PendingShareItem(filename, mime, written, target)
    }

    internal fun defaultFilenameForMime(mimeType: String): String {
        val normalized = mimeType.substringBefore(';').trim().lowercase(Locale.US)
        return when {
            normalized == "image/png" -> "shared-image.png"
            normalized == "image/webp" -> "shared-image.webp"
            normalized.startsWith("image/") -> "shared-image.jpg"
            normalized == "text/plain" -> "shared-note.txt"
            else -> "shared-document.pdf"
        }
    }

    private fun queryDisplayName(context: Context, uri: Uri): String? =
        runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull()
}
