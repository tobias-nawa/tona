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
import dev.tona.mobile.data.ShareExtraction
import dev.tona.mobile.data.ShareFilenames
import dev.tona.mobile.data.ShareSkipReason
import dev.tona.mobile.data.ShareSpoolRegistry
import dev.tona.mobile.data.ShareSkipSummary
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
    ): List<PendingShareItem> = extractShare(context, spoolViewModel, intent, isActive).items

    /** Like [extractSharedItems], but also reports what was skipped and why. */
    fun extractShare(
        context: Context,
        spoolViewModel: ShareSpoolViewModel,
        intent: Intent?,
        isActive: () -> Boolean = { true },
    ): ShareExtraction {
        if (intent == null || !isActive()) return ShareExtraction(emptyList())
        val spoolRoot = File(context.cacheDir, ShareReceiverActivity.SPOOL_DIR_NAME).apply { mkdirs() }
        ShareSpoolViewModel.pruneStaleSpoolFiles(spoolRoot, keepPaths = ShareSpoolRegistry.livePaths())
        val spoolDir = File(spoolRoot, spoolViewModel.spoolId).apply { mkdirs() }
        val uris = mutableListOf<Uri>()
        var overCap = 0
        when (intent.action) {
            Intent.ACTION_SEND -> {
                parcelableUri(intent, Intent.EXTRA_STREAM)?.let { uris.add(it) }
                if (uris.isEmpty()) {
                    return extractSharedTextIfPresent(intent, spoolDir, spoolViewModel, isActive)
                }
            }
            Intent.ACTION_SEND_MULTIPLE -> {
                val all = parcelableUriList(intent, Intent.EXTRA_STREAM)
                uris.addAll(all.take(ShareUriValidator.MAX_SHARE_ITEMS))
                overCap = (all.size - ShareUriValidator.MAX_SHARE_ITEMS).coerceAtLeast(0)
            }
        }
        val spooled = spoolUriList(context, spoolViewModel, intent, uris, spoolDir, isActive)
        return spooled.copy(skipped = spooled.skipped.plus(ShareSkipReason.COUNT_CAP, overCap))
    }

    private fun extractSharedTextIfPresent(
        intent: Intent,
        spoolDir: File,
        spoolViewModel: ShareSpoolViewModel,
        isActive: () -> Boolean,
    ): ShareExtraction {
        val plain = runCatching { intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString() }.getOrNull()
        if (plain.isNullOrBlank() || !isActive()) return ShareExtraction(emptyList())
        val item = spoolSharedText(plain, spoolDir, spoolViewModel)
        if (item == null) {
            val tooBig = plain.toByteArray(Charsets.UTF_8).size.toLong() > ShareUriValidator.MAX_SHARE_BYTES
            val reason = if (tooBig) ShareSkipReason.SIZE_CAP else ShareSkipReason.UNREADABLE
            return ShareExtraction(emptyList(), ShareSkipSummary.NONE.plus(reason))
        }
        if (!isActive()) {
            spoolViewModel.untrackAndDelete(item.spooledFile)
            return ShareExtraction(emptyList())
        }
        return ShareExtraction(listOf(item))
    }

    private fun spoolUriList(
        context: Context,
        spoolViewModel: ShareSpoolViewModel,
        intent: Intent,
        uris: List<Uri>,
        spoolDir: File,
        isActive: () -> Boolean,
    ): ShareExtraction {
        var skipped = ShareSkipSummary.NONE
        var remainingBudget = ShareUriValidator.MAX_AGGREGATE_SHARE_BYTES
        val extracted = mutableListOf<PendingShareItem>()
        val fallbackMime = runCatching { intent.type }.getOrNull()?.trim()?.ifBlank { null }
            ?: "application/octet-stream"
        for ((index, uri) in uris.withIndex()) {
            if (remainingBudget <= 0L) {
                // The aggregate budget is spent: every URI from here on is dropped for size.
                skipped = skipped.plus(ShareSkipReason.SIZE_CAP, uris.size - index)
                break
            }
            if (!isActive()) {
                extracted.forEach { spoolViewModel.untrackAndDelete(it.spooledFile) }
                return ShareExtraction(emptyList())
            }
            val perFileLimit = minOf(ShareUriValidator.MAX_SHARE_BYTES, remainingBudget)
            val spooled = spoolUri(context, spoolViewModel, uri, fallbackMime, spoolDir, perFileLimit)
            val item = spooled.first
            if (item == null) {
                skipped = skipped.plus(spooled.second)
                continue
            }
            if (!isActive()) {
                spoolViewModel.untrackAndDelete(item.spooledFile)
                extracted.forEach { spoolViewModel.untrackAndDelete(it.spooledFile) }
                return ShareExtraction(emptyList())
            }
            remainingBudget -= item.sizeBytes
            extracted.add(item)
        }
        return ShareExtraction(extracted, skipped)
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
    ): Pair<PendingShareItem?, ShareSkipReason> {
        val unreadable = null to ShareSkipReason.UNREADABLE
        if (!ShareUriValidator.isAllowedUri(uri.scheme, uri.authority, context.packageName)) return unreadable
        val target = runCatching { createSpoolFile(spoolDir, spoolViewModel) }.getOrNull() ?: return unreadable
        var exceeded = false
        val written = runCatching {
            context.contentResolver.openInputStream(uri)?.use {
                ShareUriValidator.copyBoundedToFile(it, target, maxBytes).also { n -> if (n == null) exceeded = true }
            }
        }.getOrNull()
        if (written == null) {
            spoolViewModel.untrackAndDelete(target)
            return null to (if (exceeded) ShareSkipReason.SIZE_CAP else ShareSkipReason.UNREADABLE)
        }
        val mime = runCatching { context.contentResolver.getType(uri) }
            .getOrNull()
            ?.trim()
            ?.ifBlank { null }
            ?: fallbackMime
        val filename = ShareFilenames.withMimeExtension(
            queryDisplayName(context, uri)?.trim()?.ifBlank { null } ?: defaultFilenameForMime(mime),
            mime,
        )
        return PendingShareItem(filename, mime, written, target) to ShareSkipReason.UNREADABLE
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
