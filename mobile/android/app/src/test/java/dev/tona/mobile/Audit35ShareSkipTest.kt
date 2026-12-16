// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.ContentProvider
import android.content.ContentValues
import android.content.Intent
import android.content.pm.ProviderInfo
import android.database.Cursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.ShareUriValidator
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowContentResolver
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit35ShareSkipTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private class SizedProvider(private val dir: File, private val sizes: Map<String, Long>) : ContentProvider() {
        override fun onCreate() = true
        override fun getType(uri: Uri): String = "application/pdf"
        override fun query(uri: Uri, p: Array<out String>?, s: String?, a: Array<out String>?, o: String?): Cursor? = null

        override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor? {
            val key = uri.lastPathSegment ?: return null
            val size = sizes[key] ?: return null
            val file = File(dir, "$key.bin")
            java.io.RandomAccessFile(file, "rw").use { it.setLength(size) }
            return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
        }

        override fun insert(uri: Uri, values: ContentValues?): Uri? = null
        override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?) = 0
        override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?) = 0
    }

    private fun extract(sizes: Map<String, Long>, uriKeys: List<String>, authority: String): Pair<Int, dev.tona.mobile.data.ShareSkipSummary> {
        val provider = SizedProvider(tempFolder.newFolder("p_${System.nanoTime()}"), sizes)
        provider.attachInfo(app(), ProviderInfo().apply { this.authority = authority })
        ShadowContentResolver.registerProviderInternal(authority, provider)
        val intent = Intent(Intent.ACTION_SEND_MULTIPLE).apply {
            type = "*/*"
            putParcelableArrayListExtra(Intent.EXTRA_STREAM, ArrayList(uriKeys.map { Uri.parse("content://$authority/$it") }))
        }
        val vm = ShareSpoolViewModel()
        try {
            val result = ShareIntentExtractor.extractShare(app(), vm, intent)
            return result.items.size to result.skipped
        } finally {
            vm.clearAndReset()
        }
    }

    @Test
    fun elevenUrisKeepTenAndReportOneCountCapSkip() {
        val keys = (1..11).map { "f$it" }
        val (kept, skipped) = extract(keys.associateWith { 4L }, keys, "com.example.share35a.provider")
        assertEquals(ShareUriValidator.MAX_SHARE_ITEMS, kept)
        assertEquals(1, skipped.countCap)
        assertEquals(0, skipped.sizeCap)
        assertEquals(0, skipped.unreadable)
    }

    @Test
    fun oneOversizedUriIsReportedAsSizeCapAndTheRestStay() {
        val sizes = mapOf("small1" to 4L, "huge" to ShareUriValidator.MAX_SHARE_BYTES + 1, "small2" to 4L)
        val (kept, skipped) = extract(sizes, listOf("small1", "huge", "small2"), "com.example.share35b.provider")
        assertEquals(2, kept)
        assertEquals(1, skipped.sizeCap)
        assertEquals(1, skipped.total)
    }

    @Test
    fun unreadableUriIsReportedAsUnreadable() {
        val (kept, skipped) = extract(mapOf("ok" to 4L), listOf("ok", "missing"), "com.example.share35c.provider")
        assertEquals(1, kept)
        assertEquals(1, skipped.unreadable)
    }
}
