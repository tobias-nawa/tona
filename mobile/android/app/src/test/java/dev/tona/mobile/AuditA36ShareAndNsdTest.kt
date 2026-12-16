// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.ContentProvider
import android.content.ContentValues
import android.content.Intent
import android.content.pm.ProviderInfo
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.data.NsdResolveQueue
import dev.tona.mobile.data.ShareFilenames
import dev.tona.mobile.data.ShareSpoolRegistry
import dev.tona.mobile.data.ShareSpoolViewModel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowContentResolver
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [33])
class AuditA36ShareAndNsdTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    @After
    fun tearDown() = ShareSpoolRegistry.clearForTest()

    private class NamedProvider(
        private val dir: File,
        private val displayName: String,
        private val mime: String,
    ) : ContentProvider() {
        override fun onCreate() = true
        override fun getType(uri: Uri): String = mime
        override fun query(uri: Uri, p: Array<out String>?, s: String?, a: Array<out String>?, o: String?): Cursor =
            MatrixCursor(arrayOf(OpenableColumns.DISPLAY_NAME)).apply { addRow(arrayOf(displayName)) }

        override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
            val file = File(dir, "payload.bin").apply { writeText("data") }
            return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
        }

        override fun insert(uri: Uri, values: ContentValues?): Uri? = null
        override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?) = 0
        override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?) = 0
    }

    private fun shareOne(vm: ShareSpoolViewModel, authority: String, name: String, mime: String): List<dev.tona.mobile.data.PendingShareItem> {
        val provider = NamedProvider(tempFolder.newFolder("p_${System.nanoTime()}"), name, mime)
        provider.attachInfo(app(), ProviderInfo().apply { this.authority = authority })
        ShadowContentResolver.registerProviderInternal(authority, provider)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = mime
            putExtra(Intent.EXTRA_STREAM, Uri.parse("content://$authority/doc"))
        }
        return ShareIntentExtractor.extractShare(app(), vm, intent).items
    }

    @Test
    fun secondShareSheetPruneAndClearLeaveFirstSheetFilesAlone() {
        val vmA = ShareSpoolViewModel()
        val vmB = ShareSpoolViewModel()
        val itemsA = shareOne(vmA, "com.example.a36a.provider", "a.pdf", "application/pdf")
        assertEquals(1, itemsA.size)
        val fileA = itemsA.single().spooledFile
        // Sheet A has been open for more than the stale age.
        fileA.setLastModified(1_000L)

        shareOne(vmB, "com.example.a36b.provider", "b.pdf", "application/pdf")
        assertTrue("prune by sheet B must keep sheet A's live file", fileA.exists())

        vmB.clearAndReset()
        assertTrue("clear by sheet B must not touch sheet A's file", fileA.exists())
        assertTrue(fileA.parentFile!!.exists())
        vmA.clearAndReset()
        assertFalse(fileA.exists())
    }

    @Test
    fun spoolDirectoriesAreSeparatePerSheet() {
        val vmA = ShareSpoolViewModel()
        val vmB = ShareSpoolViewModel()
        val a = shareOne(vmA, "com.example.a36c.provider", "a.pdf", "application/pdf").single().spooledFile
        val b = shareOne(vmB, "com.example.a36d.provider", "b.pdf", "application/pdf").single().spooledFile
        assertFalse(a.parentFile == b.parentFile)
    }

    @Test
    fun displayNameGetsExtensionFromMimeType() {
        val vm = ShareSpoolViewModel()
        val item = shareOne(vm, "com.example.a36e.provider", "Invoice March", "application/pdf").single()
        assertEquals("Invoice March.pdf", item.filename)
        vm.clearAndReset()
    }

    @Test
    fun filenameRules() {
        assertEquals("Invoice.pdf", ShareFilenames.withMimeExtension("Invoice.pdf", "application/pdf"))
        assertEquals("123.tmp.pdf", ShareFilenames.withMimeExtension("123.tmp", "application/pdf"))
        assertEquals("photo.jpeg", ShareFilenames.withMimeExtension("photo.jpeg", "image/jpeg"))
        assertEquals("photo.JPG", ShareFilenames.withMimeExtension("photo.JPG", "image/jpeg"))
        assertEquals("statement.jpg", ShareFilenames.withMimeExtension("statement", "image/jpeg"))
        assertEquals("blob", ShareFilenames.withMimeExtension("blob", "application/octet-stream"))
        assertEquals("blob", ShareFilenames.withMimeExtension("blob", "application/x-unknown-tona"))
        assertEquals("a.txt", ShareFilenames.withMimeExtension("a", "text/plain; charset=utf-8"))
    }

    @Test
    fun legacyResolvesRunOneAtATimeAndRetryAlreadyActive() {
        var active: NsdManager.ResolveListener? = null
        var rejectedConcurrent = 0
        val resolved = mutableListOf<String>()
        val scheduled = mutableListOf<() -> Unit>()
        val fail = mutableSetOf("b")
        val queue = NsdResolveQueue(
            startResolve = { info, cb ->
                if (active != null) {
                    rejectedConcurrent++
                    cb.onResolveFailed(info, NsdManager.FAILURE_ALREADY_ACTIVE)
                } else {
                    active = cb
                    pending[cb] = info
                }
            },
            schedule = { _, task -> scheduled.add(task) },
            isClosed = { false },
            onResolved = { resolved.add(it.serviceName) },
        )
        for (name in listOf("a", "b", "c")) queue.enqueue(NsdServiceInfo().apply { serviceName = name })
        // Complete resolves in order; "b" fails once (busy peer) and is retried after backoff.
        while (active != null) {
            val cb = active!!
            val info = pending.remove(cb)!!
            active = null
            if (info.serviceName in fail) {
                fail.remove(info.serviceName)
                cb.onResolveFailed(info, NsdManager.FAILURE_ALREADY_ACTIVE)
            } else {
                cb.onServiceResolved(info)
            }
        }
        assertEquals(0, rejectedConcurrent)
        assertEquals(1, scheduled.size)
        scheduled.removeAt(0).invoke()
        while (active != null) {
            val cb = active!!
            val info = pending.remove(cb)!!
            active = null
            cb.onServiceResolved(info)
        }
        assertEquals(setOf("a", "b", "c"), resolved.toSet())
    }

    @Test
    fun noShareCodeWipesTheWholeSharedSpoolRoot() {
        val root = generateSequence(File("").absoluteFile) { it.parentFile }
            .map { File(it, "src/main/java/dev/tona/mobile") }
            .first { it.isDirectory }
        val offenders = root.walkTopDown().filter { it.extension == "kt" }
            .filter { f -> f.readLines().any { "deleteRecursively" in it && "SPOOL_DIR_NAME" in it } }
            .map { it.name }.toList()
        assertEquals(emptyList<String>(), offenders)
    }

    private val pending = HashMap<NsdManager.ResolveListener, NsdServiceInfo>()
}
