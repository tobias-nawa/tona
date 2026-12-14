// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.content.SharedPreferences
import android.security.keystore.KeyPermanentlyInvalidatedException
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AesGcmSessionCipher
import dev.tona.mobile.data.DecryptResult
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.DocumentPreviewData
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionCipher
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.OfflineQueueOutcome
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.ShareUriValidator
import dev.tona.mobile.data.SseDeltaAccumulator
import dev.tona.mobile.data.SseEvent
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.VoiceRecorder
import dev.tona.mobile.data.suspendRunCatching
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPhase
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.WorkspaceSnapshot
import dev.tona.mobile.ui.components.BitmapDecoder
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.security.InvalidKeyException
import java.security.ProviderException
import java.security.UnrecoverableKeyException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import javax.crypto.KeyGenerator

class AuditReliabilityTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    // MOB-P0-03: Unique temp files in writeAtomically survive concurrent saves with zero leftover .tmp files.
    @Test
    fun offlineWorkspaceStoreAtomicWritesHandleConcurrencyAndSpoolFromFile() {
        val dir = tempFolder.newFolder("concurrent_store")
        val store = OfflineWorkspaceStore(dir)
        val pool = Executors.newFixedThreadPool(4)
        val latch = CountDownLatch(4)
        val errors = AtomicInteger(0)
        repeat(4) { worker ->
            pool.execute {
                try {
                    repeat(15) { iter ->
                        store.save(WorkspaceSnapshot(clientId = "c-$worker", syncCursor = (worker * 100 + iter).toLong()))
                    }
                } catch (_: Throwable) {
                    errors.incrementAndGet()
                } finally {
                    latch.countDown()
                }
            }
        }
        latch.await()
        pool.shutdownNow()
        assertEquals(0, errors.get())
        val leftoverTmps = dir.listFiles { f -> f.name.endsWith(".tmp") }.orEmpty()
        assertTrue("No temporary files should remain after atomic writes", leftoverTmps.isEmpty())

        val source = File(tempFolder.root, "spool-src.bin").apply { writeBytes("hello-spool".toByteArray()) }
        val rel = store.saveUploadBlobFromFile("upload-1", source)
        assertEquals("hello-spool", String(store.readUploadBlob(rel)!!))
    }

    // MOB-P0-07: mergeRemoteRefresh preserves pending local outbox edits, tombstones, and notes.
    @Test
    fun mergeRemoteRefreshPreservesPendingOutboxEditsAndNotes() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("merge_store"))
        val connectivity = StaticConnectivityObserver(initialOnline = false)
        var now = 1_000L
        val engine = SyncEngine(store, connectivity, clockMs = { ++now })

        engine.seedWorkspace(
            todos = listOf(
                TodoItem("t1", "Original Title", false, "today", "Today", "Ops", sortKey = "A"),
                TodoItem("t2", "To Delete Offline", false, "today", "Today", "Ops", sortKey = "B"),
            ),
            notes = listOf(
                NoteItem("n1", "ops/plan.md", "Plan", "Today", rev = "1", versions = listOf(NoteVersion("v1", "v1", "Old"))),
            ),
            documents = emptyList(),
            chats = emptyList(),
        )

        // Queue offline edits: toggle t1, delete t2, edit n1 body.
        engine.toggleTodo("t1")
        engine.deleteTodo("t2")
        engine.saveNote(
            NoteItem("n1", "ops/plan.md", "Plan", "Today", rev = "1", syncRev = 1L, versions = emptyList()),
            "Local unsynced note edit",
            0,
        )

        // Remote refresh arrives with stale t1 (done=false), un-deleted t2, a new t3, and stale n1.
        engine.mergeRemoteRefresh(
            todos = listOf(
                TodoItem("t1", "Remote Title", false, "today", "Today", "Ops", sortKey = "A", syncRev = 5L),
                TodoItem("t2", "To Delete Offline", false, "today", "Today", "Ops", sortKey = "B", syncRev = 5L),
                TodoItem("t3", "New Remote Task", false, "today", "Today", "Ops", sortKey = "C", syncRev = 5L),
            ),
            notes = listOf(
                NoteItem("n1", "ops/plan.md", "Plan", "Yesterday", rev = "1", versions = listOf(NoteVersion("v1", "v1", "Stale remote"))),
            ),
            documents = emptyList(),
            chats = emptyList(),
        )

        val visibleTodos = engine.visibleTodos()
        val t1 = visibleTodos.first { it.id == "t1" }
        assertTrue("Local pending done=true must survive remote refresh", t1.done)
        assertTrue("Local pending todo must remain marked pendingSync", t1.pendingSync)
        assertTrue("Local pending tombstone must keep t2 hidden", visibleTodos.none { it.id == "t2" })
        assertTrue("Non-conflicting remote todo t3 must be merged in", visibleTodos.any { it.id == "t3" })

        val n1 = engine.visibleNotes().first { it.path == "ops/plan.md" }
        assertEquals("Local unsynced note edit", n1.versions.last().body)
        assertTrue(n1.pendingSync)
    }

    // MOB-P0-11: CancellationException propagates through SyncEngine.syncNow, TonaClient, and ShareBatchUploader.
    @Test
    fun cancellationExceptionPropagatesAndShareFallbackQueuesOnlyRemainder() = runTest {
        // 1. suspendRunCatching rethrows CancellationException and catches IOException.
        assertTrue(suspendRunCatching { throw IOException("boom") }.isFailure)
        try {
            suspendRunCatching { throw CancellationException("cancelled") }
            fail("Expected CancellationException to propagate")
        } catch (_: CancellationException) {
            // expected
        }

        // 2. SyncEngine.syncNow propagates CancellationException instead of turning it into SyncPhase.Error.
        val store = OfflineWorkspaceStore(tempFolder.newFolder("cancel_store"))
        val connectivity = StaticConnectivityObserver(initialOnline = true)
        val engine = SyncEngine(store, connectivity)
        engine.upsertTodo("Pending op", "today", "Today", "Ops")
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                    throw CancellationException("job cancelled")
                }

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = SyncDeltaResponse(cursor = since)

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem =
                    error("unreachable")
            },
        )
        try {
            engine.syncNow()
            fail("Expected CancellationException from syncNow")
        } catch (_: CancellationException) {
            assertFalse("Phase must not remain Syncing after cancellation", engine.status.value.phase is SyncPhase.Syncing)
            assertFalse("Phase must not be Error after cancellation", engine.status.value.phase is SyncPhase.Error)
        }

        // 3. ShareBatchUploader queues ONLY un-uploaded remainder when item #2 of 3 fails.
        val uploaded = mutableListOf<String>()
        val queued = mutableListOf<String>()
        val result = ShareBatchUploader.uploadWithOfflineFallback(
            items = listOf("a.pdf", "b.pdf", "c.pdf"),
            uploadItem = { name ->
                if (name == "b.pdf") throw IOException("network drop")
                uploaded.add(name)
            },
            queueOffline = { rem ->
                queued.addAll(rem)
                OfflineQueueOutcome.Queued(rem.size)
            },
        )
        assertEquals(listOf("a.pdf"), uploaded)
        assertEquals(listOf("b.pdf", "c.pdf"), queued)
        assertEquals(ShareBatchResult.QueuedRemainder(uploadedCount = 1, queuedCount = 2), result)

        // 4. ShareBatchUploader propagates CancellationException without queueing offline.
        val queuedOnCancel = mutableListOf<String>()
        try {
            ShareBatchUploader.uploadWithOfflineFallback(
                items = listOf("a.pdf", "b.pdf"),
                uploadItem = { name -> if (name == "b.pdf") throw CancellationException("abort") },
                queueOffline = { rem ->
                    queuedOnCancel.addAll(rem)
                    OfflineQueueOutcome.Queued(rem.size)
                },
            )
            fail("Expected CancellationException")
        } catch (_: CancellationException) {
            assertTrue("Must not queue offline on coroutine cancellation", queuedOnCancel.isEmpty())
        }
    }

    // MOB-P0-11: TonaClient.transcribeAudio propagates CancellationException before falling back.
    @Test
    fun clientTranscribeAudioRethrowsCancellationWhenPreCancelled() = runTest {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val hits = AtomicInteger(0)
        server.createContext("/") { ex ->
            hits.incrementAndGet()
            ex.sendResponseHeaders(404, -1)
            ex.close()
        }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val job = kotlinx.coroutines.Job().apply { cancel() }
            try {
                kotlinx.coroutines.withContext(job) {
                    client.transcribeAudio(byteArrayOf(1, 2, 3), "en")
                }
                fail("Expected CancellationException")
            } catch (_: CancellationException) {
                assertEquals("Cancelled coroutine must not invoke HTTP endpoints", 0, hits.get())
            }
        } finally {
            server.stop(0)
        }
    }

    // MOB-P0-13: Keystore open resets key/prefs ONLY on permanent invalidation, never on transient IPC errors.
    @Test
    fun keystoreOnlyResetsOnPermanentInvalidationAndPreservesCiphertextOnTransientError() {
        val aesKey = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
        var deleted = 0
        var resetCalled = 0

        // Transient ProviderException: fail closed WITHOUT deleting key or calling onKeyReset.
        val transientRes = AesGcmSessionCipher.openWithOps(
            loadKey = { throw ProviderException("keystore2 binder busy") },
            probeKey = {},
            deleteKey = { deleted++ },
            generateKey = { aesKey },
            onKeyReset = { resetCalled++ },
        )
        assertNull(transientRes)
        assertEquals("Transient error must NOT delete key", 0, deleted)
        assertEquals("Transient error must NOT wipe stored session prefs", 0, resetCalled)

        // Permanent invalidation exceptions MUST trigger delete + reset + key regeneration.
        val permanentErrors = listOf(
            KeyPermanentlyInvalidatedException("biometric enrolled"),
            UnrecoverableKeyException("key gone"),
            InvalidKeyException("key invalid"),
        )
        for (err in permanentErrors) {
            var d = 0
            var r = 0
            val recovered = AesGcmSessionCipher.openWithOps(
                loadKey = { throw err },
                probeKey = {},
                deleteKey = { d++ },
                generateKey = { aesKey },
                onKeyReset = { r++ },
            )
            assertNotNull("Expected recovery after ${err.javaClass.simpleName}", recovered)
            assertEquals(1, d)
            assertEquals(1, r)
        }

        // Transient error during SessionStore.loadSession preserves stored ciphertext.
        val securePrefs = FakePrefs().apply {
            edit().putString(SessionStore.KEY_SESSION_BLOB, "v1:AAAA").apply()
        }
        val transientCipher = object : SessionCipher {
            override fun encrypt(plaintext: String, aad: String): String? = null

            override fun decrypt(envelope: String, aad: String): String? = null

            override fun decryptDetailed(envelope: String, aad: String): DecryptResult = DecryptResult.TransientError
        }
        val store = SessionStore(securePrefs, FakePrefs(), transientCipher, keystoreUnavailable = false)
        assertNull(store.loadSession())
        assertTrue("Valid ciphertext must survive transient decrypt error", securePrefs.contains(SessionStore.KEY_SESSION_BLOB))
    }

    // MOB-P0-06: BitmapDecoder sampling and ShareUriValidator disk spooling caps.
    @Test
    fun bitmapSampleSizeAndShareSpoolingEnforceBounds() {
        assertEquals(1, BitmapDecoder.calculateInSampleSize(800, 600, 2048, 2048))
        assertEquals(2, BitmapDecoder.calculateInSampleSize(4000, 3000, 2048, 2048))
        assertEquals(16, BitmapDecoder.calculateInSampleSize(4000, 3000, 320, 420))
        assertEquals(1, BitmapDecoder.calculateInSampleSize(0, 0, 2048, 2048))

        assertEquals(10, ShareUriValidator.MAX_SHARE_ITEMS)
        assertEquals(100L * 1024L * 1024L, ShareUriValidator.MAX_AGGREGATE_SHARE_BYTES)

        val okFile = File(tempFolder.root, "ok.bin")
        val written = ShareUriValidator.copyBoundedToFile(ByteArrayInputStream(ByteArray(512)), okFile, maxBytes = 512L)
        assertEquals(512L, written)
        assertTrue(okFile.isFile)

        val overFile = File(tempFolder.root, "over.bin")
        val rejected = ShareUriValidator.copyBoundedToFile(ByteArrayInputStream(ByteArray(513)), overFile, maxBytes = 512L)
        assertNull(rejected)
        assertFalse("Oversized spooled file must be deleted", overFile.exists())
    }

    // MOB-P1-02 & MOB-P2-07: SSE delta accumulator throttles bursts and DocumentPreviewData compares by identity.
    @Test
    fun sseDeltaAccumulatorThrottlesBurstsAndDocumentPreviewComparesWithoutByteScan() {
        var nowNs = 1_000_000L
        val emissions = mutableListOf<String>()
        val acc = SseDeltaAccumulator(
            onDelta = { emissions.add(it) },
            throttleNs = 33_000_000L,
            nanoClock = { nowNs },
        )
        // Simulate 100 rapid tokens arriving within 1 ms.
        repeat(100) { idx ->
            nowNs += 10_000L
            acc.accept(SseEvent("delta", """{"text":"x"}"""))
        }
        assertEquals("Burst inside 33ms window must emit only once", 1, emissions.size)
        val finalText = acc.finish()
        assertEquals(100, finalText.length)
        assertEquals("finish() must flush final buffered text", 2, emissions.size)
        assertEquals(finalText, emissions.last())

        val bytesA = byteArrayOf(1, 2, 3)
        val bytesB = byteArrayOf(1, 2, 3)
        assertEquals(DocumentPreviewData("d1", 1, bytesA), DocumentPreviewData("d1", 1, bytesA))
        assertNotEquals(DocumentPreviewData("d1", 1, bytesA), DocumentPreviewData("d1", 1, bytesB))
    }

    // MOB-P1-06 & MOB-P2-05: VoiceRecorder exits on read < 0, caps PCM bytes, and resets pcmStream on stop.
    @Test
    fun voiceRecorderExitsOnNegativeReadCapsLengthAndResetsPcmStream() {
        val errorRecorder = VoiceRecorder(maxPcmBytes = 1024)
        var capturedError: Int? = null
        var calls = 0
        errorRecorder.runCaptureLoop(
            sampleBufSize = 16,
            readSamples = { _, _, _ ->
                calls++
                -3 // AudioRecord.ERROR_INVALID_OPERATION
            },
            onAmplitude = {},
            onError = { capturedError = it },
        )
        assertEquals(1, calls)
        assertEquals(-3, capturedError)

        val cappedRecorder = VoiceRecorder(maxPcmBytes = 64)
        var maxReached = false
        cappedRecorder.runCaptureLoop(
            sampleBufSize = 16,
            readSamples = { buf, _, len ->
                buf.fill(1000)
                len
            },
            onAmplitude = {},
            onMaxDurationReached = { maxReached = true },
        )
        assertTrue(maxReached)
        val wav1 = cappedRecorder.stopAndBuildWav()
        assertEquals(44 + 64, wav1.size)

        // Second stopAndBuildWav() must not re-send stale PCM bytes.
        val wav2 = cappedRecorder.stopAndBuildWav()
        assertEquals(44, wav2.size)
    }

    // Regression: going offline while syncNow() is in flight must never be overwritten back to online=true.
    @Test
    fun syncNowFinishingAfterGoingOfflinePreservesOfflineStatus() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("offline_race_store"))
        val connectivity = StaticConnectivityObserver(initialOnline = true)
        val engine = SyncEngine(store, connectivity)
        engine.upsertTodo("Task before offline", "today", "Today", "Ops")
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                    engine.setOfflineOverride(true)
                    return SyncPushResponse(results = emptyList(), serverCursor = 1L)
                }

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = SyncDeltaResponse(cursor = since)

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem =
                    error("unreachable")
            },
        )
        val status = engine.syncNow()
        assertFalse("Status must remain offline if device went offline mid-sync", status.isOnline)
        assertTrue("Phase must be Offline if device went offline mid-sync", status.phase is SyncPhase.Offline)
    }

    private class FakePrefs : SharedPreferences {
        private val data = linkedMapOf<String, Any?>()

        override fun getAll(): MutableMap<String, *> = data.toMutableMap()

        override fun getString(key: String?, defValue: String?): String? = data[key] as? String ?: defValue

        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? = defValues

        override fun getInt(key: String?, defValue: Int): Int = data[key] as? Int ?: defValue

        override fun getLong(key: String?, defValue: Long): Long = data[key] as? Long ?: defValue

        override fun getFloat(key: String?, defValue: Float): Float = data[key] as? Float ?: defValue

        override fun getBoolean(key: String?, defValue: Boolean): Boolean = data[key] as? Boolean ?: defValue

        override fun contains(key: String?): Boolean = key in data

        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            private val pending = linkedMapOf<String, Any?>()
            private val removed = linkedSetOf<String>()

            override fun putString(key: String?, value: String?) = apply { if (key != null) pending[key] = value }

            override fun putStringSet(key: String?, values: MutableSet<String>?) = this

            override fun putInt(key: String?, value: Int) = apply { if (key != null) pending[key] = value }

            override fun putLong(key: String?, value: Long) = apply { if (key != null) pending[key] = value }

            override fun putFloat(key: String?, value: Float) = apply { if (key != null) pending[key] = value }

            override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) pending[key] = value }

            override fun remove(key: String?) = apply { if (key != null) removed.add(key) }

            override fun clear() = apply { data.clear() }

            override fun commit(): Boolean {
                apply()
                return true
            }

            override fun apply() {
                removed.forEach { data.remove(it) }
                data.putAll(pending)
            }
        }

        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit

        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
    }
}
