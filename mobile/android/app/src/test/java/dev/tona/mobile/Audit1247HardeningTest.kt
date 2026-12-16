// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.OfflineQueueOutcome
import dev.tona.mobile.data.OfflineQueueTarget
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1247HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @get:Rule
    val composeRule = createComposeRule()

    @After
    fun tearDown() {
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private fun newShareItem(name: String, content: ByteArray = byteArrayOf(1, 2, 3)): PendingShareItem {
        val file = tempFolder.newFile(name).apply { writeBytes(content) }
        return PendingShareItem(name, "application/pdf", content.size.toLong(), file)
    }

    private fun sendJson(ex: HttpExchange, code: Int, body: String) {
        ex.responseHeaders.add("Content-Type", "application/json")
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    @Test
    fun queuedRemainderPrunesAllSettledItemsAndClosesCleanlyOnRemountDuringBannerDelay() {
        val initial = listOf(newShareItem("first.pdf"), newShareItem("second.pdf"), newShareItem("third.pdf"))
        val spool = ShareSpoolViewModel().apply {
            initial.forEach { trackFile(it.spooledFile) }
            setExtractedItems(initial)
        }
        var uiItems by mutableStateOf(spool.items)
        var uiCompleted by mutableStateOf(spool.completed)
        var mounted by mutableStateOf(true)
        val attemptedBatches = mutableListOf<List<String>>()
        val closeCount = AtomicInteger(0)
        val session = StoredSession("Home", "http://192.168.1.50:8667", "tona_app_8667=ok", "LAN")

        composeRule.mainClock.autoAdvance = false
        composeRule.setContent {
            if (mounted) {
                TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                    ShareUploadScreen(
                        state = ShareUploadState(
                            loadingItems = false,
                            items = uiItems,
                            session = session,
                            completed = uiCompleted,
                        ),
                        callbacks = ShareUploadCallbacks(
                            onUploadBatch = { _, batch, _ ->
                                attemptedBatches += batch.map { it.filename }
                                ShareBatchResult.QueuedRemainder(uploadedCount = 1, queuedCount = 2)
                            },
                            onPruneSettled = { settled ->
                                val (rem, _) = spool.pruneSettledItems(settled)
                                uiItems = rem
                                if (spool.completed) uiCompleted = true
                            },
                            onMarkCompleted = {
                                spool.markCompleted()
                                uiCompleted = true
                            },
                            onClose = { closeCount.incrementAndGet() },
                        ),
                    )
                }
            }
        }

        val saveLabel = app().getString(R.string.save_to_tona)
        val queuedLabel = app().getString(R.string.share_queued_offline)
        val noFilesLabel = app().getString(R.string.share_no_supported_files)

        composeRule.onNodeWithText(saveLabel).performClick()
        composeRule.mainClock.advanceTimeBy(100L)
        composeRule.waitForIdle()

        assertTrue("All uploaded + queued items must be pruned immediately", spool.items.isEmpty())
        assertTrue("Spool must persist completion before the 1.2s banner ends", spool.completed)
        assertEquals(0, closeCount.get())
        composeRule.onNodeWithText(queuedLabel).assertIsDisplayed()
        composeRule.onNodeWithText(saveLabel).assertIsNotEnabled()
        assertTrue(composeRule.onAllNodes(hasText(noFilesLabel)).fetchSemanticsNodes().isEmpty())

        // Simulate rotation or biometric re-lock unmounting and remounting the screen mid-banner.
        composeRule.runOnIdle { mounted = false }
        composeRule.waitForIdle()
        composeRule.mainClock.advanceTimeByFrame()
        composeRule.waitForIdle()
        assertTrue(composeRule.onAllNodes(hasText(queuedLabel)).fetchSemanticsNodes().isEmpty())
        assertEquals("Unmounting mid-banner must cancel the pending 1.2s close", 0, closeCount.get())

        composeRule.runOnIdle { mounted = true }
        composeRule.waitForIdle()
        composeRule.mainClock.advanceTimeByFrame()
        composeRule.waitForIdle()

        assertEquals("Remount after persisted completion must close cleanly", 1, closeCount.get())
        assertEquals("Retry/recreate must never duplicate queued uploads", 1, attemptedBatches.size)
        assertTrue(composeRule.onAllNodes(hasText(noFilesLabel)).fetchSemanticsNodes().isEmpty())
    }

    @Test
    fun midBatchCancellationPrunesUploadedPrefixSoRetryUploadsOnlyRemainder() = runBlocking {
        val items = listOf(newShareItem("a.pdf"), newShareItem("b.pdf"), newShareItem("c.pdf"))
        val spool = ShareSpoolViewModel().apply {
            items.forEach { trackFile(it.spooledFile) }
            setExtractedItems(items)
        }
        val uploaded = mutableListOf<String>()
        var queueCalled = false

        val caught = runCatching {
            ShareBatchUploader.uploadWithOfflineFallback(
                items = spool.items,
                uploadItem = { item ->
                    if (item.filename == "b.pdf") {
                        throw CancellationException("rotation")
                    }
                    uploaded += item.filename
                },
                queueOffline = {
                    queueCalled = true
                    OfflineQueueOutcome.Queued(it.size)
                },
                onItemSettled = { settled -> spool.pruneSettledItems(listOf(settled)) },
            )
        }.exceptionOrNull()

        assertTrue("CancellationException must propagate, got $caught", caught is CancellationException)
        assertFalse("Cancellation must never fall back to offline queue", queueCalled)
        assertEquals(listOf("b.pdf", "c.pdf"), spool.items.map { it.filename })
        assertFalse(spool.completed)

        val retryResult = ShareBatchUploader.uploadWithOfflineFallback(
            items = spool.items,
            uploadItem = { item -> uploaded += item.filename },
            queueOffline = { OfflineQueueOutcome.Queued(it.size) },
            onItemSettled = { settled -> spool.pruneSettledItems(listOf(settled)) },
        )

        assertEquals(ShareBatchResult.AllUploaded, retryResult)
        assertEquals(listOf("a.pdf", "b.pdf", "c.pdf"), uploaded)
        assertTrue(spool.items.isEmpty())
        assertTrue(spool.completed)
    }

    @Test
    fun activityUploadBatchMidFlightCancellationPrunesSettledItemBeforeRetry() = runBlocking {
        val uploadedNames = CopyOnWriteArrayList<String>()
        val secondUploadEntered = CountDownLatch(1)
        val allowSecondUploadToFinish = CountDownLatch(1)
        val failSecondAttemptCount = AtomicInteger(0)
        val pool = Executors.newCachedThreadPool()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.executor = pool
        val baseUrl = "http://127.0.0.1:${server.address.port}"
        server.createContext("/api/documents") { ex ->
            val name = ex.requestURI.rawQuery.orEmpty().substringAfter("name=", "unknown.pdf")
            ex.requestBody.use { it.readBytes() }
            if (name == "b.pdf" && failSecondAttemptCount.getAndIncrement() == 0) {
                secondUploadEntered.countDown()
                allowSecondUploadToFinish.await(5, TimeUnit.SECONDS)
                runCatching { sendJson(ex, 500, """{"error":"cancelled"}""") }
                return@createContext
            }
            uploadedNames += name
            sendJson(
                ex,
                200,
                """{"document":{"id":"doc-$name","title":"$name","filename":"$name","folder":"Inbox","mime_type":"application/pdf","size_bytes":3}}""",
            )
        }
        server.start()

        val graph = TonaAppGraph.get(app())
        val session = StoredSession("Home", baseUrl, "tona_app_8667=ok", "LAN", "tok-1", "dev-1")
        graph.sessionStore.saveSession(session)
        graph.syncEngine.setOfflineOverride(false)

        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java).create().start().resume()
        try {
            val activity = controller.get()
            val items = listOf(newShareItem("a.pdf"), newShareItem("b.pdf"), newShareItem("c.pdf"))
            activity.setSpooledItemsForTest(items)

            val cancelled = CompletableDeferred<Boolean>()
            val job = launch(Dispatchers.IO) {
                try {
                    activity.uploadSharedBatchForTest(graph, session, activity.spooledItemsForTest)
                    cancelled.complete(false)
                } catch (_: CancellationException) {
                    cancelled.complete(true)
                }
            }
            assertTrue("Second upload should begin after first finishes", secondUploadEntered.await(5, TimeUnit.SECONDS))
            job.cancel()
            allowSecondUploadToFinish.countDown()
            withTimeout(5_000L) { job.join() }

            assertTrue("In-flight upload should cancel cleanly", withTimeout(5_000L) { cancelled.await() })
            assertEquals(listOf("b.pdf", "c.pdf"), activity.spooledItemsForTest.map { it.filename })
            assertFalse(activity.isCompletedForTest)

            val retry = activity.uploadSharedBatchForTest(graph, session, activity.spooledItemsForTest)
            assertEquals(ShareBatchResult.AllUploaded, retry)
            assertEquals(listOf("a.pdf", "b.pdf", "c.pdf"), uploadedNames.toList())
            assertTrue(activity.spooledItemsForTest.isEmpty())
            assertTrue(activity.isCompletedForTest)
        } finally {
            allowSecondUploadToFinish.countDown()
            controller.pause().stop().destroy()
            server.stop(0)
            pool.shutdownNow()
        }
    }

    @Test
    fun offlineQueuedRemainderFinishesActivityOnBiometricRelockResume() = runBlocking {
        val graph = TonaAppGraph.get(app())
        val session = StoredSession("Home", "http://127.0.0.1:8667", "tona_app_8667=ok", "LAN", "tok-1", "dev-1")
        graph.sessionStore.saveSession(session)
        graph.sessionStore.setBiometricEnabled(true)
        graph.syncEngine.setOfflineOverride(true)

        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java).create().start().resume()
        try {
            val activity = controller.get()
            activity.setUnlockedForTest(unlocked = true, biometricRequired = true)
            val items = listOf(newShareItem("x.pdf"), newShareItem("y.pdf"))
            activity.setSpooledItemsForTest(items)

            val result = activity.uploadSharedBatchForTest(graph, session, activity.spooledItemsForTest)
            assertEquals(ShareBatchResult.QueuedRemainder(uploadedCount = 0, queuedCount = 2), result)
            assertTrue("Offline queued items must be pruned immediately", activity.spooledItemsForTest.isEmpty())
            assertTrue("Activity spool must mark completed after all items queue", activity.isCompletedForTest)
            assertEquals(listOf("x.pdf", "y.pdf"), graph.syncEngine.snapshot.value.pendingUploads.map { it.filename }.sorted())

            // Simulate biometric re-lock (background + foreground) during the 1.2s queued banner delay.
            controller.pause().stop()
            assertFalse(activity.isUnlockedForTest)
            controller.start().resume()
            assertTrue("Resuming a completed share after biometric re-lock must finish cleanly", activity.isFinishing)
        } finally {
            controller.pause().stop().destroy()
        }
    }

    @Test
    fun offlineQueuePrunesEachItemAsItQueues() = runBlocking {
        val graph = TonaAppGraph.get(app())
        val session = StoredSession("Home", "http://127.0.0.1:8667", "tona_app_8667=ok", "LAN", "tok-1", "dev-1")
        graph.sessionStore.saveSession(session)
        val item1 = newShareItem("q1.pdf")
        val item2 = PendingShareItem("q2.pdf", "application/pdf", 3L, tempFolder.root.resolve("missing-q2.pdf"))
        val spool = ShareSpoolViewModel().apply {
            trackFile(item1.spooledFile)
            trackFile(item2.spooledFile)
            setExtractedItems(listOf(item1, item2))
        }
        val target = OfflineQueueTarget(
            sessionStore = graph.sessionStore,
            syncEngine = graph.syncEngine,
            baseUrl = session.baseUrl,
            deviceId = session.deviceId,
            syncGen = graph.syncEngine.currentTransportGeneration(),
        )
        val settled = mutableListOf<String>()
        val outcome = ShareBatchUploader.queueItemsOffline(target, spool.items) { item ->
            settled += item.filename
            spool.pruneSettledItems(listOf(item))
        }
        assertTrue("Missing second file should fail after queueing first, got $outcome", outcome is OfflineQueueOutcome.Failed)
        assertEquals(listOf("q1.pdf"), settled)
        assertEquals(listOf("q2.pdf"), spool.items.map { it.filename })
        assertFalse(spool.completed)
    }

    @Test
    fun rotationDuringBannerFinishesRecreatedActivityWithoutReenablingShare() = runBlocking {
        val graph = TonaAppGraph.get(app())
        val session = StoredSession("Home", "http://127.0.0.1:8667", "tona_app_8667=ok", "LAN", "tok-1", "dev-1")
        graph.sessionStore.saveSession(session)
        graph.syncEngine.setOfflineOverride(true)

        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java).create().start().resume()
        try {
            val activity = controller.get()
            val items = listOf(newShareItem("rot1.pdf"), newShareItem("rot2.pdf"))
            activity.setSpooledItemsForTest(items)

            val result = activity.uploadSharedBatchForTest(graph, session, activity.spooledItemsForTest)
            assertEquals(ShareBatchResult.QueuedRemainder(uploadedCount = 0, queuedCount = 2), result)
            assertTrue(activity.isCompletedForTest)
            assertTrue(activity.spooledItemsForTest.isEmpty())

            // Recreate the activity with a configuration change (preserving ViewModelStore).
            val nextConfig = android.content.res.Configuration(activity.resources.configuration).apply {
                orientation = if (orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE) {
                    android.content.res.Configuration.ORIENTATION_PORTRAIT
                } else {
                    android.content.res.Configuration.ORIENTATION_LANDSCAPE
                }
            }
            controller.configurationChange(nextConfig)
            val recreated = controller.get()
            assertTrue("Recreated activity must finish immediately after persisted completion", recreated.isFinishing)
            assertTrue(recreated.spooledItemsForTest.isEmpty())
        } finally {
            controller.pause().stop().destroy()
        }
    }
}
