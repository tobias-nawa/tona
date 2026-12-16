// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import android.content.Intent
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.OfflineQueueOutcome
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaRemoteDetailActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.VoiceRecorder
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1076HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @After
    fun tearDown() {
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    private fun testPrefs(name: String) =
        ApplicationProvider.getApplicationContext<Application>().getSharedPreferences(name, Context.MODE_PRIVATE)

    @Test
    fun mainRevocationWipesWorkspaceAndNotifiesBeforeCallbackAndSignOutNotifiesShare() = runBlocking {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val body = """{"error":"bad_token"}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(401, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val store = SessionStore(null, testPrefs("audit1076_f1_${System.nanoTime()}"), keystoreUnavailable = true)
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("f1_ws"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
                ioDispatcher = Dispatchers.Unconfined,
            )
            val session = StoredSession("Home", "http://127.0.0.1:${server.address.port}", "tona_app_8667=c", "LAN", "tok", "dev-1")
            store.saveSession(session)
            engine.upsertTodo("Sensitive task", "today", "Today", "General")

            val revocationEvents = AtomicInteger(0)
            val eventJob = scope.launch { store.authRevokedEvents.collect { revocationEvents.incrementAndGet() } }
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, todos = engine.visibleTodos()))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })

            val workspaceEmptyAtCallback = AtomicBoolean(false)
            val eventEmittedBeforeCallback = AtomicBoolean(false)
            val client = TonaRemoteActions.buildClientForHost(session, host, store, engine) {
                workspaceEmptyAtCallback.set(engine.snapshot.value.todos.isEmpty())
                eventEmittedBeforeCallback.set(revocationEvents.get() >= 1)
                state.value = state.value.copy(showOnboarding = false, offlineDemo = true, authRevoked = false)
            }
            host.replaceClient(client)
            runCatching { client.listModels() }

            assertTrue("Workspace must be wiped before hooks.onRevoked runs", workspaceEmptyAtCallback.get())
            assertTrue("store.notifyAuthRevoked must fire before hooks.onRevoked", eventEmittedBeforeCallback.get())
            assertTrue("Rapid demo entry must not be clobbered by a duplicate state.update", state.value.offlineDemo)
            assertFalse("authRevoked must stay false after rapid demo entry", state.value.authRevoked)

            val authCoord = AuthCoordinator(host, store, engine, enableNsdDiscovery = false, discoverServers = { emptyFlow() })
            authCoord.observeRevocations()
            val beforeSignOutEvents = revocationEvents.get()
            store.saveSession(session)
            state.value = TonaUiState(showOnboarding = false, authRevoked = false)
            TonaRemoteActions.clearLocalSignOutState(engine, store, state, "Signed out")

            assertEquals(beforeSignOutEvents + 1, revocationEvents.get())
            assertTrue(state.value.showOnboarding)
            assertFalse("User-initiated sign-out must not flip authRevoked to true", state.value.authRevoked)
            eventJob.cancel()
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun shareBatchUploaderAndQueueItemsOfflineFailClosedOnMismatchOrIoError() = runTest {
        val mismatchRes = ShareBatchUploader.uploadWithOfflineFallback(
            items = listOf("a.pdf", "b.pdf"),
            uploadItem = { name -> if (name == "b.pdf") throw IOException("offline") },
            queueOffline = { OfflineQueueOutcome.SessionMismatch },
        )
        assertEquals(ShareBatchResult.Failed(uploadedCount = 1, code = 401, message = ""), mismatchRes)

        val ioFailRes = ShareBatchUploader.uploadWithOfflineFallback(
            items = listOf("a.pdf"),
            uploadItem = { throw IOException("offline") },
            queueOffline = { OfflineQueueOutcome.Failed("Disk full") },
        )
        assertEquals(ShareBatchResult.Failed(uploadedCount = 0, code = 0, message = "Disk full"), ioFailRes)

        val partialRes = ShareBatchUploader.uploadWithOfflineFallback(
            items = listOf("a.pdf", "b.pdf"),
            uploadItem = { throw IOException("offline") },
            queueOffline = { OfflineQueueOutcome.Queued(count = 1) },
        )
        assertTrue("Partial offline queue must fail instead of returning QueuedRemainder", partialRes is ShareBatchResult.Failed)

        val app = ApplicationProvider.getApplicationContext<Application>()
        val graph = TonaAppGraph.get(app)
        val sessionA = StoredSession("A", "http://127.0.0.1:8667", "tona_app_8667=a", "LAN", "tok-a", "dev-a")
        val sessionB = StoredSession("B", "http://127.0.0.1:8668", "tona_app_8668=b", "LAN", "tok-b", "dev-b")
        graph.sessionStore.saveSession(sessionB)
        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java).create().start().resume()
        try {
            val activity = controller.get()
            val clientA = TonaClient(sessionA.baseUrl, sessionA.cookieHeader, sessionA.deviceToken, sessionA.deviceId)
            val missingFile = File(tempFolder.root, "does-not-exist.pdf")
            val item = PendingShareItem("doc.pdf", "application/pdf", 12L, missingFile)
            val syncGen = graph.syncEngine.currentTransportGeneration()

            assertEquals(
                OfflineQueueOutcome.SessionMismatch,
                activity.queueItemsOfflineForTest(graph, sessionA, clientA, syncGen, listOf(item)),
            )
            graph.sessionStore.saveSession(sessionA)
            assertTrue(activity.queueItemsOfflineForTest(graph, sessionA, clientA, syncGen, listOf(item)) is OfflineQueueOutcome.Failed)

            val validFile = tempFolder.newFile("valid.pdf").apply { writeBytes(byteArrayOf(1, 2, 3)) }
            val validItem = PendingShareItem("valid.pdf", "application/pdf", 3L, validFile)
            graph.syncEngine.attachTransport(null)
            assertEquals(
                OfflineQueueOutcome.SessionMismatch,
                activity.queueItemsOfflineForTest(graph, sessionA, clientA, syncGen, listOf(validItem)),
            )
        } finally {
            controller.pause().stop().destroy()
        }
    }

    @Test
    fun queueUploadGenerationMismatchDeletesBlobAndAbortsUploadFallback() = runTest {
        val dir = tempFolder.newFolder("f3_gen_ws")
        val wsStore = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L)
        val engine = SyncEngine(wsStore, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        val initialGen = engine.currentTransportGeneration()
        engine.attachTransport(null)

        val src = tempFolder.newFile("secret-scan.pdf").apply { writeBytes(byteArrayOf(9, 8, 7, 6)) }
        assertNull(engine.queueUpload("a.pdf", "application/pdf", byteArrayOf(1, 2), expectedGeneration = initialGen))
        assertNull(engine.queueUploadFile("b.pdf", "application/pdf", src, expectedGeneration = initialGen))
        assertTrue(engine.snapshot.value.pendingUploads.isEmpty())
        assertTrue("No upload blobs may remain on disk", File(dir, "uploads").listFiles().orEmpty().isEmpty())

        val genAdvanced = CountDownLatch(1)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            engine.attachTransport(null)
            genAdvanced.countDown()
            val body = """{"error":"busy"}""".toByteArray(Charsets.UTF_8)
            ex.sendResponseHeaders(503, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))
            TonaRemoteDetailActions.uploadOrQueueDocument(
                client,
                engine,
                state,
                "leaked.pdf",
                "application/pdf",
                byteArrayOf(1, 2, 3),
                "Queued",
            )
            assertTrue(genAdvanced.await(3, TimeUnit.SECONDS))
            assertTrue("Stale upload must not be queued after generation change", engine.snapshot.value.pendingUploads.isEmpty())
            assertNull("Stale upload must not show queued banner", state.value.statusBanner)
            assertTrue(File(dir, "uploads").listFiles().orEmpty().isEmpty())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun sequentialNoteSavesClearStaleContentRevAfterAcceptedPush() = runTest {
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("f4_notes_ws"), coalesceDelayMs = 0L)
        val engine = SyncEngine(wsStore, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        val note = NoteItem(
            id = "work/plan.md",
            path = "work/plan.md",
            title = "plan.md",
            updated = "recent",
            rev = "sha-v1",
            syncRev = 1L,
            versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "v1", loaded = true)),
        )
        engine.seedWorkspace(emptyList(), listOf(note), emptyList(), emptyList())

        val pushedOps = mutableListOf<SyncOperation>()
        var serverRev = 1L
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
                    pushedOps += ops
                    serverRev += 1L
                    return SyncPushResponse(ops.map { SyncPushOpResult(it.opId, "applied", rev = serverRev) })
                }

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                    SyncDeltaResponse(
                        cursor = serverRev,
                        epoch = "ep-1",
                        notes = listOf(
                            CachedNote(
                                id = note.path,
                                path = note.path,
                                title = note.title,
                                content = "",
                                syncRev = serverRev,
                                contentRev = "",
                                bodyLoaded = false,
                            ),
                        ),
                    )

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )

        engine.saveNote(note, "edit 1", 0)
        engine.syncNow()

        val afterFirst = engine.visibleNotes().single()
        assertEquals(2L, afterFirst.syncRev)
        assertEquals("Accepted note push must clear stale contentRev", "", afterFirst.rev)

        engine.saveNote(afterFirst, "edit 2", 0)
        engine.syncNow()

        assertEquals(2, pushedOps.size)
        assertEquals("sha-v1", pushedOps[0].payload["content_rev"]?.jsonPrimitive?.contentOrNull)
        assertEquals(2L, pushedOps[1].baseRev)
        assertNull("Second sequential push must not resend stale content_rev", pushedOps[1].payload["content_rev"])
        assertEquals(3L, engine.visibleNotes().single().syncRev)
    }

    @Test
    fun voiceRecorderDisposedAndGenerationLatchBlockStaleStarts() {
        val recorder = VoiceRecorder()
        val gen0 = recorder.currentGeneration()
        recorder.cancel()
        assertFalse("Stale generation start must be rejected after cancel", recorder.startIfGeneration(gen0, onAmplitude = {}))
        recorder.close()
        assertTrue(recorder.isDisposed())
        assertFalse("start must fail closed after close()", recorder.start(onAmplitude = {}))
        assertFalse(
            "startIfGeneration must fail closed after close()",
            recorder.startIfGeneration(recorder.currentGeneration(), onAmplitude = {}),
        )
    }

    @Test
    fun shareReceiverBiometricUnlockAbortsIfStoppedDuringBootstrap() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val graph = TonaAppGraph.get(app)
        graph.sessionStore.saveSession(StoredSession("Studio", "http://127.0.0.1:8667", "tona_app_8667=tok", "LAN"))
        graph.sessionStore.setBiometricEnabled(true)

        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, "Secret payload")
        }
        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java, shareIntent).create().start().resume()
        try {
            val activity = controller.get()
            waitForCondition { activity.currentSessionForTest != null }
            assertFalse(activity.isUnlockedForTest)

            val hookRan = AtomicBoolean(false)
            activity.afterUnlockBootstrapForTest = {
                hookRan.set(true)
                controller.pause().stop()
            }
            activity.triggerUnlockForTest()
            waitForCondition { hookRan.get() }
            ShadowLooper.idleMainLooper()

            assertFalse("Activity stopped during loadBootstrapAsync must remain locked", activity.isUnlockedForTest)
            assertTrue("Must not spool shared items after onStop during unlock", activity.spooledItemsForTest.isEmpty())
        } finally {
            controller.destroy()
        }
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            ShadowLooper.idleMainLooper()
            if (System.nanoTime() > deadline) error("Timed out waiting for condition")
            Thread.sleep(10L)
        }
    }
}
