// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.BadParcelableException
import android.os.Bundle
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AesGcmSessionCipher
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.DecryptResult
import dev.tona.mobile.data.ParsedPairingUrl
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.ServerProfile
import dev.tona.mobile.data.SessionCipher
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.WorkspaceSnapshot
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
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
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import javax.crypto.KeyGenerator

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1096HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @After
    fun tearDown() {
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private fun testPrefs(name: String) = app().getSharedPreferences(name, Context.MODE_PRIVATE)

    @Test
    fun isBusyResetsAfterInterruptingRefreshUploadAndPair() = runBlocking {
        val gate = CountDownLatch(1)
        val entered = CountDownLatch(1)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            entered.countDown()
            gate.await(5, TimeUnit.SECONDS)
            val body = """{"models":[]}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val store = SessionStore(null, testPrefs("a1096_f1_${System.nanoTime()}"), keystoreUnavailable = true)
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("f1_ws"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
                ioDispatcher = Dispatchers.Unconfined,
            )
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            val auth = AuthCoordinator(host, store, engine, enableNsdDiscovery = false, discoverServers = { emptyFlow() })
            val client = TonaClient(baseUrl, cookieHeader = "tona_app_8667=tok")
            host.replaceClient(client)
            engine.attachTransport(client)

            // Interrupt in-flight fetchRemoteSnapshot with openOnboarding.
            host.launchSession { TonaRemoteActions.fetchRemoteSnapshot(client, engine, state) }
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            waitForCondition { state.value.isBusy }
            auth.openOnboarding()
            assertFalse("openOnboarding must clear isBusy", state.value.isBusy)

            // Interrupt in-flight uploadOrQueueDocument with enterOfflineDemo.
            val client2 = TonaClient(baseUrl, cookieHeader = "tona_app_8667=tok")
            host.replaceClient(client2)
            engine.attachTransport(client2)
            state.value = state.value.copy(showOnboarding = false, isBusy = false)
            host.launchSession {
                TonaRemoteActions.uploadOrQueueDocument(client2, engine, state, "a.pdf", "application/pdf", byteArrayOf(1), "Queued")
            }
            waitForCondition { state.value.isBusy }
            auth.enterOfflineDemo()
            assertFalse("enterOfflineDemo must clear isBusy", state.value.isBusy)

            // Interrupt in-flight pairWithUrl with signOut.
            auth.pairWithUrl("$baseUrl/#token=${"a1b2".repeat(4)}", onPaired = {})
            waitForCondition { state.value.isBusy }
            auth.signOut()
            waitForCondition { state.value.showOnboarding }
            assertFalse("signOut must clear isBusy", state.value.isBusy)
        } finally {
            gate.countDown()
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun offlineDemoEditsDoNotSurviveRestartOrPushToDefaultLanServer(): Unit = runBlocking {
        val pushedBodies = mutableListOf<String>()
        val server = startPairingAndSyncServer(pushedBodies)
        val wsDir = tempFolder.newFolder("f2_demo_restart")
        val uiPrefs = testPrefs("a1096_f2_${System.nanoTime()}")
        try {
            assertEquals("", TonaUiState().server.baseUrl)

            // 1. Enter offline demo and mutate a todo so demo data + outbox persist to disk.
            val engine1 = newSyncEngine(wsDir)
            val vm1 = TonaAppViewModel(
                app(),
                SessionStore(null, uiPrefs, keystoreUnavailable = true),
                StaticConnectivityObserver(true),
                engine1,
                enableNsdDiscovery = false,
            )
            vm1.enterOfflineDemo()
            waitForCondition { !vm1.state.value.showOnboarding && engine1.visibleTodos().isNotEmpty() }
            vm1.setOfflineOverride(true)
            vm1.addTodo("Demo-only private task")
            waitForCondition { engine1.snapshot.value.outbox.isNotEmpty() }
            cancelAndAwait(vm1)

            // 2. Recreate VM on the same workspace folder: startup clears demo leftovers.
            val engine2 = newSyncEngine(wsDir)
            val store2 = SessionStore(null, uiPrefs, keystoreUnavailable = true)
            val vm2 = TonaAppViewModel(app(), store2, StaticConnectivityObserver(true), engine2, enableNsdDiscovery = false)
            waitForCondition { !vm2.state.value.isInitializing && vm2.state.value.showOnboarding }
            assertTrue("Restart without session must clear leftover demo todos", engine2.snapshot.value.todos.isEmpty())
            assertTrue("Restart without session must clear leftover demo outbox", engine2.snapshot.value.outbox.isEmpty())

            // 3. Even if stale demo data existed and UI state had a matching baseUrl with no
            // persisted session, completePairing wipes workspace before pushing anything.
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            engine2.upsertTodo("Stale demo op", "today", "Today", "General")
            val staleUiState = MutableStateFlow(
                TonaUiState(
                    showOnboarding = true,
                    offlineDemo = false,
                    server = ServerProfile("Stale", baseUrl, "127.0.0.1:${server.address.port}", "LAN"),
                ),
            )
            val info = ParsedPairingUrl(baseUrl, "127.0.0.1", server.address.port, false, "a1b2".repeat(4))
            val cfg = TonaRemoteActions.PairingConfig(info, "Real", "Scan", "Mem", "Fail", { n, h -> "$n $h" })
            assertNotNull(TonaRemoteActions.completePairing(cfg, store2, engine2, staleUiState))
            engine2.syncNow()

            assertTrue("No demo outbox ops may be pushed to real server", pushedBodies.isEmpty())
            assertTrue("No demo todos may remain after pairing", engine2.visibleTodos().isEmpty())
            cancelAndAwait(vm2)
        } finally {
            server.stop(0)
        }
    }

    private fun newSyncEngine(dir: File) = SyncEngine(
        OfflineWorkspaceStore(dir, coalesceDelayMs = 0L),
        StaticConnectivityObserver(true),
        ioDispatcher = Dispatchers.Unconfined,
    )

    private fun startPairingAndSyncServer(pushedBodies: MutableList<String>): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/pair/exchange") { ex ->
            writeJson(ex, 200, """{"device_token":"tona_dev_1","device_id":"dev-1"}""")
        }
        server.createContext("/api/sync/push") { ex ->
            pushedBodies += ex.requestBody.readBytes().toString(Charsets.UTF_8)
            writeJson(ex, 200, """{"protocol_version":1,"results":[],"cursor":1}""")
        }
        server.createContext("/api/sync") { ex ->
            writeJson(
                ex,
                200,
                """{"protocol_version":1,"cursor":1,"epoch":"e1","reset":true,"todos":[],"notes":[],"documents":[],"chats":[]}""",
            )
        }
        server.createContext("/") { ex ->
            writeJson(ex, 200, """{"api_version":1,"min_client_api":1,"capabilities":["sync_v1"]}""")
        }
        server.start()
        return server
    }

    private fun writeJson(ex: com.sun.net.httpserver.HttpExchange, code: Int, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    @Test
    fun duplicateSortKeyReorderWithInvertedIdsDoesNotCrashAndDemoMoveDownWorks() = runBlocking {
        val dupTodos = listOf(
            CachedTodo(id = "z", title = "Zebra", done = false, bucket = "today", due = "Today", listName = "General", sortKey = "V"),
            CachedTodo(id = "a", title = "Alpha", done = false, bucket = "today", due = "Today", listName = "General", sortKey = "V"),
            CachedTodo(id = "m", title = "Mid", done = false, bucket = "today", due = "Today", listName = "General", sortKey = "V"),
        )
        val snap = WorkspaceSnapshot(todos = dupTodos)

        // prev.id ("z") > next.id ("a") with duplicate "V" keys must never throw IllegalArgumentException.
        val (reordered, newKey) = SyncMutations.reorderTodo(snap, id = "m", prevId = "z", nextId = "a", now = 1000L)
        assertNotNull(newKey)
        assertEquals(listOf("z", "m", "a"), reordered.todos.map { it.id })
        val keys = reordered.todos.map { it.sortKey }
        assertTrue("Rebalanced keys must be strictly increasing: $keys", keys[0] < keys[1] && keys[1] < keys[2])

        // Moving t1 down in Demo mode moves t1 between t2 and t3 cleanly.
        val engine = SyncEngine(
            OfflineWorkspaceStore(tempFolder.newFolder("f3_demo_reorder"), coalesceDelayMs = 0L),
            StaticConnectivityObserver(true),
            ioDispatcher = Dispatchers.Unconfined,
        )
        val store = SessionStore(null, testPrefs("a1096_f3_${System.nanoTime()}"), keystoreUnavailable = true)
        val vm = TonaAppViewModel(app(), store, StaticConnectivityObserver(true), engine, enableNsdDiscovery = false)
        try {
            vm.enterOfflineDemo()
            waitForCondition { !vm.state.value.showOnboarding && engine.visibleTodos().size == 5 }
            assertEquals(listOf("t1", "t2", "t3", "t4", "t5"), engine.visibleTodos().map { it.id })

            vm.moveTodo("t1", moveUp = false)
            waitForCondition { vm.state.value.todos.map { it.id }.take(3) == listOf("t2", "t1", "t3") }
            assertEquals(listOf("t2", "t1", "t3", "t4", "t5"), engine.visibleTodos().map { it.id })
        } finally {
            cancelAndAwait(vm)
        }
    }

    @Test
    fun shareReceiverHandlesMalformedIntentExtrasAndTextSpoolIoErrorWithoutCrash() {
        val graph = TonaAppGraph.get(app())
        graph.sessionStore.saveSession(StoredSession("Studio", "http://127.0.0.1:8667", "tona_app_8667=tok", "LAN"))
        graph.sessionStore.setBiometricEnabled(false)

        // 1. BadParcelableException thrown when reading Intent extras.
        val badIntent = object : Intent(ACTION_SEND) {
            override fun <T : Any?> getParcelableExtra(name: String?, clazz: Class<T>): T? =
                throw BadParcelableException("Malformed third-party parcelable")

            @Suppress("DEPRECATION")
            override fun <T : android.os.Parcelable?> getParcelableExtra(name: String?): T? =
                throw BadParcelableException("Malformed third-party parcelable")

            override fun getStringExtra(name: String?): String? =
                throw BadParcelableException("Malformed third-party bundle")
        }
        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java, badIntent).create().start().resume()
        try {
            val activity = controller.get()
            waitForCondition { activity.extractCountForTest.get() >= 1 && !activity.isLoadingItemsForTest }
            assertTrue(activity.spooledItemsForTest.isEmpty())
            assertFalse("loadingItemsState must clear after malformed intent", activity.isLoadingItemsForTest)
        } finally {
            controller.pause().stop().destroy()
        }

        // 2. Non-Uri parcelable and null entries in ACTION_SEND_MULTIPLE ArrayList.
        val nonUriIntent = Intent(Intent.ACTION_SEND).apply {
            putExtra(Intent.EXTRA_STREAM, ComponentName("com.other", "com.other.Evil"))
        }
        assertNull(ShareIntentExtractor.parcelableUri(nonUriIntent, Intent.EXTRA_STREAM))

        val mixedList = arrayListOf<Any?>(null, "not-a-uri", Uri.parse("content://com.example.docs/1"))
        val multiIntent = Intent(Intent.ACTION_SEND_MULTIPLE).apply {
            @Suppress("UNCHECKED_CAST")
            putParcelableArrayListExtra(Intent.EXTRA_STREAM, mixedList as ArrayList<android.os.Parcelable>)
        }
        val uris = ShareIntentExtractor.parcelableUriList(multiIntent, Intent.EXTRA_STREAM)
        assertEquals(listOf(Uri.parse("content://com.example.docs/1")), uris)

        // 3. Text share IOException when spoolDir cannot hold temp files leaves zero tracked files.
        val blockingFile = tempFolder.newFile("not_a_dir")
        val spoolVm = ShareSpoolViewModel()
        val textItem = ShareIntentExtractor.spoolSharedText("hello", blockingFile, spoolVm)
        assertNull("IOException during text spooling must return null", textItem)
        assertTrue("Failed text spool must leave no tracked files", spoolVm.activeFilePaths().isEmpty())
    }

    @Test
    fun shareReceiverInitialBootstrapRemainsLockedIfStoppedMidLoad() {
        val graph = TonaAppGraph.get(app())
        graph.sessionStore.saveSession(StoredSession("Studio", "http://127.0.0.1:8667", "tona_app_8667=tok", "LAN"))
        graph.sessionStore.setBiometricEnabled(true)

        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, "Sensitive doc")
        }
        val savedState = Bundle().apply { putBoolean(ShareReceiverActivity.KEY_UNLOCKED, true) }
        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java, shareIntent)
        val activity = controller.get()
        val hookRan = AtomicBoolean(false)
        activity.afterInitialBootstrapForTest = {
            hookRan.set(true)
            controller.pause().stop()
        }
        controller.create(savedState).start().resume()
        try {
            waitForCondition { hookRan.get() }
            waitForCondition { !activity.isExtractingOrClearingForTest }
            ShadowLooper.idleMainLooper()
            assertFalse("Activity stopped during loadInitialBootstrap must stay locked", activity.isUnlockedForTest)
            assertTrue("Must not extract shared items when locked", activity.spooledItemsForTest.isEmpty())
        } finally {
            waitForCondition { !activity.isExtractingOrClearingForTest }
            controller.destroy()
            ShadowLooper.idleMainLooper()
        }
    }

    @Test
    fun shareReceiverWipesSessionAndWorkspaceOn401AfterMidBatchDeviceIdRefresh() = runBlocking {
        val uploadCount = AtomicInteger(0)
        val authCount = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/auth") { ex ->
            val n = authCount.incrementAndGet()
            if (n == 1) {
                val body = """{"device_token":"tona_dev_2","device_id":"dev-2"}""".toByteArray(Charsets.UTF_8)
                ex.responseHeaders.add("Content-Type", "application/json")
                ex.responseHeaders.add("Set-Cookie", "tona_app_8667=cookie2; Path=/")
                ex.sendResponseHeaders(200, body.size.toLong())
                ex.responseBody.use { it.write(body) }
            } else {
                val body = """{"error":"bad_token","message":"Revoked"}""".toByteArray(Charsets.UTF_8)
                ex.responseHeaders.add("Content-Type", "application/json")
                ex.sendResponseHeaders(401, body.size.toLong())
                ex.responseBody.use { it.write(body) }
            }
        }
        server.createContext("/api/documents") { ex ->
            val n = uploadCount.incrementAndGet()
            val (code, body) = when (n) {
                1 -> 401 to """{"error":"signed_out"}"""
                2 -> 200 to """{"id":"doc-1","title":"One","orig_name":"one.pdf","folder":"Inbox","page_count":1}"""
                else -> 401 to """{"error":"signed_out"}"""
            }
            val bytes = body.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(code, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.start()
        val graph = TonaAppGraph.get(app())
        val session = StoredSession(
            serverName = "Studio",
            baseUrl = "http://127.0.0.1:${server.address.port}",
            cookieHeader = "tona_app_8667=cookie1",
            transport = "LAN",
            deviceToken = "tona_dev_1",
            deviceId = "dev-1",
        )
        graph.sessionStore.saveSession(session)
        graph.sessionStore.setBiometricEnabled(false)
        graph.syncEngine.setOfflineOverride(false)
        graph.syncEngine.upsertTodo("Private local todo", "today", "Today", "General")

        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java).create()
        val activity = controller.get()
        try {
            waitForCondition { activity.currentSessionForTest != null && !activity.isExtractingOrClearingForTest }

            val f1 = tempFolder.newFile("one.pdf").apply { writeBytes(byteArrayOf(1, 2, 3)) }
            val f2 = tempFolder.newFile("two.pdf").apply { writeBytes(byteArrayOf(4, 5, 6)) }
            val items = listOf(
                PendingShareItem("one.pdf", "application/pdf", f1.length(), f1),
                PendingShareItem("two.pdf", "application/pdf", f2.length(), f2),
            )
            val revokedCallback = AtomicBoolean(false)
            val res = activity.uploadSharedBatchForTest(graph, session, items) {
                revokedCallback.set(true)
            }

            assertTrue("Expected ShareBatchResult.Failed(401), got $res", res is ShareBatchResult.Failed && res.code == 401)
            assertTrue("Revocation callback must fire after mid-batch deviceId refresh + 401", revokedCallback.get())
            assertNull("SessionStore must be wiped after 401 on refreshed deviceId", graph.sessionStore.loadSession())
            assertTrue("Workspace must be wiped after 401", graph.syncEngine.snapshot.value.todos.isEmpty())
        } finally {
            waitForCondition { !activity.isExtractingOrClearingForTest }
            controller.destroy()
            ShadowLooper.idleMainLooper()
            server.stop(0)
        }
    }

    @Test
    fun sessionStoreSaveFailureClearsStaleServerABlobAndTransientReadPreservesWorkspace() = runBlocking {
        val securePrefs = testPrefs("a1096_f8_sec_${System.nanoTime()}")
        val uiPrefs = testPrefs("a1096_f8_ui_${System.nanoTime()}")
        val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
        val delegate = AesGcmSessionCipher.forTestKey(key)
        val failEncrypt = AtomicBoolean(false)
        val transientDecrypt = AtomicBoolean(false)
        val flakyCipher = object : SessionCipher {
            override fun encrypt(plaintext: String, aad: String): String? =
                if (failEncrypt.get()) null else delegate.encrypt(plaintext, aad)

            override fun decrypt(envelope: String, aad: String): String? =
                if (transientDecrypt.get()) null else delegate.decrypt(envelope, aad)

            override fun decryptDetailed(envelope: String, aad: String): DecryptResult =
                if (transientDecrypt.get()) DecryptResult.TransientError else delegate.decryptDetailed(envelope, aad)
        }

        val sessionA = StoredSession("Server A", "https://a.example.com", "tona_app=A", "HTTPS", "tokA", "devA")
        val sessionB = StoredSession("Server B", "https://b.example.com", "tona_app=B", "HTTPS", "tokB", "devB")
        val store = SessionStore(securePrefs, uiPrefs, flakyCipher, keystoreUnavailable = false, ioDispatcher = Dispatchers.Unconfined)
        assertTrue(store.saveSession(sessionA))
        assertTrue(securePrefs.contains(SessionStore.KEY_SESSION_BLOB))

        // Transient decrypt failure on restart preserves offline workspace in AuthCoordinator.
        transientDecrypt.set(true)
        val restartedTransient = SessionStore(
            securePrefs,
            uiPrefs,
            flakyCipher,
            keystoreUnavailable = false,
            ioDispatcher = Dispatchers.Unconfined,
        )
        val transientEngine = SyncEngine(
            OfflineWorkspaceStore(tempFolder.newFolder("f8_transient_ws"), coalesceDelayMs = 0L),
            StaticConnectivityObserver(true),
            ioDispatcher = Dispatchers.Unconfined,
        )
        transientEngine.upsertTodo("Keep during transient Keystore hiccup", "today", "Today", "General")
        val vmTransient = TonaAppViewModel(app(), restartedTransient, StaticConnectivityObserver(true), transientEngine, enableNsdDiscovery = false)
        waitForCondition { !vmTransient.state.value.isInitializing }
        assertEquals(1, transientEngine.visibleTodos().size)
        cancelAndAwait(vmTransient)
        transientDecrypt.set(false)

        // When encryption fails saving Server B, stale Server A ciphertext must be wiped from disk.
        failEncrypt.set(true)
        assertFalse(store.saveSession(sessionB))
        assertEquals("Server B stays in memory for active session", sessionB, store.loadSession())
        assertFalse("Stale Server A ciphertext must be removed on save failure", securePrefs.contains(SessionStore.KEY_SESSION_BLOB))

        val afterRestart = SessionStore(securePrefs, uiPrefs, delegate, keystoreUnavailable = false, ioDispatcher = Dispatchers.Unconfined)
        assertNull("Restart must NOT reload stale Server A session", afterRestart.loadSession())
    }

    // Job.join() inside runBlocking on the Robolectric main thread can wait forever: the view model's children resume
    // on the paused main looper, which only runs when the test idles it. Idle it while waiting, with a deadline.
    private fun cancelAndAwait(vm: TonaAppViewModel) {
        val job = vm.cancelForTest() ?: return
        waitForCondition { job.isCompleted }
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
