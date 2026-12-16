// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import android.content.Intent
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.CalcHistoryEntry
import dev.tona.mobile.data.CanvasWidget
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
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
import java.time.LocalDate
import java.time.ZoneId
import java.time.ZonedDateTime
import java.time.format.DateTimeFormatter
import java.util.Collections
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit987HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private val createdViewModels = mutableListOf<TonaAppViewModel>()

    @After
    fun tearDown(): Unit = runBlocking {
        val jobs = createdViewModels.mapNotNull { it.cancelForTest() }
        createdViewModels.clear()
        val deadline = System.nanoTime() + 2_000L * 1_000_000L
        while (jobs.any { !it.isCompleted } && System.nanoTime() < deadline) {
            ShadowLooper.idleMainLooper()
            Thread.sleep(5L)
        }
        TonaAppGraph.resetForTest()
        val app = ApplicationProvider.getApplicationContext<Application>()
        File(app.cacheDir, OfflineWorkspaceStore.SHARE_SPOOL_DIR).deleteRecursively()
        ShadowLooper.idleMainLooper()
    }

    @Test
    fun offlineWorkspaceStoreClearDeletesShareSpoolDir() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val spoolDir = File(app.cacheDir, OfflineWorkspaceStore.SHARE_SPOOL_DIR).apply { mkdirs() }
        val plaintext = File(spoolDir, "share-secret.bin").apply { writeText("tax return") }
        assertTrue(plaintext.isFile)

        val store = OfflineWorkspaceStore(app)
        store.clear()

        assertFalse("OfflineWorkspaceStore.clear() must delete spooled files", plaintext.exists())
        assertFalse("OfflineWorkspaceStore.clear() must delete share_spool dir", spoolDir.exists())
    }

    @Test
    fun shareReceiverDefersSpoolUntilUnlockAndWipesOnRevocation() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val graph = TonaAppGraph.get(app)
        val session = StoredSession("Studio", "http://127.0.0.1:8667", "tona_app_8667=tok", "LAN", "dev-tok", "dev-1")
        graph.sessionStore.saveSession(session)
        graph.sessionStore.setBiometricEnabled(true)

        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, "Confidential receipt #987")
        }
        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java, shareIntent)
            .create()
            .start()
            .resume()
        try {
            val activity = controller.get()
            waitForCondition { activity.currentSessionForTest != null }

            assertFalse("Activity must start locked when biometricEnabled is true", activity.isUnlockedForTest)
            assertTrue("Share items must not spool while locked", activity.spooledItemsForTest.isEmpty())
            val spoolDir = File(app.cacheDir, OfflineWorkspaceStore.SHARE_SPOOL_DIR)
            assertTrue(
                "cacheDir/share_spool must have zero files while locked",
                spoolDir.listFiles().orEmpty().isEmpty(),
            )

            activity.triggerUnlockForTest()
            waitForCondition { activity.spooledItemsForTest.size == 1 }
            val spooledFile = activity.spooledItemsForTest.single().spooledFile
            assertTrue("Spooled file must exist after biometric unlock", spooledFile.isFile)

            graph.sessionStore.clearSession()
            graph.sessionStore.notifyAuthRevoked()
            waitForCondition {
                activity.currentSessionForTest == null && activity.spooledItemsForTest.isEmpty() && !spooledFile.exists()
            }

            assertNull("Revocation must clear ShareReceiverActivity session", activity.currentSessionForTest)
            assertTrue("Revocation must clear spooled items list", activity.spooledItemsForTest.isEmpty())
            assertFalse("Revocation must delete spooled plaintext file", spooledFile.exists())
        } finally {
            controller.pause().stop().destroy()
        }
    }

    @Test
    fun shareReceiverReloadsClearedSessionOnResumeWithoutSpooling() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val graph = TonaAppGraph.get(app)
        val session = StoredSession("Studio", "http://127.0.0.1:8667", "tona_app_8667=tok", "LAN", "dev-tok", "dev-1")
        graph.sessionStore.saveSession(session)
        graph.sessionStore.setBiometricEnabled(true)

        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, "Never spool when signed out")
        }
        val controller = Robolectric.buildActivity(ShareReceiverActivity::class.java, shareIntent)
            .create()
            .start()
            .resume()
        try {
            val activity = controller.get()
            waitForCondition { activity.currentSessionForTest != null }

            graph.sessionStore.clearSession()
            controller.pause().resume()
            waitForCondition { activity.currentSessionForTest == null }
            assertNull("ON_RESUME must reload cleared session from disk", activity.currentSessionForTest)

            activity.triggerUnlockForTest()
            // Negative check: a fixed pause is intended, nothing may happen. A slow runner only weakens it, never fails it.
            waitIdle(150L)
            assertTrue("Unlocking without an active session must not spool plaintext", activity.spooledItemsForTest.isEmpty())
            val spoolDir = File(app.cacheDir, OfflineWorkspaceStore.SHARE_SPOOL_DIR)
            assertTrue(spoolDir.listFiles().orEmpty().isEmpty())
        } finally {
            controller.pause().stop().destroy()
        }
    }

    @Test
    fun coldLaunchLockedSkipsAuthenticatedSyncUntilBiometricUnlock() {
        val requestCount = AtomicInteger(0)
        val server = startSyncMockServer(requestCount)
        try {
            val app = ApplicationProvider.getApplicationContext<Application>()
            val uiPrefs = app.getSharedPreferences("audit987_lock_${System.nanoTime()}", Context.MODE_PRIVATE)
            val store = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = true)
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            store.saveSession(StoredSession("Studio", baseUrl, "tona_app=tok", "LAN", "dev-tok", "dev-1"))
            store.setBiometricEnabled(true)

            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("locked_cold_launch"), coalesceDelayMs = 0L)
            val syncEngine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            val vm = TonaAppViewModel(
                application = app,
                store = store,
                connectivity = StaticConnectivityObserver(true),
                syncEngine = syncEngine,
                enableNsdDiscovery = false,
                ownsConnectivity = false,
            ).also { createdViewModels.add(it) }

            waitForCondition { !vm.state.value.isInitializing }
            waitIdle(250L)
            assertTrue("Cold launch must be locked when biometric lock is enabled", vm.state.value.isLocked)
            assertEquals("Zero authenticated network requests may fire while locked", 0, requestCount.get())

            vm.unlockBiometric()
            waitForCondition { !vm.state.value.isLocked && requestCount.get() > 0 }
            assertFalse(vm.state.value.isLocked)
            assertTrue("Authenticated sync must run once biometric unlock succeeds", requestCount.get() > 0)

            waitQuiet(requestCount)
            val countAfterFirstUnlock = requestCount.get()
            vm.lockIfBiometricEnabled()
            assertTrue(vm.state.value.isLocked)
            vm.unlockBiometric()
            waitQuiet(requestCount)
            assertEquals(
                "Relock and unlock must not re-run the deferred cold-launch connect callback",
                countAfterFirstUnlock,
                requestCount.get(),
            )
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun jsonMappersClassifyChatsIntoTodayAndEarlier() {
        val zone = ZoneId.systemDefault()
        val today = LocalDate.now(zone)
        val todayStamp = ZonedDateTime.of(today.atTime(9, 15), zone).format(DateTimeFormatter.ISO_OFFSET_DATE_TIME)
        val yesterdayStamp = ZonedDateTime.of(today.minusDays(1).atTime(18, 45), zone)
            .format(DateTimeFormatter.ISO_OFFSET_DATE_TIME)

        assertEquals("today", TonaJsonMappers.classifyChatGroup(todayStamp, today = today, zone = zone))
        assertEquals("earlier", TonaJsonMappers.classifyChatGroup(yesterdayStamp, today = today, zone = zone))
        assertEquals("today", TonaJsonMappers.classifyChatGroup("", today = today, zone = zone))
        assertEquals("today", TonaJsonMappers.classifyChatGroup("not-a-timestamp", today = today, zone = zone))

        val listJson = TonaJsonMappers.parseObject(
            """{"chats":[
                {"id":"c-today","title":"Today chat","updated_at":"$todayStamp"},
                {"id":"c-old","title":"Old chat","updated_at":"$yesterdayStamp"},
                {"id":"c-bad","title":"Unknown date","updated_at":"invalid"}
            ]}""",
        )
        val chats = TonaJsonMappers.parseChatList(listJson)
        assertEquals(listOf("today", "earlier", "today"), chats.map { it.group })

        val detail = TonaJsonMappers.parseChatDetail(
            TonaJsonMappers.parseObject("""{"id":"c-old","title":"Old chat","updated":"$yesterdayStamp","messages":[]}"""),
        )
        assertEquals("earlier", detail.group)
    }

    @Test
    fun calculatorEvaluationPersistsPutCanvasAndUpdatesRev() {
        val putBodies = Collections.synchronizedList(mutableListOf<String>())
        val server = startCalculatorMockServer(putBodies)
        try {
            val vm = createOnlineCalculatorViewModel("http://127.0.0.1:${server.address.port}")
            val currentCalc = {
                vm.state.value.chats.firstOrNull { it.id == "chat-1" }
                    ?.widgets?.filterIsInstance<CanvasWidget.Calculator>()?.firstOrNull { it.id == "calc-1" }
            }
            waitForCondition { vm.state.value.chats.any { it.id == "chat-1" } }
            vm.selectChat("chat-1")
            waitForCondition { currentCalc()?.rev == "3" }
            assertEquals("3", currentCalc()?.rev)

            vm.updateCalculatorExpression("calc-1", "100 * 1.19", recordHistory = false)
            // Negative check: a fixed pause is intended, no PUT may be sent. A slow runner only weakens it.
            waitIdle(120L)
            assertTrue("Draft edits without recordHistory must not hit PUT canvas", putBodies.isEmpty())

            vm.updateCalculatorExpression("calc-1", "100 * 1.19", recordHistory = true)
            waitForCondition { currentCalc()?.rev == "4" && putBodies.size == 1 }
            val firstBody = TonaJsonMappers.parseObject(putBodies[0])
            assertEquals("VAT", firstBody["title"]?.jsonPrimitive?.contentOrNull)
            assertEquals(3, firstBody["rev"]?.jsonPrimitive?.intOrNull)
            val firstContent = firstBody["content"]!!.jsonObject
            assertEquals("100 * 1.19", firstContent["expression"]?.jsonPrimitive?.contentOrNull)
            assertEquals("119", firstContent["result"]?.jsonPrimitive?.contentOrNull)
            assertEquals(1, firstContent["history"]!!.jsonArray.size)

            vm.updateCalculatorExpression("calc-1", "200 + 50", recordHistory = true)
            waitForCondition { currentCalc()?.rev == "5" && putBodies.size == 2 }
            val secondBody = TonaJsonMappers.parseObject(putBodies[1])
            assertEquals("Second PUT must send updated rev=4", 4, secondBody["rev"]?.jsonPrimitive?.intOrNull)
            assertNotNull(currentCalc())
            assertEquals(
                listOf(CalcHistoryEntry("200 + 50", "250"), CalcHistoryEntry("100 * 1.19", "119")),
                currentCalc()?.history,
            )
        } finally {
            server.stop(0)
        }
    }

    private fun startSyncMockServer(requestCount: AtomicInteger): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            requestCount.incrementAndGet()
            val body = when {
                ex.requestURI.path.startsWith("/api/sync") -> """{"cursor":1,"epoch":"ep1","ops":[]}"""
                ex.requestURI.path.startsWith("/api/models") -> """{"models":[]}"""
                ex.requestURI.path.startsWith("/api/chats") -> """{"chats":[]}"""
                ex.requestURI.path.startsWith("/api/todos") -> """{"todos":[]}"""
                ex.requestURI.path.startsWith("/api/documents") -> """{"documents":[]}"""
                ex.requestURI.path.startsWith("/api/notes") -> """{"tree":[]}"""
                else -> "{}"
            }
            sendJson(ex, 200, body)
        }
        server.start()
        return server
    }

    private fun startCalculatorMockServer(putBodies: MutableList<String>): HttpServer {
        val rev = AtomicInteger(3)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val path = ex.requestURI.path
            val method = ex.requestMethod
            when {
                method == "GET" && path == "/api/chats" ->
                    sendJson(ex, 200, """{"chats":[{"id":"chat-1","title":"Invoices","updated_at":"2026-12-13T09:15:00Z"}]}""")
                method == "GET" && path == "/api/chats/chat-1" ->
                    sendJson(ex, 200, """{"id":"chat-1","title":"Invoices","messages":[]}""")
                method == "GET" && path == "/api/chats/chat-1/canvas" ->
                    sendJson(
                        ex,
                        200,
                        """{"widgets":[{"id":"calc-1","type":"calculator","title":"VAT","rev":3,"content":{"expression":"100","history":[]}}]}""",
                    )
                method == "PUT" && path == "/api/chats/chat-1/canvas/calc-1" -> {
                    val raw = ex.requestBody.bufferedReader(Charsets.UTF_8).use { it.readText() }
                    putBodies.add(raw)
                    val nextRev = rev.incrementAndGet()
                    val parsed = TonaJsonMappers.parseObject(raw)
                    val content = parsed["content"]?.jsonObject?.toString() ?: "{}"
                    sendJson(ex, 200, """{"id":"calc-1","type":"calculator","title":"VAT","rev":$nextRev,"content":$content}""")
                }
                method == "GET" && path.startsWith("/api/sync") ->
                    sendJson(ex, 200, """{"cursor":1,"epoch":"ep1","ops":[]}""")
                method == "GET" && path == "/api/models" -> sendJson(ex, 200, """{"models":[]}""")
                method == "GET" && path == "/api/todos" -> sendJson(ex, 200, """{"todos":[]}""")
                method == "GET" && path == "/api/documents" -> sendJson(ex, 200, """{"documents":[]}""")
                method == "GET" && path == "/api/notes" -> sendJson(ex, 200, """{"tree":[]}""")
                else -> sendJson(ex, 200, "{}")
            }
        }
        server.start()
        return server
    }

    private fun sendJson(ex: HttpExchange, code: Int, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    private fun createOnlineCalculatorViewModel(baseUrl: String): TonaAppViewModel {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val uiPrefs = app.getSharedPreferences("audit987_calc_${System.nanoTime()}", Context.MODE_PRIVATE)
        val store = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = true)
        store.saveSession(StoredSession("Studio", baseUrl, "tona_app=tok", "LAN", "dev-tok", "dev-1"))
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("calc_persist"), coalesceDelayMs = 0L)
        val syncEngine = SyncEngine(wsStore, StaticConnectivityObserver(true))
        val vm = TonaAppViewModel(
            application = app,
            store = store,
            connectivity = StaticConnectivityObserver(true),
            syncEngine = syncEngine,
            enableNsdDiscovery = false,
            ownsConnectivity = false,
        ).also { createdViewModels.add(it) }
        waitForCondition { !vm.state.value.isInitializing && !vm.state.value.showOnboarding }
        return vm
    }

    // A fixed pause raced the first sync on slow CI runners: its follow-up requests arrived after the snapshot. Wait until
    // no request arrived for quietMs (bounded), so only a re-run of the connect callback can change the count afterwards.
    private fun waitQuiet(counter: AtomicInteger, quietMs: Long = 400L, timeoutMs: Long = 30_000L) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        var last = counter.get()
        var quietSince = System.nanoTime()
        while (System.nanoTime() < deadline) {
            ShadowLooper.idleMainLooper()
            Thread.sleep(10L)
            val now = counter.get()
            if (now != last) {
                last = now
                quietSince = System.nanoTime()
            } else if (System.nanoTime() - quietSince >= quietMs * 1_000_000L) {
                return
            }
        }
        error("requests did not settle within $timeoutMs ms")
    }

    private fun waitIdle(durationMs: Long) {
        val deadline = System.nanoTime() + durationMs * 1_000_000L
        while (System.nanoTime() < deadline) {
            ShadowLooper.idleMainLooper()
            Thread.sleep(10L)
        }
        ShadowLooper.idleMainLooper()
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Condition not satisfied within $timeoutMs ms")
            ShadowLooper.idleMainLooper()
            Thread.sleep(10L)
        }
        ShadowLooper.idleMainLooper()
    }
}
