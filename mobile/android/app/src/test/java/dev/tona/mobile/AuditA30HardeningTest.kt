// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.CanvasWidget
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.MainTab
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.PairingParseResult
import dev.tona.mobile.data.PairingUrl
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.ShareUriValidator
import dev.tona.mobile.data.TodoViewFilter
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaRemoteDetailActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.ui.TestTags
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class AuditA30HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun writeResponse(ex: HttpExchange, code: Int, contentType: String, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", contentType)
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    private fun isValidGoChatTitle(raw: String): Boolean {
        val title = raw.ifEmpty { "New chat" }.trim()
        if (title.isEmpty() || title.codePointCount(0, title.length) > 120) return false
        var i = 0
        while (i < title.length) {
            val cp = title.codePointAt(i)
            val type = Character.getType(cp)
            if (
                type == Character.CONTROL.toInt() ||
                type == Character.FORMAT.toInt() ||
                type == Character.SURROGATE.toInt()
            ) {
                return false
            }
            i += Character.charCount(cp)
        }
        return true
    }

    private fun startGoStrictChatServer(
        capturedTitles: CopyOnWriteArrayList<String>,
        createdCounter: AtomicInteger,
    ): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/chats") { ex ->
            val path = ex.requestURI.path
            if (ex.requestMethod == "POST" && path == "/api/chats") {
                val reqObj = TonaJsonMappers.parseObject(ex.requestBody.bufferedReader().readText())
                val title = (reqObj["title"] as? JsonPrimitive)?.contentOrNull.orEmpty()
                capturedTitles.add(title)
                if (!isValidGoChatTitle(title)) {
                    writeResponse(ex, 400, "application/json", """{"error":"invalid title"}""")
                    return@createContext
                }
                val id = "chat-${createdCounter.incrementAndGet()}"
                val stored = title.ifEmpty { "New chat" }
                val escaped = JsonPrimitive(stored).toString()
                writeResponse(ex, 201, "application/json", """{"id":"$id","title":$escaped,"messages":[]}""")
                return@createContext
            }
            if (ex.requestMethod == "POST" && path.endsWith("/messages")) {
                val sse = "event: delta\ndata: {\"text\":\"OK\"}\n\nevent: done\ndata: {}\n\n"
                writeResponse(ex, 200, "text/event-stream", sse)
                return@createContext
            }
            if (ex.requestMethod == "GET" && path.endsWith("/canvas")) {
                writeResponse(ex, 200, "application/json", """{"widgets":[]}""")
                return@createContext
            }
            val id = path.substringAfter("/api/chats/")
            writeResponse(ex, 200, "application/json", """{"id":"$id","title":"Synced","messages":[{"role":"assistant","content":"OK"}]}""")
        }
        server.start()
        return server
    }

    @Test
    fun d7_1_ensureLiveChatAndCreateChatSanitizeControlFormatAndSurrogateTitles() = runBlocking {
        val capturedTitles = CopyOnWriteArrayList<String>()
        val createdCounter = AtomicInteger(0)
        val server = startGoStrictChatServer(capturedTitles, createdCounter)
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("d71_titles"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
                ioDispatcher = Dispatchers.Unconfined,
            )
            engine.attachTransport(client)

            val zwjPrompt = "Family \uD83D\uDC68\u200D\uD83D\uDC69\u200D\uD83D\uDC67\n\tbudget plan"
            val state1 = MutableStateFlow(TonaUiState(showOnboarding = false))
            TonaRemoteDetailActions.streamLiveMessage(client, engine, zwjPrompt, state1, MutableStateFlow(""))
            assertEquals("chat-1", state1.value.activeChatId)

            val surrogateBoundaryPrompt = "a".repeat(47) + "\uD83D\uDE80" + " launch"
            val state2 = MutableStateFlow(TonaUiState(showOnboarding = false))
            TonaRemoteDetailActions.streamLiveMessage(client, engine, surrogateBoundaryPrompt, state2, MutableStateFlow(""))
            assertEquals("chat-2", state2.value.activeChatId)

            val directZwj = client.createChat("Notes\nwith\ttab\u200Djoiner")
            val directLong = client.createChat("word ".repeat(35))
            val directSurrogate = client.createChat("broken \uD83D title")
            val directFormatOnly = client.createChat("\u200D\n\t   ")

            assertEquals("chat-3", directZwj.id)
            assertEquals("chat-4", directLong.id)
            assertEquals("chat-5", directSurrogate.id)
            assertEquals("chat-6", directFormatOnly.id)
            assertEquals("New chat", directFormatOnly.title)

            assertEquals(6, capturedTitles.size)
            assertEquals("Family \uD83D\uDC68 \uD83D\uDC69 \uD83D\uDC67 budget plan", capturedTitles[0])
            assertEquals("a".repeat(47) + "\uD83D\uDE80" + " launch", capturedTitles[1])
            assertEquals("Notes with tab joiner", capturedTitles[2])
            assertTrue(capturedTitles[3].codePointCount(0, capturedTitles[3].length) <= 60)
            assertEquals("broken title", capturedTitles[4])
            assertEquals("", capturedTitles[5])
            assertTrue("All sent titles must satisfy Go CleanTitle", capturedTitles.all(::isValidGoChatTitle))
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun d7_2_hydrateChatUpsertsChatAbsentFromState() = runBlocking {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/chats/c-search") { ex ->
            if (ex.requestURI.path.endsWith("/canvas")) {
                val body = """{"widgets":[{"id":"w1","type":"calc","title":"Budget","content":{"expression":"2+2"}}]}"""
                writeResponse(ex, 200, "application/json", body)
            } else {
                val body = """{"id":"c-search","title":"Search Hit Chat","updated":"2026-12-10T09:30:00Z","messages":[{"role":"user","content":"Found me"}]}"""
                writeResponse(ex, 200, "application/json", body)
            }
        }
        server.createContext("/api/chats/c-search-nocanvas") { ex ->
            if (ex.requestURI.path.endsWith("/canvas")) {
                writeResponse(ex, 503, "application/json", """{"error":"canvas busy"}""")
            } else {
                val body = """{"id":"c-search-nocanvas","title":"No Canvas Chat","updated":"2026-12-10T10:00:00Z","messages":[{"role":"user","content":"Still visible"}]}"""
                writeResponse(ex, 200, "application/json", body)
            }
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("d72_hydrate"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
                ioDispatcher = Dispatchers.Unconfined,
            )
            engine.attachTransport(client)
            val existing = ChatThread("c-existing", "Existing", "today", "09:00", emptyList(), emptyList())
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(existing), activeChatId = "c-existing"))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.replaceClient(client)
            val nav = NavigationCoordinator(host, engine)

            nav.selectChat("c-search")
            waitUntil { state.value.chats.any { it.id == "c-search" } }

            val active = state.value.activeChat
            assertNotNull("Hydrated search chat must be present as activeChat", active)
            assertEquals("Search Hit Chat", active?.title)
            assertEquals(listOf("Found me"), active?.messages?.map { it.text })
            assertEquals(1, active?.widgets?.size)
            assertFalse(active?.widgetsLoadFailed ?: true)
            assertEquals(listOf("c-search", "c-existing"), state.value.chats.map { it.id })
            assertTrue(engine.visibleChats().any { it.id == "c-search" })

            nav.selectChat("c-search-nocanvas")
            waitUntil { state.value.chats.any { it.id == "c-search-nocanvas" } }
            val fallbackActive = state.value.activeChat
            assertNotNull(fallbackActive)
            assertEquals("No Canvas Chat", fallbackActive?.title)
            assertFalse("Upserted chat must clear widgetsLoadFailed flag", fallbackActive?.widgetsLoadFailed ?: true)
            assertEquals(listOf("c-search-nocanvas", "c-search", "c-existing"), state.value.chats.map { it.id })
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun d7_3_protocolAndWireParsersStayStableUnderTurkishLocale() {
        val prev = Locale.getDefault()
        Locale.setDefault(Locale.forLanguageTag("tr-TR"))
        try {
            val token = "a1b2".repeat(8)
            val httpsRes = PairingUrl.parse("HTTPS://API.EXAMPLE.COM:8443/#token=$token", requireToken = true)
            assertTrue("HTTPS URL with uppercase I must parse cleanly under tr-TR", httpsRes is PairingParseResult.Valid)
            val httpsVal = (httpsRes as PairingParseResult.Valid).value
            assertEquals("api.example.com", httpsVal.host)
            assertEquals("https://api.example.com:8443", httpsVal.baseUrl)

            val lanRes = PairingUrl.parse("HTTP://MINI.LOCAL:8667")
            assertTrue("LAN URL with uppercase I must parse cleanly under tr-TR", lanRes is PairingParseResult.Valid)
            val lanVal = (lanRes as PairingParseResult.Valid).value
            assertEquals("mini.local", lanVal.host)
            assertEquals("http://mini.local:8667", lanVal.baseUrl)

            assertFalse(
                "Own-package authority with uppercase I must still be blocked under tr-TR",
                ShareUriValidator.isAllowedUri("content", "dev.tona.mobIle.fileprovider", "dev.tona.mobile"),
            )
            assertFalse(
                "Own package name with uppercase I must still block lowercase authority under tr-TR",
                ShareUriValidator.isAllowedUri("CONTENT", "dev.tona.mobile", "dev.tona.mobIle"),
            )
            assertTrue(
                ShareUriValidator.isAllowedUri("content", "com.android.providers.downloads.documents", "dev.tona.mobile"),
            )

            val lineChartObj = TonaJsonMappers.parseObject(
                """{"id":"w-line","type":"CHART","title":"Trend","content":{"kind":"LINE","labels":["Q1","Q2"],"values":[10,20]}}""",
            )
            val parsedChart = TonaJsonMappers.parseWidget(lineChartObj) as? CanvasWidget.Chart
            assertNotNull("CHART widget must parse as Chart under tr-TR", parsedChart)
            assertFalse("LINE chart kind must set isBar=false under tr-TR", parsedChart?.isBar ?: true)

            val calcObj = TonaJsonMappers.parseObject(
                """{"id":"w-calc","type":"CALCULATOR","title":"Calc","content":{"expression":"3*4"}}""",
            )
            assertTrue(TonaJsonMappers.parseWidget(calcObj) is CanvasWidget.Calculator)
            assertEquals("nav_tab_settings", TestTags.navTab(MainTab.SETTINGS))
            assertEquals(AppLanguage.DE, AppLanguage.fromTag("DE-DE"))
        } finally {
            Locale.setDefault(prev)
        }
    }

    @Test
    fun d6_01_restFallbackFetchesOpenAndCompletedTodosAndSurvivesPartialFailure() = runBlocking {
        val requestedQueries = CopyOnWriteArrayList<String>()
        val failCompletedView = AtomicBoolean(false)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/devices/info") { writeResponse(it, 200, "application/json", """{"api_version":1,"min_client_api":1,"capabilities":[]}""") }
        server.createContext("/api/models") { writeResponse(it, 200, "application/json", """{"models":[]}""") }
        server.createContext("/api/chats") { writeResponse(it, 200, "application/json", """{"chats":[]}""") }
        server.createContext("/api/documents") { writeResponse(it, 200, "application/json", """{"documents":[]}""") }
        server.createContext("/api/notes") { writeResponse(it, 200, "application/json", """{"tree":[]}""") }
        server.createContext("/api/todos") { ex ->
            val q = ex.requestURI.rawQuery.orEmpty()
            requestedQueries.add(q)
            if (q == "view=completed") {
                if (failCompletedView.get()) {
                    writeResponse(ex, 503, "application/json", """{"error":"busy"}""")
                } else {
                    val doneBody = """{"todos":[{"id":"t-done","title":"Filed taxes","done":true,"due_bucket":"today","list_name":"General","sort_key":"B"}]}"""
                    writeResponse(ex, 200, "application/json", doneBody)
                }
            } else {
                // Mirrors Go app/internal/todos/query.go: view=all returns only open todos.
                val openBody = """{"todos":[{"id":"t-open","title":"Pay rent","done":false,"due_bucket":"today","list_name":"General","sort_key":"A"}]}"""
                writeResponse(ex, 200, "application/json", openBody)
            }
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val wsDir = tempFolder.newFolder("d601_rest_todos")
            val store = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 0L)
            val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))

            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)

            assertTrue("Must query view=all", requestedQueries.contains("view=all"))
            assertTrue("Must query view=completed", requestedQueries.contains("view=completed"))
            assertEquals(setOf("t-open", "t-done"), engine.visibleTodos().map { it.id }.toSet())
            assertEquals(setOf("t-open", "t-done"), state.value.todos.map { it.id }.toSet())
            assertTrue(state.value.todos.first { it.id == "t-done" }.done)
            assertFalse(state.value.todos.first { it.id == "t-open" }.done)
            val disk = wsDir.resolve("workspace.json").readText()
            assertTrue("Completed todo must persist in OfflineWorkspaceStore", disk.contains("t-done"))

            // Switching todo filter tabs filters locally without issuing network calls or evicting completed todos.
            val queriesBeforeSwitch = requestedQueries.size
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            val nav = NavigationCoordinator(host, engine)
            nav.setTodoView(TodoViewFilter.UPCOMING)
            nav.setTodoView(TodoViewFilter.LISTS)
            nav.setTodoView(TodoViewFilter.TODAY)
            assertEquals(queriesBeforeSwitch, requestedQueries.size)
            assertEquals(setOf("t-open", "t-done"), state.value.todos.map { it.id }.toSet())

            // Partial failure (view=completed returns 503) must not evict cached completed todos.
            failCompletedView.set(true)
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertEquals(setOf("t-open", "t-done"), engine.visibleTodos().map { it.id }.toSet())
            assertEquals(setOf("t-open", "t-done"), state.value.todos.map { it.id }.toSet())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    private fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!predicate()) {
            if (System.currentTimeMillis() > deadline) error("Condition not satisfied within $timeoutMs ms")
            Thread.sleep(10L)
        }
    }
}
