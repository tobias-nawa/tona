// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.CanvasWidget
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.KeyPointRow
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.PairingError
import dev.tona.mobile.data.PairingParseResult
import dev.tona.mobile.data.PairingUrl
import dev.tona.mobile.data.PrivateLanCleartextInterceptor
import dev.tona.mobile.data.PrivateLanDns
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SyncCoordinator
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaStateReducers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.data.buildHardenedHttpClient
import dev.tona.mobile.sync.CachedChat
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPhase
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.TodoFieldPatch
import dev.tona.mobile.ui.todos.reconcileTodoTitleDraft
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import okhttp3.Call
import okhttp3.Connection
import okhttp3.Dns
import okhttp3.Handshake
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.Interceptor
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import okhttp3.Route
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.IOException
import java.net.Inet6Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Proxy
import java.net.Socket
import java.net.UnknownHostException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class AuditA25HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun writeJson(ex: HttpExchange, code: Int, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    @Test
    fun pairingUrlRejectsLeadingZeroIpv4AndValidatesResolvedAddresses() {
        for (leadingZero in listOf("010.0.0.1", "0127.0.0.1", "192.168.01.1", "172.016.0.1", "100.064.0.1", "10.00.0.1")) {
            assertFalse("Leading-zero IPv4 must be rejected: $leadingZero", PairingUrl.isPrivateLanHost(leadingZero))
            val parsed = PairingUrl.parse("http://$leadingZero:8667/")
            assertTrue("Expected PUBLIC_HTTP_BLOCKED for $leadingZero, got $parsed", parsed is PairingParseResult.Invalid)
            assertEquals(PairingError.PUBLIC_HTTP_BLOCKED, (parsed as PairingParseResult.Invalid).error)
        }
        assertTrue(PairingUrl.isPrivateLanHost("10.0.0.1"))
        assertTrue(PairingUrl.isPrivateLanHost("192.168.0.1"))

        val allowed = listOf(
            InetAddress.getByAddress(byteArrayOf(127, 0, 0, 1)),
            InetAddress.getByAddress(byteArrayOf(10, 0, 0, 5)),
            InetAddress.getByAddress(byteArrayOf(172.toByte(), 16, 0, 1)),
            InetAddress.getByAddress(byteArrayOf(192.toByte(), 168.toByte(), 1, 50)),
            InetAddress.getByAddress(byteArrayOf(100, 64, 0, 1)),
            InetAddress.getByAddress(byteArrayOf(169.toByte(), 254.toByte(), 10, 2)),
            InetAddress.getByName("::1"),
            InetAddress.getByName("fc00::1"),
            InetAddress.getByName("fd12:3456::1"),
            InetAddress.getByName("fe80::1"),
            InetAddress.getByName("febf::1"),
            Inet6Address.getByAddress(
                "mapped-priv",
                byteArrayOf(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 192.toByte(), 168.toByte(), 1, 1),
                0,
            ),
        )
        for (addr in allowed) {
            assertTrue("Expected private LAN address: ${addr.hostAddress}", PairingUrl.isPrivateLanAddress(addr))
        }

        val blocked = listOf(
            InetAddress.getByAddress(byteArrayOf(8, 8, 8, 8)),
            InetAddress.getByAddress(byteArrayOf(93, 184.toByte(), 216.toByte(), 34)),
            InetAddress.getByAddress(byteArrayOf(172.toByte(), 32, 0, 1)),
            InetAddress.getByAddress(byteArrayOf(100, 128.toByte(), 0, 1)),
            InetAddress.getByAddress(byteArrayOf(0, 0, 0, 0)),
            InetAddress.getByName("::"),
            InetAddress.getByName("2001:db8::1"),
            InetAddress.getByName("fec0::1"),
            Inet6Address.getByAddress(
                "mapped-pub",
                byteArrayOf(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 8, 8, 8, 8),
                0,
            ),
        )
        for (addr in blocked) {
            assertFalse("Expected non-private address to be rejected: ${addr.hostAddress}", PairingUrl.isPrivateLanAddress(addr))
        }
    }

    private fun fixedDns(vararg addrs: InetAddress): Dns = object : Dns {
        override fun lookup(hostname: String): List<InetAddress> = addrs.toList()
    }

    @Test
    fun cleartextHttpBlocksPublicResolvedIpAtDnsAndNetworkInterceptorWhileHttpsAllowsPublicDns() {
        val publicIp = InetAddress.getByAddress(byteArrayOf(93, 184.toByte(), 216.toByte(), 34))
        val loopback = InetAddress.getByAddress(byteArrayOf(127, 0, 0, 1))

        val dnsErr = runCatching { PrivateLanDns(fixedDns(publicIp)).lookup("spoofed.local") }.exceptionOrNull()
        assertTrue("Public DNS resolution must throw UnknownHostException, got $dnsErr", dnsErr is UnknownHostException)
        assertEquals(listOf(loopback), PrivateLanDns(fixedDns(publicIp, loopback)).lookup("dualstack.local"))

        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/models") { writeJson(it, 200, """{"models":[]}""") }
        server.start()
        try {
            val httpOrigin = "http://spoofed.local:${server.address.port}".toHttpUrl()
            val blockedClient = buildHardenedHttpClient(PrivateLanCleartextInterceptor(httpOrigin), fixedDns(publicIp))
            val callErr = runCatching {
                blockedClient.newCall(Request.Builder().url("http://spoofed.local:${server.address.port}/api/models").build()).execute()
            }.exceptionOrNull()
            assertTrue("Cleartext HTTP to spoofed.local -> public IP must fail before socket, got $callErr", callErr is UnknownHostException)

            val mixedClient = buildHardenedHttpClient(PrivateLanCleartextInterceptor(httpOrigin), fixedDns(publicIp, loopback))
            mixedClient.newCall(Request.Builder().url("http://spoofed.local:${server.address.port}/api/models").build()).execute().use { resp ->
                assertEquals(200, resp.code)
            }

            val httpsClient = buildHardenedHttpClient(PrivateLanCleartextInterceptor("https://example.com".toHttpUrl()), fixedDns(publicIp))
            assertEquals(listOf(publicIp), httpsClient.dns.lookup("example.com"))
        } finally {
            server.stop(0)
        }

        val interceptor = PrivateLanCleartextInterceptor("http://workstation.local:8667".toHttpUrl())
        val pubErr = runCatching {
            interceptor.intercept(fakeNetworkChain("http://workstation.local:8667/api/models", publicIp))
        }.exceptionOrNull()
        assertTrue("Network interceptor must reject cleartext peer on public IP, got $pubErr", pubErr is IOException)
        assertEquals(200, interceptor.intercept(fakeNetworkChain("http://workstation.local:8667/api/models", loopback)).code)

        val httpsInterceptor = PrivateLanCleartextInterceptor("https://example.com".toHttpUrl())
        assertEquals(200, httpsInterceptor.intercept(fakeNetworkChain("https://example.com/api/models", publicIp)).code)
    }

    @Test
    fun rejectedAndQuarantinedNoteSavesInvalidateOrEvictCachedNotes() {
        val engineStore = OfflineWorkspaceStore(tempFolder.newFolder("note_reject_ws"), 0L)
        val engine = SyncEngine(engineStore, StaticConnectivityObserver(false), ioDispatcher = Dispatchers.Unconfined)
        val noteA = NoteItem("notes/a.md", "notes/a.md", "A", "Today", rev = "r1", syncRev = 3L, versions = listOf(NoteVersion("current", "@current", "server A", true)))
        val noteB = NoteItem("notes/b.md", "notes/b.md", "B", "Today", rev = "r2", syncRev = 4L, versions = listOf(NoteVersion("current", "@current", "server B", true)))
        runBlocking {
            engine.seedWorkspace(emptyList(), listOf(noteA, noteB), emptyList(), emptyList())
            engine.saveNote(noteA, "bad draft A", 0)
            engine.saveNote(noteB, "local draft B", 0)
        }
        val snap = engine.snapshot.value
        val opA = snap.outbox.first { it.entityId == "notes/a.md" }
        val opB = snap.outbox.first { it.entityId == "notes/b.md" }
        val resp = SyncPushResponse(
            results = listOf(
                SyncPushOpResult(opA.opId, "rejected", error = "invalid note text"),
                SyncPushOpResult(opB.opId, "rejected", error = "note cannot be saved here"),
            ),
        )
        val outcome = SyncMutations.applyPushBatch(snap, listOf(opA, opB), resp, now = 10_000L)
        val updatedA = outcome.snapshot.notes.first { it.path == "notes/a.md" }
        // A rejected save must not blank the user's edit; it stays visible and is also kept as a draft.
        assertEquals("bad draft A", updatedA.content)
        assertEquals("bad draft A", outcome.snapshot.quarantinedOps.single { it.entityId == "notes/a.md" }.draftText)
        assertTrue("A rejected note keeps its text and a draft", outcome.snapshot.drafts.any { it.entityId == "notes/b.md" })
        assertTrue(outcome.snapshot.notes.any { it.path == "notes/b.md" })

        // Quarantining a single note op directly also invalidates the cached note and marks reset pull.
        val afterSecondSave = SyncMutations.saveNote(outcome.snapshot, dev.tona.mobile.sync.NoteSaveRequest(noteA, "huge draft", 0), now = 11_000L)
        val hugeOp = afterSecondSave.outbox.single()
        val (quarantinedSnap, _) = SyncMutations.quarantineOp(afterSecondSave, hugeOp, "4 MiB", now = 12_000L)
        val invalidatedA = quarantinedSnap.notes.first { it.path == "notes/a.md" }
        assertEquals("", invalidatedA.content)
        assertFalse(invalidatedA.bodyLoaded)
        assertTrue(quarantinedSnap.needsResetPull)
    }

    @Test
    fun rejectedAndQuarantinedTodoOpsTriggerFullResetPullAndReconcileServerState() = runBlocking {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("todo_reject_ws"), 0L)
        val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
        val serverTodo = CachedTodo(id = "t-server", title = "Authoritative title", done = false, bucket = "today", sortKey = "V")
        engine.seedWorkspace(listOf(serverTodo.toTodoItem()), emptyList(), emptyList(), emptyList())

        val phantom = engine.upsertTodo("Phantom rejected todo", "today", "", "General")
        engine.patchTodoFields("t-server", TodoFieldPatch(title = "Rejected local edit"))
        val pullRequests = mutableListOf<Pair<Long, String>>()
        val failFirstPull = AtomicBoolean(true)

        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                    SyncPushResponse(results = ops.map { SyncPushOpResult(it.opId, "rejected", error = "invalid todo data") })

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse {
                    pullRequests.add(since to epoch)
                    if (failFirstPull.compareAndSet(true, false)) {
                        throw IOException("transient pull drop")
                    }
                    return SyncDeltaResponse(cursor = 42L, epoch = "e2", reset = false, todos = listOf(serverTodo))
                }

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )

        // First sync rejects ops, sets needsResetPull=true, and fails transiently during pullDelta.
        val first = engine.syncNow()
        assertTrue(first.phase is SyncPhase.Error)
        assertTrue("needsResetPull must persist across transient pull failure", engine.snapshot.value.needsResetPull)
        assertEquals(listOf(0L to ""), pullRequests)

        // Second sync completes the forced reset pull, removing phantom todo and reverting diverged edits.
        val second = engine.syncNow()
        assertEquals(SyncPhase.Synced, second.phase)
        assertFalse(engine.snapshot.value.needsResetPull)
        assertEquals(listOf(0L to "", 0L to ""), pullRequests)
        val visible = engine.visibleTodos()
        assertEquals(listOf("t-server"), visible.map { it.id })
        assertEquals("Authoritative title", visible.single().title)
        assertTrue(visible.none { it.id == phantom.id })

        // Single HTTP 413 quarantine in pushOutbox also triggers reset pull.
        engine.patchTodoFields("t-server", TodoFieldPatch(title = "Oversized 413 edit"))
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                    throw TonaApiException(413, "Entity too large")

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse {
                    pullRequests.add(since to epoch)
                    return SyncDeltaResponse(cursor = 43L, epoch = "e2", reset = false, todos = listOf(serverTodo))
                }

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )
        val third = engine.syncNow()
        assertEquals(SyncPhase.Synced, third.phase)
        assertEquals(0L to "", pullRequests.last())
        assertEquals("Authoritative title", engine.visibleTodos().single().title)
    }

    @Test
    fun partialLocalScopeChatDeltaInvalidatesDiskCacheAndReloadsActiveChat() = runBlocking {
        val getChatCalls = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/sync") { ex ->
            writeJson(
                ex,
                200,
                """{"protocol_version":1,"cursor":10,"epoch":"e1","todos":[],"notes":[],"documents":[],"chats":[{"id":"c1","title":"Plan","updated_at":"2026-12-15T14:35:00Z","deleted":false}]}""",
            )
        }
        server.createContext("/api/chats/c1") { ex ->
            getChatCalls.incrementAndGet()
            writeJson(
                ex,
                200,
                """{"id":"c1","title":"Plan","updated":"2026-12-15T14:35:00Z","messages":[{"role":"user","content":"Shared only"}]}""",
            )
        }
        server.createContext("/api/chats/c1/canvas") { ex -> writeJson(ex, 200, """{"widgets":[]}""") }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val wsDir = tempFolder.newFolder("chat_partial_local_ws")
            val store = OfflineWorkspaceStore(wsDir, coalesceDelayMs = 60_000L)
            val engine = SyncEngine(store, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)

            val initial = ChatThread(
                id = "c1",
                title = "Plan",
                group = "today",
                updated = "14:30",
                messages = listOf(ChatMessage("m1", "user", "Shared only"), ChatMessage("m2", "assistant", "NOW_LOCAL_SECRET")),
                widgets = listOf(CanvasWidget.KeyPoints("w1", "Notes", "", listOf(KeyPointRow("k", "NOW_LOCAL_SECRET")))),
                messagesLoaded = true,
                updatedAt = "2026-12-15T14:30:00Z",
            )
            engine.seedWorkspace(emptyList(), emptyList(), emptyList(), listOf(initial))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(initial), activeChatId = "c1"))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.replaceClient(client)
            val nav = NavigationCoordinator(host, engine)
            SyncCoordinator(host, StaticConnectivityObserver(true), engine, onActiveChatInvalidated = nav::reloadChatIfInvalidated).observe()

            // First check pure reducer clears messages and widgets immediately on invalidated snapshot.
            val invalidatedSnap = SyncMutations.applyDelta(
                engine.snapshot.value,
                SyncDeltaResponse(
                    cursor = 9L,
                    epoch = "e1",
                    chats = listOf(CachedChat(id = "c1", title = "Plan", updated = "14:35", updatedAt = "2026-12-15T14:35:00Z", messagesLoaded = false)),
                ),
            )
            assertTrue(invalidatedSnap.chats.single().messages.isEmpty())
            assertTrue(invalidatedSnap.chats.single().detailInvalidated)
            val clearedUi = TonaStateReducers.mergeChatsPreservingDetails(
                existing = listOf(initial),
                incoming = invalidatedSnap.chats.map { it.toChatThread() },
                invalidatedChatIds = setOf("c1"),
            )
            assertTrue(clearedUi.single().messages.isEmpty())
            assertTrue(clearedUi.single().widgets.isEmpty())

            // End-to-end syncNow invalidates disk cache immediately and reloads active chat with only shared messages.
            engine.syncNow()
            withTimeout(3_000L) { state.first { it.activeChat?.messagesLoaded == true } }
            assertEquals(1, getChatCalls.get())
            assertEquals(listOf("Shared only"), state.value.activeChat?.messages?.map { it.text })
            assertTrue(state.value.activeChat?.widgets.orEmpty().isEmpty())
            assertFalse(engine.snapshot.value.chats.single().detailInvalidated)
            val persisted = wsDir.resolve("workspace.json").readText()
            assertFalse("Local secret must be purged durably from workspace.json", persisted.contains("NOW_LOCAL_SECRET"))
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun onlineSearchNeverFallsBackToStaleOfflineCacheOnEmptyOrLocalFilteredResponse() = runBlocking {
        val searchBody = AtomicInteger(0)
        val searchCalls = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/search") { ex ->
            searchCalls.incrementAndGet()
            val payload = if (searchBody.get() == 0) {
                """{"hits":[]}"""
            } else {
                """{"hits":[{"kind":"note","src":"notes/secret.md","title":"Secret Vault","snippet":"PIN 9999","scope":"local"}]}"""
            }
            writeJson(ex, 200, payload)
        }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("search_ws"), 0L),
                StaticConnectivityObserver(true),
                ioDispatcher = Dispatchers.Unconfined,
            )
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val cachedNote = NoteItem("notes/secret.md", "notes/secret.md", "Secret Vault", "Today", versions = listOf(NoteVersion("c", "c", "PIN 9999", true)))
            val staleHit = dev.tona.mobile.data.SearchHitItem("note", "notes/secret.md", "Secret Vault", "PIN 9999")
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(cachedNote), searchHits = listOf(staleHit)))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.replaceClient(client)
            val workspace = WorkspaceCoordinator(host, engine, onSyncNow = {}, searchDebounceMs = 0L)

            workspace.updateSearchQuery("Secret")
            withTimeout(3_000L) { state.first { it.searchHits.isEmpty() } }
            assertEquals(1, searchCalls.get())

            state.value = state.value.copy(searchHits = listOf(staleHit))
            searchBody.set(1)
            workspace.updateSearchQuery("Vault")
            withTimeout(3_000L) { state.first { it.searchHits.isEmpty() } }
            assertEquals(2, searchCalls.get())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun todoDetailTitleReconciliationAndEvictionPreventStaleWriteback() {
        // Focused without unsaved edit: sync update must reconcile draft so blur/dispose does not overwrite.
        assertEquals(
            "Updated on desktop",
            reconcileTodoTitleDraft(draft = "Original", lastSyncedTitle = "Original", incomingTitle = "Updated on desktop", titleFocused = true),
        )
        // Focused after previously committed edit was rejected and reverted by server: must reconcile back.
        assertEquals(
            "Server title",
            reconcileTodoTitleDraft(draft = "Rejected title", lastSyncedTitle = "Rejected title", incomingTitle = "Server title", titleFocused = true),
        )
        // Focused with active unsaved typing: keep user's active edit.
        assertEquals(
            "Typing now",
            reconcileTodoTitleDraft(draft = "Typing now", lastSyncedTitle = "Original", incomingTitle = "Updated on desktop", titleFocused = true),
        )
        // Unfocused: always reconcile to incoming server title.
        assertEquals(
            "Updated on desktop",
            reconcileTodoTitleDraft(draft = "Stale", lastSyncedTitle = "Original", incomingTitle = "Updated on desktop", titleFocused = false),
        )

        // Eviction clears activeTodoId and WorkspaceCoordinator blocks stale patches to evicted todo.
        val engine = SyncEngine(
            OfflineWorkspaceStore(tempFolder.newFolder("todo_evict_ws"), 0L),
            StaticConnectivityObserver(true),
            ioDispatcher = Dispatchers.Unconfined,
        )
        val t1 = TodoItem("t1", "Open task", false, "today", "", "General")
        runBlocking { engine.seedWorkspace(listOf(t1), emptyList(), emptyList(), emptyList()) }
        val deltaRemoved = SyncMutations.applyDelta(
            engine.snapshot.value,
            SyncDeltaResponse(cursor = 5L, epoch = "e1", reset = true, todos = emptyList()),
        )
        val beforeUi = TonaUiState(showOnboarding = false, todos = listOf(t1), activeTodoId = "t1")
        val afterUi = TonaStateReducers.mergeSnapshotIntoUiState(beforeUi, deltaRemoved, SyncEngine(OfflineWorkspaceStore(tempFolder.newFolder("todo_evict_empty"), 0L), StaticConnectivityObserver(true)))
        assertNull("Evicted active todo must clear activeTodoId", afterUi.activeTodoId)
        assertTrue(afterUi.todos.isEmpty())
    }

    private fun fakeNetworkChain(url: String, peerAddress: InetAddress): Interceptor.Chain {
        val req = Request.Builder().url(url).build()
        val socket = object : Socket() { override fun getInetAddress(): InetAddress = peerAddress }
        val route = Route(
            okhttp3.Address(
                req.url.host, req.url.port, Dns.SYSTEM, javax.net.SocketFactory.getDefault(),
                null, null, null, okhttp3.Authenticator.NONE, Proxy.NO_PROXY,
                listOf(Protocol.HTTP_1_1), listOf(okhttp3.ConnectionSpec.CLEARTEXT), java.net.ProxySelector.getDefault(),
            ),
            Proxy.NO_PROXY,
            InetSocketAddress(peerAddress, req.url.port),
        )
        val conn = object : Connection {
            override fun route(): Route = route
            override fun socket(): Socket = socket
            override fun handshake(): Handshake? = null
            override fun protocol(): Protocol = Protocol.HTTP_1_1
        }
        return object : Interceptor.Chain {
            override fun request(): Request = req
            override fun proceed(request: Request): Response = Response.Builder()
                .request(request).protocol(Protocol.HTTP_1_1).code(200).message("OK").body("{}".toResponseBody()).build()
            override fun connection(): Connection = conn
            override fun call(): Call = error("unused")
            override fun connectTimeoutMillis(): Int = 1000
            override fun withConnectTimeout(timeout: Int, unit: TimeUnit): Interceptor.Chain = this
            override fun readTimeoutMillis(): Int = 1000
            override fun withReadTimeout(timeout: Int, unit: TimeUnit): Interceptor.Chain = this
            override fun writeTimeoutMillis(): Int = 1000
            override fun withWriteTimeout(timeout: Int, unit: TimeUnit): Interceptor.Chain = this
        }
    }
}
