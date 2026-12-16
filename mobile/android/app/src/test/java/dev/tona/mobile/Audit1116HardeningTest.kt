// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AesGcmSessionCipher
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DecryptResult
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.DocumentPreviewData
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.SyncCoordinator
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaRemoteDetailActions
import dev.tona.mobile.data.TonaStateReducers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedChat
import dev.tona.mobile.sync.CachedChatMessage
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.FractionalIndex
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMerge
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncWireMappers
import dev.tona.mobile.sync.WorkspaceSnapshot
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.emptyFlow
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
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.io.IOException
import java.net.InetSocketAddress
import java.security.InvalidKeyException
import java.security.KeyStoreException
import java.security.ProviderException
import java.security.UnrecoverableKeyException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import javax.crypto.KeyGenerator

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1116HardeningTest {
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
    fun hydratedChatShrinkAndEmptyRedactionReplaceCachedAndUiMessages() {
        val m1 = CachedChatMessage("m1", "user", "Public")
        val m2 = CachedChatMessage("m2", "assistant", "Local secret")
        val existingCached = listOf(CachedChat("c1", "Thread", messages = listOf(m1, m2), messagesLoaded = true))

        // List stub (messagesLoaded = false) preserves cached messages in mergeChats.
        val stubMerged = SyncMerge.mergeChats(existingCached, listOf(CachedChat("c1", "Thread", messagesLoaded = false)))
        assertEquals(2, stubMerged.single().messages.size)

        // Hydrated compaction (2 -> 1) and full redaction (1 -> 0) replace messages in upsertChat and mergeChats.
        val shrunk = SyncMerge.upsertChat(existingCached, CachedChat("c1", "Thread", messages = listOf(m1), messagesLoaded = true))
        assertEquals(listOf(m1), shrunk.single().messages)
        val emptied = SyncMerge.upsertChat(shrunk, CachedChat("c1", "Thread", messages = emptyList(), messagesLoaded = true))
        assertTrue(emptied.single().messages.isEmpty())
        assertTrue(emptied.single().messagesLoaded)
        val mergedEmpty = SyncMerge.mergeChats(existingCached, listOf(CachedChat("c1", "Thread", messages = emptyList(), messagesLoaded = true)))
        assertTrue(mergedEmpty.single().messages.isEmpty())

        // mergeChatsPreservingDetails preserves stubs and active streams, but applies hydrated shrinks/empties.
        val uiExisting = listOf(
            ChatThread("c1", "Thread", "today", "now", listOf(ChatMessage("1", "user", "A"), ChatMessage("2", "assistant", "B")), emptyList(), true),
        )
        val stubUi = TonaStateReducers.mergeChatsPreservingDetails(
            uiExisting,
            listOf(ChatThread("c1", "Thread", "today", "now", emptyList(), emptyList(), messagesLoaded = false)),
        )
        assertEquals(2, stubUi.single().messages.size)

        val shrunkUi = TonaStateReducers.mergeChatsPreservingDetails(
            uiExisting,
            listOf(ChatThread("c1", "Thread", "today", "now", listOf(ChatMessage("1", "user", "A")), emptyList(), messagesLoaded = true)),
        )
        assertEquals(1, shrunkUi.single().messages.size)

        val emptiedUi = TonaStateReducers.mergeChatsPreservingDetails(
            shrunkUi,
            listOf(ChatThread("c1", "Thread", "today", "now", emptyList(), emptyList(), messagesLoaded = true)),
        )
        assertTrue(emptiedUi.single().messages.isEmpty())

        val streamingExisting = listOf(
            ChatThread("c1", "Thread", "today", "now", listOf(ChatMessage("s", "assistant", "Part", streaming = true)), emptyList(), true),
        )
        val duringStream = TonaStateReducers.mergeChatsPreservingDetails(
            streamingExisting,
            listOf(ChatThread("c1", "Thread", "today", "now", emptyList(), emptyList(), messagesLoaded = true)),
            isStreaming = true,
            activeChatId = "c1",
        )
        assertEquals(1, duringStream.single().messages.size)
    }

    @Test
    fun fetchRemoteSnapshotAppliesRedactionAndDoesNotClobberOnTransientHydrationError() = runBlocking {
        val chatResponseMode = AtomicReference("redacted_all")
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/devices/info") { writeJson(it, 200, """{"api_version":1,"min_client_api":1,"capabilities":["sync_v1"]}""") }
        server.createContext("/api/models") { writeJson(it, 200, """{"models":[]}""") }
        server.createContext("/api/sync") {
            writeJson(it, 200, """{"protocol_version":1,"cursor":2,"epoch":"e1","todos":[],"notes":[],"documents":[],"chats":[{"id":"c1","title":"Thread"}]}""")
        }
        server.createContext("/api/chats/c1") { ex ->
            when (chatResponseMode.get()) {
                "redacted_one" -> writeJson(ex, 200, """{"id":"c1","title":"Thread","messages":[{"role":"user","content":"Keep"}]}""")
                "emptied" -> writeJson(ex, 200, """{"id":"c1","title":"Thread","messages":[]}""")
                "redacted_all" -> writeJson(ex, 200, """{"id":"c1","title":"Thread","messages":[{"role":"user","content":"Secret","scope":"local"}]}""")
                else -> writeJson(ex, 500, """{"message":"transient"}""")
            }
        }
        server.createContext("/api/chats/c1/canvas") { writeJson(it, 200, """{"widgets":[]}""") }
        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("f1_e2e_ws"), coalesceDelayMs = 0L)
            wsStore.save(WorkspaceSnapshot(syncCursor = 1L, syncEpoch = "e1"))
            val engine = SyncEngine(
                wsStore,
                StaticConnectivityObserver(true),
                ioDispatcher = Dispatchers.Unconfined,
            )
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            engine.attachTransport(client)
            val initial = ChatThread(
                "c1",
                "Thread",
                "today",
                "now",
                listOf(ChatMessage("m1", "user", "Keep"), ChatMessage("m2", "assistant", "Secret")),
                emptyList(),
                messagesLoaded = true,
            )
            engine.seedWorkspace(emptyList(), emptyList(), emptyList(), listOf(initial))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, chats = listOf(initial), activeChatId = "c1"))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.replaceClient(client)
            SyncCoordinator(host, StaticConnectivityObserver(true), engine).observe()

            // Transient HTTP 500 on GET /api/chats/c1 must keep cached 2 messages (never upsert stub).
            chatResponseMode.set("error")
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertEquals(2, engine.visibleChats().single().messages.size)
            assertEquals(2, state.value.chats.single().messages.size)

            // Redacted to 1 message must shrink both SyncEngine and UI state.
            chatResponseMode.set("redacted_one")
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertEquals(1, engine.visibleChats().single().messages.size)
            assertEquals(1, state.value.chats.single().messages.size)

            // Emptied chat (0 messages) must clear messages in both SyncEngine and UI state.
            chatResponseMode.set("emptied")
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertTrue(engine.visibleChats().single().messages.isEmpty())
            assertTrue(state.value.chats.single().messages.isEmpty())

            // All-local chat must be evicted completely from both SyncEngine and UI state.
            chatResponseMode.set("redacted_all")
            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
            assertTrue(engine.visibleChats().isEmpty())
            assertTrue(state.value.chats.isEmpty())
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun http403And404EvictDocumentNoteVersionAndChatWithoutRevokingSession() = runBlocking {
        val statusCode = AtomicInteger(403)
        val server = startEvictionServer(statusCode)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            for (code in listOf(403, 404)) {
                statusCode.set(code)
                verifyEntityEvictionsForCode(code, server.address.port, scope)
            }
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    private suspend fun verifyEntityEvictionsForCode(code: Int, port: Int, scope: CoroutineScope) {
        val engine = SyncEngine(
            OfflineWorkspaceStore(tempFolder.newFolder("f2_evict_$code"), coalesceDelayMs = 0L),
            StaticConnectivityObserver(true),
            ioDispatcher = Dispatchers.Unconfined,
        )
        val client = TonaClient("http://127.0.0.1:$port", cookieHeader = "tona_app_8667=ok")
        engine.attachTransport(client)
        val doc = DocumentItem("d1", "Doc", "d.pdf", "Inbox", "2026-01-01", "1 pp", 1, "", emptyList())
        val note1 = NoteItem("n1.md", "n1.md", "N1", "now", versions = listOf(NoteVersion("current", "@current", "body", true)))
        val note2 = NoteItem(
            "n2.md",
            "n2.md",
            "N2",
            "now",
            versions = listOf(NoteVersion("v1", "v1", "", false), NoteVersion("current", "@current", "body", true)),
        )
        val chat1 = ChatThread("c-select", "Select", "today", "now", listOf(ChatMessage("1", "user", "hi")), emptyList())
        val chat2 = ChatThread("c-hydrate", "Hydrate", "today", "now", listOf(ChatMessage("2", "user", "hi")), emptyList())
        val chat3 = ChatThread("c-stream", "Stream", "today", "now", listOf(ChatMessage("3", "user", "hi")), emptyList())
        val chat4 = ChatThread("c-post", "PostStream", "today", "now", listOf(ChatMessage("4", "user", "hi")), emptyList())
        engine.seedWorkspace(emptyList(), listOf(note1, note2), listOf(doc), listOf(chat1, chat2, chat3, chat4))
        val docPreview = MutableStateFlow<DocumentPreviewData?>(DocumentPreviewData("d1", 1, byteArrayOf(7)))
        val state = MutableStateFlow(
            TonaUiState(
                showOnboarding = false,
                documents = listOf(doc),
                activeDocId = "d1",
                notes = listOf(note1, note2),
                activeNoteId = "n1.md",
                chats = listOf(chat1, chat2, chat3, chat4),
                activeChatId = "c-select",
            ),
        )
        val host = SessionHost(scope, state, MutableStateFlow(""), docPreview, { "" }, { a, b -> "$a $b" })
        host.replaceClient(client)

        assertFalse(TonaRemoteDetailActions.loadDocumentDetailAndCache(client, engine, "d1", state, docPreview))
        assertNull("HTTP $code must clear docPreview", docPreview.value)
        assertTrue("HTTP $code must evict doc from engine", engine.visibleDocuments().isEmpty())
        assertTrue("HTTP $code must evict doc from state", state.value.documents.isEmpty())

        TonaRemoteDetailActions.loadNoteDetailAndCache(client, engine, note1, state)
        assertTrue("HTTP $code must evict note1 from engine", engine.visibleNotes().none { it.path == "n1.md" })
        assertTrue("HTTP $code must evict note1 from state", state.value.notes.none { it.path == "n1.md" })

        TonaRemoteDetailActions.loadNoteVersionBody(client, engine, note2, "v1", state)
        assertTrue("HTTP $code must evict note2 from engine", engine.visibleNotes().none { it.path == "n2.md" })
        assertTrue("HTTP $code must evict note2 from state", state.value.notes.none { it.path == "n2.md" })

        NavigationCoordinator(host, engine).selectChat("c-select")
        waitForCondition { engine.visibleChats().none { it.id == "c-select" } && state.value.chats.none { it.id == "c-select" } }

        state.value = state.value.copy(activeChatId = "c-hydrate")
        TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)
        assertTrue("HTTP $code must evict hydrated chat from engine", engine.visibleChats().none { it.id == "c-hydrate" })
        assertTrue("HTTP $code must evict hydrated chat from state", state.value.chats.none { it.id == "c-hydrate" })

        state.value = state.value.copy(activeChatId = "c-stream")
        TonaRemoteDetailActions.streamLiveMessage(client, engine, "ping", state, host.streamingText)
        assertTrue("HTTP $code must evict streamed chat from engine", engine.visibleChats().none { it.id == "c-stream" })
        assertTrue("HTTP $code must evict streamed chat from state", state.value.chats.none { it.id == "c-stream" })
        assertFalse("HTTP $code must clear isStreaming", state.value.isStreaming)

        state.value = state.value.copy(activeChatId = "c-post")
        TonaRemoteDetailActions.streamLiveMessage(client, engine, "ping", state, host.streamingText)
        assertTrue("Post-stream HTTP $code must evict chat from engine", engine.visibleChats().none { it.id == "c-post" })
        assertTrue("Post-stream HTTP $code must evict chat from state", state.value.chats.none { it.id == "c-post" })
        assertFalse("Entity HTTP $code must NOT revoke session", state.value.authRevoked)
    }

    @Test
    fun sessionStoreRetriesKeystoreInitAndCipherPreservesBlobOnKeyStoreAndIoErrors() = runBlocking {
        val securePrefs = testPrefs("a1116_f3_sec_${System.nanoTime()}")
        val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
        val workingCipher = AesGcmSessionCipher.forTestKey(key)

        // 1. SessionStore retries after transient openSecureStorage == null instead of latching.
        val openReady = AtomicBoolean(false)
        val openAttempts = AtomicInteger(0)
        val retryingStore = SessionStore(app())
        retryingStore.secureStorageOpenerForTest = {
            openAttempts.incrementAndGet()
            if (openReady.get()) securePrefs to workingCipher else null
        }
        assertTrue(retryingStore.keystoreUnavailable)
        assertNull(retryingStore.loadSession())
        assertTrue(openAttempts.get() >= 2)

        openReady.set(true)
        assertFalse("Recovered Keystore must flip keystoreUnavailable to false", retryingStore.keystoreUnavailable)
        val session = StoredSession("Studio", "https://tona.example.com", "tona_app=tok", "HTTPS", "devtok", "dev-1")
        assertTrue("saveSession must persist once Keystore recovers", retryingStore.saveSession(session))
        assertTrue(securePrefs.contains(SessionStore.KEY_SESSION_BLOB))

        // 2. KeyStoreException and IOException map to TransientError (preserving blob) and encrypt catches IOException.
        val failureToThrow = AtomicReference<Throwable?>(null)
        val flakyCipher = AesGcmSessionCipher {
            failureToThrow.get()?.let { throw it }
            key
        }
        val envelope = workingCipher.encrypt("""{"base_url":"https://tona.example.com","session_cookie":"tona_app=tok"}""", SessionStore.SESSION_AAD)!!
        val uiPrefs = testPrefs("a1116_f3_ui_${System.nanoTime()}")

        for (transientErr in listOf(KeyStoreException("TEE busy"), IOException("Keystore IPC IO"), ProviderException("Binder dead"))) {
            failureToThrow.set(transientErr)
            assertEquals(
                "Expected TransientError for ${transientErr::class.simpleName}",
                DecryptResult.TransientError,
                flakyCipher.decryptDetailed(envelope, SessionStore.SESSION_AAD),
            )
            assertNull("encrypt must catch ${transientErr::class.simpleName}", flakyCipher.encrypt("secret", SessionStore.SESSION_AAD))
            val checkStore = SessionStore(securePrefs, uiPrefs, flakyCipher, keystoreUnavailable = false, ioDispatcher = Dispatchers.Unconfined)
            assertNull(checkStore.loadSession())
            assertTrue("Transient ${transientErr::class.simpleName} must preserve persisted blob", securePrefs.contains(SessionStore.KEY_SESSION_BLOB))
        }

        // Permanent key invalidation and tampered ciphertext map to Corrupt.
        for (permanentErr in listOf(UnrecoverableKeyException("gone"), InvalidKeyException("invalid"))) {
            failureToThrow.set(permanentErr)
            assertEquals(DecryptResult.Corrupt, flakyCipher.decryptDetailed(envelope, SessionStore.SESSION_AAD))
        }
        failureToThrow.set(null)
        assertEquals(DecryptResult.Corrupt, flakyCipher.decryptDetailed(envelope, "wrong-aad"))
        val restored = SessionStore(securePrefs, uiPrefs, workingCipher, keystoreUnavailable = false, ioDispatcher = Dispatchers.Unconfined)
        assertEquals(session, restored.loadSession())
    }

    @Test
    fun upsertTodoAndParsersHandleInvalidAndZeroFloorSortKeysWithoutCrash() {
        val badTodos = listOf(
            CachedTodo(id = "bad1", title = "Zero", done = false, sortKey = "0"),
            CachedTodo(id = "bad2", title = "ZeroZero", done = false, sortKey = "00"),
            CachedTodo(id = "bad3", title = "Bang", done = false, sortKey = "!bad"),
            CachedTodo(id = "bad4", title = "TrailZero", done = false, sortKey = "V0"),
            CachedTodo(id = "good1", title = "Valid", done = false, sortKey = "V"),
        )
        val (snap1, created1) = SyncMutations.upsertTodo(WorkspaceSnapshot(todos = badTodos), "New", "today", "", "General", 1000L)
        assertTrue(FractionalIndex.isValidKey(created1.sortKey))
        assertTrue("New key '${created1.sortKey}' must sort before 'V'", created1.sortKey < "V")
        assertEquals(6, snap1.todos.size)

        val onlyBad = listOf(
            CachedTodo(id = "z1", title = "Zero", done = false, sortKey = "0"),
            CachedTodo(id = "z2", title = "Space", done = false, sortKey = " !"),
        )
        val (_, created2) = SyncMutations.upsertTodo(WorkspaceSnapshot(todos = onlyBad), "Fallback", "today", "", "General", 2000L)
        assertEquals("V", created2.sortKey)

        val rawJson = TonaJsonMappers.parseObject(
            """
            {
              "protocol_version": 1,
              "cursor": 5,
              "todos": [
                {"id": "t-zero", "title": "Zero", "sort_key": "0"},
                {"id": "t-bang", "title": "Bang", "sort_key": "!bad"},
                {"id": "t-trail", "title": "Trail", "sort_key": "A0"},
                {"id": "t-ok", "title": "Ok", "sort_key": "01"}
              ]
            }
            """.trimIndent(),
        )
        val deltaTodos = SyncWireMappers.parseDeltaResponse(rawJson).todos.associateBy { it.id }
        assertEquals("V", deltaTodos.getValue("t-zero").sortKey)
        assertEquals("V", deltaTodos.getValue("t-bang").sortKey)
        assertEquals("V", deltaTodos.getValue("t-trail").sortKey)
        assertEquals("01", deltaTodos.getValue("t-ok").sortKey)

        val restTodos = TonaJsonMappers.parseTodos(rawJson).associateBy { it.id }
        assertEquals("V", restTodos.getValue("t-zero").sortKey)
        assertEquals("V", restTodos.getValue("t-bang").sortKey)
        assertEquals("V", restTodos.getValue("t-trail").sortKey)
        assertEquals("01", restTodos.getValue("t-ok").sortKey)
    }

    @Test
    fun revocationAndSignOutWhileBiometricLockedClearLockAndBiometricError() = runBlocking {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val prefs = testPrefs("a1116_f5_${System.nanoTime()}")
            val store = SessionStore(null, prefs, keystoreUnavailable = true, ioDispatcher = Dispatchers.Unconfined)
            val engine = SyncEngine(
                OfflineWorkspaceStore(tempFolder.newFolder("f5_lock_ws"), coalesceDelayMs = 0L),
                StaticConnectivityObserver(true),
                ioDispatcher = Dispatchers.Unconfined,
            )
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, biometricEnabled = true))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            val auth = AuthCoordinator(host, store, engine, enableNsdDiscovery = false, discoverServers = { emptyFlow() })
            auth.observeRevocations()

            auth.lockIfBiometricEnabled()
            auth.setBiometricError("Fingerprint failed")
            assertTrue(state.value.isLocked)
            assertEquals("Fingerprint failed", state.value.biometricError)

            // Background revocation (e.g. ShareReceiverActivity) clears session and emits revocation event.
            store.clearSession()
            store.notifyAuthRevoked()
            waitForCondition { state.value.showOnboarding && state.value.authRevoked }
            assertFalse("Revocation while locked must clear isLocked", state.value.isLocked)
            assertNull("Revocation while locked must clear biometricError", state.value.biometricError)

            // Direct clearLocalSignOutState while locked also clears lock and biometricError.
            state.value = state.value.copy(showOnboarding = false, isLocked = true, biometricError = "Retry")
            TonaRemoteActions.clearLocalSignOutState(engine, store, state, "Signed out")
            assertTrue(state.value.showOnboarding)
            assertFalse("clearLocalSignOutState must clear isLocked", state.value.isLocked)
            assertNull("clearLocalSignOutState must clear biometricError", state.value.biometricError)
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }

    private fun startEvictionServer(statusCode: AtomicInteger): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/devices/info") { writeJson(it, 200, """{"api_version":1,"min_client_api":1,"capabilities":["sync_v1"]}""") }
        server.createContext("/api/models") { writeJson(it, 200, """{"models":[]}""") }
        server.createContext("/api/sync") {
            writeJson(it, 200, """{"protocol_version":1,"cursor":1,"epoch":"e1","todos":[],"notes":[],"documents":[],"chats":[]}""")
        }
        server.createContext("/api/documents/d1") { writeJson(it, statusCode.get(), """{"message":"denied"}""") }
        server.createContext("/api/notes/page") { writeJson(it, statusCode.get(), """{"message":"denied"}""") }
        server.createContext("/api/notes/version") { writeJson(it, statusCode.get(), """{"message":"denied"}""") }
        server.createContext("/api/chats/c-select") { writeJson(it, statusCode.get(), """{"message":"denied"}""") }
        server.createContext("/api/chats/c-hydrate") { writeJson(it, statusCode.get(), """{"message":"denied"}""") }
        server.createContext("/api/chats/c-stream/messages") { writeJson(it, statusCode.get(), """{"message":"denied"}""") }
        server.createContext("/api/chats/c-stream") { writeJson(it, statusCode.get(), """{"message":"denied"}""") }
        server.createContext("/api/chats/c-post/messages") { ex ->
            ex.responseHeaders.add("Content-Type", "text/event-stream")
            ex.sendResponseHeaders(200, 0)
            ex.responseBody.use { it.write("event: delta\ndata: {\"text\":\"ok\"}\n\n".toByteArray(Charsets.UTF_8)) }
        }
        server.createContext("/api/chats/c-post") { writeJson(it, statusCode.get(), """{"message":"denied"}""") }
        server.start()
        return server
    }

    private fun writeJson(ex: HttpExchange, code: Int, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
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
