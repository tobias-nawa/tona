// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaStateReducers
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedChat
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class Audit879Wave7Test {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun resolveActiveChatIdClearsWhenLastChatDeletedUnlessStreaming() {
        val c1 = ChatThread("c1", "First", "today", "10:00", emptyList(), emptyList())
        val c2 = ChatThread("c2", "Second", "today", "09:00", emptyList(), emptyList())

        assertNull(TonaStateReducers.resolveActiveChatId("c1", emptyList(), isStreaming = false))
        assertEquals("c1", TonaStateReducers.resolveActiveChatId("c1", emptyList(), isStreaming = true))
        assertEquals("c1", TonaStateReducers.resolveActiveChatId("c2", listOf(c1), isStreaming = false))
        assertEquals("c2", TonaStateReducers.resolveActiveChatId("c2", listOf(c1, c2), isStreaming = false))
        assertNull(TonaStateReducers.resolveActiveChatId(null, emptyList(), isStreaming = false))
    }

    @Test
    fun mergeSnapshotIntoUiStateReconcilesDeletedActiveChat() = runTest {
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("wave7_chat_reconcile"), coalesceDelayMs = 0L)
        val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
        val c1 = ChatThread("c1", "First", "today", "10:00", listOf(ChatMessage("m1", "user", "Hi")), emptyList())
        val c2 = ChatThread("c2", "Second", "today", "09:00", listOf(ChatMessage("m2", "user", "Hey")), emptyList())
        engine.seedWorkspace(emptyList(), emptyList(), emptyList(), listOf(c1, c2))

        // Before any authoritative sync, activeChatId remains untouched.
        val preSyncState = TonaUiState(showOnboarding = false, chats = listOf(c1, c2), activeChatId = "c2")
        val preMerged = TonaRemoteActions.mergeSnapshotIntoUiState(preSyncState, engine.snapshot.value, engine)
        assertEquals("c2", preMerged.activeChatId)

        // Authoritative sync deleting c2 falls back to c1.
        var delta = SyncDeltaResponse(
            cursor = 10L,
            epoch = "ep-1",
            chats = listOf(
                CachedChat(id = "c1", title = "First"),
                CachedChat(id = "c2", title = "Second", deleted = true),
            ),
        )
        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>) = SyncPushResponse(emptyList())
                override suspend fun pullSync(since: Long, epoch: String) = delta
                override suspend fun uploadDocument(filename: String, bytes: ByteArray) = error("unused")
            },
        )
        engine.syncNow()
        val afterFirstDelete = TonaRemoteActions.mergeSnapshotIntoUiState(preSyncState, engine.snapshot.value, engine)
        assertEquals(listOf("c1"), afterFirstDelete.chats.map { it.id })
        assertEquals("c1", afterFirstDelete.activeChatId)

        // Authoritative sync deleting the last remaining chat clears activeChatId to null.
        delta = SyncDeltaResponse(
            cursor = 11L,
            epoch = "ep-1",
            chats = listOf(CachedChat(id = "c1", title = "First", deleted = true)),
        )
        engine.syncNow()
        val afterLastDelete = TonaRemoteActions.mergeSnapshotIntoUiState(afterFirstDelete, engine.snapshot.value, engine)
        assertTrue(afterLastDelete.chats.isEmpty())
        assertNull(afterLastDelete.activeChatId)

        // While streaming, keep the active chat alive even if the delta omits it.
        val streamingCur = afterFirstDelete.copy(isStreaming = true)
        val duringStream = TonaRemoteActions.mergeSnapshotIntoUiState(streamingCur, engine.snapshot.value, engine)
        assertEquals("c1", duringStream.activeChatId)
        assertEquals(listOf("c1"), duringStream.chats.map { it.id })
    }

    @Test
    fun streamLiveMessageCreatesNewChatWhenActiveChatIdIsDangling() = runTest {
        val hitDeletedEndpoint = AtomicBoolean(false)
        val createCount = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val path = ex.requestURI.path
            val method = ex.requestMethod
            when {
                method == "POST" && path == "/api/chats" -> {
                    createCount.incrementAndGet()
                    val body = """{"id":"c-fresh","title":"Hello","messages":[]}""".toByteArray(Charsets.UTF_8)
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                path == "/api/chats/c-deleted/messages" -> {
                    hitDeletedEndpoint.set(true)
                    ex.sendResponseHeaders(404, -1)
                    ex.close()
                }
                method == "POST" && path == "/api/chats/c-fresh/messages" -> {
                    val sse = "event: delta\ndata: {\"text\":\"Fresh reply\"}\n\nevent: done\ndata: {\"content\":\"Fresh reply\"}\n\n"
                        .toByteArray(Charsets.UTF_8)
                    ex.responseHeaders.add("Content-Type", "text/event-stream")
                    ex.sendResponseHeaders(200, sse.size.toLong())
                    ex.responseBody.use { it.write(sse) }
                }
                method == "GET" && path == "/api/chats/c-fresh" -> {
                    val body = """{"id":"c-fresh","title":"Hello","messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Fresh reply"}]}"""
                        .toByteArray(Charsets.UTF_8)
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                else -> {
                    val body = """{"widgets":[]}""".toByteArray(Charsets.UTF_8)
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
            }
        }
        server.start()
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("wave7_dangling_chat"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val state = MutableStateFlow(
                TonaUiState(
                    showOnboarding = false,
                    chats = emptyList(),
                    activeChatId = "c-deleted",
                ),
            )
            val streamingText = MutableStateFlow("")

            TonaRemoteActions.streamLiveMessage(client, engine, "Hello", state, streamingText)

            assertFalse("Dangling chat endpoint must never be called", hitDeletedEndpoint.get())
            assertEquals(1, createCount.get())
            assertEquals("c-fresh", state.value.activeChatId)
            assertEquals("Fresh reply", state.value.activeChat?.messages?.lastOrNull()?.text)
        } finally {
            server.stop(0)
        }
    }
}
