// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class Audit1035HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun fetchRemoteSnapshotKeepsSyncV1AuthoritativeAndSkipsUnfilteredRestLists() = runTest {
        val restListCalls = AtomicInteger(0)
        val server = startMockServer { path ->
            when (path) {
                "/api/devices/info" -> """{"api_version":1,"min_client_api":1,"capabilities":["sync_v1"]}"""
                "/api/sync" -> """
                    {
                      "protocol_version": 1,
                      "cursor": 5,
                      "epoch": "ep-1035",
                      "chats": [{"id": "chat-shared", "title": "Shared Chat", "updated_at": "2026-11-01T10:00:00Z"}],
                      "documents": [{"id": "doc-shared", "title": "Shared Invoice", "folder": "Invoices", "state": "filed", "updated_at": "2026-11-01T10:00:00Z"}],
                      "notes": [{"path": "Shared/Note", "rev": 1, "deleted": false, "updated_at": "2026-11-01T10:00:00Z"}],
                      "todos": []
                    }
                """.trimIndent()
                "/api/models" -> """{"models":[{"id":"m1","name":"Ornith","state":"loaded"}]}"""
                "/api/chats/chat-shared" -> """{"id":"chat-shared","title":"Shared Chat","messages":[{"role":"user","content":"Hello"}]}"""
                "/api/chats/chat-shared/canvas" -> """{"widgets":[]}"""
                "/api/chats" -> {
                    restListCalls.incrementAndGet()
                    """{"chats":[{"id":"chat-shared","title":"Shared Chat"},{"id":"chat-local","title":"Secret Local Chat"}]}"""
                }
                "/api/documents" -> {
                    restListCalls.incrementAndGet()
                    """{"documents":[{"id":"doc-shared","title":"Shared Invoice"},{"id":"doc-local","title":"Secret Local Doc","scope":"local"}]}"""
                }
                "/api/notes" -> {
                    restListCalls.incrementAndGet()
                    """{"tree":[{"path":"Shared/Note","name":"Note"},{"path":"Private","name":"Private","scope":"local","children":[{"path":"Private/Secret","name":"Secret"}]}]}"""
                }
                "/api/todos" -> {
                    restListCalls.incrementAndGet()
                    """{"todos":[]}"""
                }
                else -> "{}"
            }
        }
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("sync_v1_auth_1035"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            engine.attachTransport(client)
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))

            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)

            assertEquals("sync_v1 must stay authoritative without calling unfiltered REST list endpoints", 0, restListCalls.get())
            assertEquals(listOf("chat-shared"), state.value.chats.map { it.id })
            assertEquals(listOf("doc-shared"), state.value.documents.map { it.id })
            assertEquals(listOf("Shared/Note"), state.value.notes.map { it.path })
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun restFallbackFiltersLocalScopeDocumentsAndNotesSubtree() = runTest {
        val server = startMockServer { path ->
            when (path) {
                "/api/devices/info" -> """{"api_version":1,"min_client_api":1,"capabilities":[]}"""
                "/api/models" -> """{"models":[{"id":"m1","name":"Ornith","state":"loaded"}]}"""
                "/api/chats" -> """{"chats":[{"id":"chat-shared","title":"Shared Chat"}]}"""
                "/api/chats/chat-shared" -> """{"id":"chat-shared","title":"Shared Chat","messages":[]}"""
                "/api/chats/chat-shared/canvas" -> """{"widgets":[]}"""
                "/api/todos" -> """{"todos":[]}"""
                "/api/documents" -> """
                    {
                      "documents": [
                        {"id": "doc-shared", "title": "Public Invoice", "scope": "shared"},
                        {"id": "doc-local", "title": "Private Salary", "scope": "local"}
                      ]
                    }
                """.trimIndent()
                "/api/notes" -> """
                    {
                      "tree": [
                        {"path": "Welcome", "name": "Welcome", "children": []},
                        {
                          "path": "Private",
                          "name": "Private",
                          "scope": "local",
                          "children": [
                            {"path": "Private/Child", "name": "Child", "children": [{"path": "Private/Child/Deep", "name": "Deep"}]}
                          ]
                        }
                      ]
                    }
                """.trimIndent()
                else -> "{}"
            }
        }
        try {
            val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("rest_fallback_1035"), coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            engine.attachTransport(client)
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))

            TonaRemoteActions.fetchRemoteSnapshot(client, engine, state)

            assertEquals(listOf("doc-shared"), state.value.documents.map { it.id })
            assertEquals(listOf("Welcome"), state.value.notes.map { it.path })
            assertTrue(state.value.notes.none { it.path.startsWith("Private") })
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun mappersSkipLocalScopeDocumentsAndLocalNoteSubtrees() {
        val docsJson = TonaJsonMappers.parseObject(
            """{"documents":[{"id":"d1","title":"Shared"},{"id":"d2","title":"Local","scope":"local"}]}""",
        )
        assertEquals(listOf("d1"), TonaJsonMappers.parseDocuments(docsJson).map { it.id })

        val treeJson = TonaJsonMappers.parseObject(
            """
            {
              "tree": [
                {"path": "Public", "name": "Public", "children": [{"path": "Public/Sub", "name": "Sub"}]},
                {"path": "SecretRoot", "name": "SecretRoot", "scope": "local", "children": [{"path": "SecretRoot/Inherited", "name": "Inherited"}]}
              ]
            }
            """.trimIndent(),
        )
        assertEquals(listOf("Public", "Public/Sub"), TonaJsonMappers.parseNotesTree(treeJson).map { it.path })
    }

    private fun startMockServer(handler: (String) -> String): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val body = handler(ex.requestURI.path).toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        return server
    }
}
