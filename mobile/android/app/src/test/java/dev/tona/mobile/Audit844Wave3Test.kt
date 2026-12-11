// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.DocumentLineItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.PairingParseResult
import dev.tona.mobile.data.PairingUrl
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicReference

class Audit844Wave3Test {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun parseSearchHitsReadsSrcFirstAndFallsBackToRefAndId() {
        val raw = """
            {
              "hits": [
                {"kind": "note", "src": "ops/runbook.md", "title": "Runbook", "snippet": "Deploy steps"},
                {"kind": "document", "src": "doc-42", "page": 1, "title": "Invoice", "snippet": "Page 1"},
                {"kind": "document", "src": "doc-42", "page": 2, "title": "Invoice", "snippet": "Page 2"},
                {"kind": "chat", "ref": "chat-7", "title": "Legacy ref", "snippet": "Old wire"},
                {"kind": "chat", "id": "chat-8", "name": "Legacy id", "snippet": "Fallback"}
              ]
            }
        """.trimIndent()

        val hits = TonaJsonMappers.parseSearchHits(TonaJsonMappers.parseObject(raw))
        assertEquals(5, hits.size)
        assertEquals("ops/runbook.md", hits[0].id)
        assertEquals("doc-42", hits[1].id)
        assertEquals("doc-42", hits[2].id)
        assertEquals("chat-7", hits[3].id)
        assertEquals("chat-8", hits[4].id)
        assertEquals("Legacy id", hits[4].title)
    }

    @Test
    fun parseDocumentObjectMatchesGoWireLineItems() {
        val goDocRaw = """
            {
              "id": "doc-1",
              "orig_name": "invoice-2026.pdf",
              "title": "",
              "folder": "Taxes",
              "doc_date": "2026-03-14",
              "updated_at": "2026-03-15T10:00:00Z",
              "page_count": 3,
              "pages": [{"page": 1, "text": "p1"}, {"page": 2, "text": "p2"}],
              "amount": "149.50",
              "currency": "EUR",
              "summary": "Hosting invoice",
              "line_items": [
                {"line_no": 1, "service": "Compute", "amount": 100.0, "currency": "EUR"},
                {"line_no": 2, "service": "Storage", "amount": 49.5, "currency": "EUR"}
              ],
              "fields": [
                {"key": "sender", "value": "Acme Cloud"}
              ]
            }
        """.trimIndent()
        val goDoc = TonaJsonMappers.parseDocumentObject(TonaJsonMappers.parseObject(goDocRaw))
        assertNotNull(goDoc)
        assertEquals("invoice-2026.pdf", goDoc!!.filename)
        assertEquals("invoice-2026.pdf", goDoc.title)
        assertEquals(3, goDoc.pages)
        assertEquals("2026-03-14", goDoc.date)
        assertEquals("EUR 149.50", goDoc.amount)
        assertEquals(
            listOf(
                DocumentLineItem("Compute", "EUR 100.00"),
                DocumentLineItem("Storage", "EUR 49.50"),
            ),
            goDoc.lineItems,
        )
    }

    @Test
    fun parseDocumentObjectMatchesFieldsArrayAndLegacyObject() {
        val fieldsArrayRaw = """
            {
              "id": "doc-2",
              "orig_name": "tax-letter.pdf",
              "title": "Tax Letter",
              "updated_at": "2026-04-01T08:00:00Z",
              "page_count": 2,
              "fields": [
                {"key": "sender", "value": "Finanzamt"},
                {"key": "amount", "value": "320.00", "currency": "EUR"}
              ]
            }
        """.trimIndent()
        val fieldsDoc = TonaJsonMappers.parseDocumentObject(TonaJsonMappers.parseObject(fieldsArrayRaw))!!
        assertEquals("2026-04-01T08:00:00Z", fieldsDoc.date)
        assertEquals(2, fieldsDoc.pages)
        assertEquals("2 pp", fieldsDoc.amount)
        assertEquals(
            listOf(
                DocumentLineItem("sender", "Finanzamt"),
                DocumentLineItem("amount", "EUR 320.00"),
            ),
            fieldsDoc.lineItems,
        )

        val legacyRaw = """
            {
              "id": "doc-3",
              "filename": "legacy.pdf",
              "title": "Legacy",
              "created_at": "2026-01-10T09:00:00Z",
              "pages": 4,
              "fields": {"Vendor": "Old Co", "Total": "50 EUR"}
            }
        """.trimIndent()
        val legacyDoc = TonaJsonMappers.parseDocumentObject(TonaJsonMappers.parseObject(legacyRaw))!!
        assertEquals("legacy.pdf", legacyDoc.filename)
        assertEquals("2026-01-10T09:00:00Z", legacyDoc.date)
        assertEquals(4, legacyDoc.pages)
        assertEquals(
            listOf(DocumentLineItem("Vendor", "Old Co"), DocumentLineItem("Total", "50 EUR")),
            legacyDoc.lineItems,
        )
    }

    @Test
    fun pairingUrlStripsDefaultSchemePortsAndPreservesNonDefaultPorts() {
        val token = "a1b2".repeat(8)

        val httpsDefault = (PairingUrl.parse("https://tona.example.com:443/#token=$token") as PairingParseResult.Valid).value
        assertEquals("https://tona.example.com", httpsDefault.baseUrl)
        assertNull(httpsDefault.port)
        assertEquals("tona.example.com", httpsDefault.hostLabel)

        val httpDefault = (PairingUrl.parse("http://192.168.1.50:80/#token=$token") as PairingParseResult.Valid).value
        assertEquals("http://192.168.1.50", httpDefault.baseUrl)
        assertNull(httpDefault.port)
        assertEquals("192.168.1.50", httpDefault.hostLabel)

        val httpsCustom = (PairingUrl.parse("https://tona.example.com:8443/#token=$token") as PairingParseResult.Valid).value
        assertEquals("https://tona.example.com:8443", httpsCustom.baseUrl)
        assertEquals(8443, httpsCustom.port)

        val httpCustom = (PairingUrl.parse("http://192.168.1.50:8660/#token=$token") as PairingParseResult.Valid).value
        assertEquals("http://192.168.1.50:8660", httpCustom.baseUrl)
        assertEquals(8660, httpCustom.port)

        val httpOn443 = (PairingUrl.parse("http://192.168.1.50:443/#token=$token") as PairingParseResult.Valid).value
        assertEquals("http://192.168.1.50:443", httpOn443.baseUrl)
        assertEquals(443, httpOn443.port)

        val httpsOn80 = (PairingUrl.parse("https://tona.example.com:80/#token=$token") as PairingParseResult.Valid).value
        assertEquals("https://tona.example.com:80", httpsOn80.baseUrl)
        assertEquals(80, httpsOn80.port)
    }

    @Test
    fun conflictCopyInvalidatesCachedNoteContentAndResetsRevUntilNextPull() = runTest {
        val store = OfflineWorkspaceStore(tempFolder.newFolder("conflict_note_store"))
        val engine = SyncEngine(store, StaticConnectivityObserver(false))
        val seedNote = NoteItem(
            id = "ops/notes.md",
            path = "ops/notes.md",
            title = "Notes",
            updated = "Today",
            rev = "rev-1",
            syncRev = 1L,
            versions = listOf(NoteVersion("current", "Current", "v1 body")),
        )
        engine.seedWorkspace(emptyList(), listOf(seedNote), emptyList(), emptyList())
        engine.saveNote(seedNote, "Rejected offline draft", 0)

        engine.attachTransport(
            object : SyncTransport {
                override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
                    SyncPushResponse(
                        results = ops.map {
                            SyncPushOpResult(
                                opId = it.opId,
                                status = "conflict_copy",
                                rev = 2L,
                                conflictCopyPath = "ops/notes (Offline conflict).md",
                            )
                        },
                        serverCursor = 5L,
                    )

                override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse =
                    SyncDeltaResponse(
                        cursor = 5L,
                        notes = listOf(
                            CachedNote(
                                id = "ops/notes.md",
                                path = "ops/notes.md",
                                title = "Notes",
                                content = "",
                                syncRev = 2L,
                                contentRev = "",
                            ),
                        ),
                    )

                override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = error("unused")
            },
        )
        engine.setOfflineOverride(false)
        val status = engine.syncNow()
        assertEquals(listOf("ops/notes (Offline conflict).md"), status.conflictCopies)

        // Cached draft must be invalidated and must hold server's syncRev=2 with empty content so open refetches.
        val cached = engine.snapshot.value.notes.first { it.path == "ops/notes.md" }
        assertEquals("", cached.content)
        assertEquals("", cached.contentRev)
        assertEquals(2L, cached.syncRev)
        assertTrue(cached.versions.isEmpty())
    }

    @Test
    fun conflictCopyPreservesNewerUnsentLocalNoteDraftInOutbox() {
        val note = CachedNote(
            id = "ops/notes.md",
            path = "ops/notes.md",
            title = "Notes",
            content = "Newer unsent local draft",
            syncRev = 1L,
            contentRev = "rev-1",
        )
        val firstOp = SyncOperation(opId = "op-1", kind = SyncOpKind.NOTE_SAVE, entityId = "ops/notes.md", timestampMs = 100L)
        val secondOp = SyncOperation(opId = "op-2", kind = SyncOpKind.NOTE_SAVE, entityId = "ops/notes.md", timestampMs = 200L)
        val snap = dev.tona.mobile.sync.WorkspaceSnapshot(notes = listOf(note), outbox = listOf(firstOp, secondOp))
        val resp = SyncPushResponse(
            results = listOf(
                SyncPushOpResult(
                    opId = "op-1",
                    status = "conflict_copy",
                    rev = 2L,
                    conflictCopyPath = "ops/notes (Offline conflict).md",
                ),
            ),
        )
        val outcome = dev.tona.mobile.sync.SyncMutations.applyPushBatch(snap, listOf(firstOp), resp, now = 300L)
        val retained = outcome.snapshot.notes.single()
        assertEquals("Newer unsent local draft", retained.content)
        assertEquals("rev-1", retained.contentRev)
        assertEquals(1L, retained.syncRev)
    }

    @Test
    fun wireParityTodosChatUpdatedAndVirtualNoteFolders() {
        val todosJson = """
            {
              "todos": [
                {
                  "id": "t-none",
                  "title": "Backlog task",
                  "done": false,
                  "due_bucket": "none",
                  "due_date": "",
                  "list_name": "Inbox",
                  "sort_key": "a0",
                  "sync_rev": 7,
                  "field_clocks": {
                    "title": "2026-04-02T10:00:00Z",
                    "due_bucket": "2026-04-02T10:00:00Z"
                  }
                },
                {
                  "id": "t-dated",
                  "title": "Dated task",
                  "done": false,
                  "due_bucket": "week",
                  "due_date": "2026-04-10",
                  "list_name": "Work",
                  "sort_key": "b1",
                  "sync_rev": 9
                }
              ]
            }
        """.trimIndent()
        val todos = TonaJsonMappers.parseTodos(TonaJsonMappers.parseObject(todosJson))
        assertEquals(2, todos.size)
        assertEquals("none", todos[0].bucket)
        assertEquals("", todos[0].due)
        assertEquals("a0", todos[0].sortKey)
        assertEquals(7L, todos[0].syncRev)
        assertTrue("title" in todos[0].fieldClocks)
        assertTrue("due_bucket" !in todos[0].fieldClocks)
        assertEquals("2026-04-10", todos[1].due)
        assertEquals("b1", todos[1].sortKey)
        assertEquals(9L, todos[1].syncRev)

        val chatJson = """{"id":"c1","title":"Test","updated":"2026-04-02T14:35:00Z","messages":[]}"""
        val chat = TonaJsonMappers.parseChatDetail(TonaJsonMappers.parseObject(chatJson))
        assertEquals("14:35", chat.updated)

        val notesJson = """
            {
              "tree": [
                {
                  "path": "folder",
                  "name": "Folder",
                  "virtual": true,
                  "children": [
                    {"path": "folder/page.md", "name": "Page", "virtual": false, "updated": "2026-04-02T09:15:00Z"}
                  ]
                },
                {"path": "root.md", "name": "Root", "updated": "2026-04-02T08:00:00Z"}
              ]
            }
        """.trimIndent()
        val notes = TonaJsonMappers.parseNotesTree(TonaJsonMappers.parseObject(notesJson))
        assertEquals(listOf("folder/page.md", "root.md"), notes.map { it.path })
    }

    @Test
    fun tonaClientRequestsViewAllForTodosAndSelectsTonaAppCookie() = runTest {
        val capturedQuery = AtomicReference<String?>()
        var modelCalls = 0
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/pair/exchange") { ex ->
            ex.responseHeaders.add("Set-Cookie", "__cf_bm=proxy-cookie; Path=/; HttpOnly")
            ex.responseHeaders.add("Set-Cookie", "tona_app_live=session-123; Path=/; HttpOnly")
            val body = """{"device_token":"tona_dev_1","device_id":"dev-1"}""".toByteArray()
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.createContext("/api/todos") { ex ->
            capturedQuery.set(ex.requestURI.rawQuery)
            val body = """{"todos":[]}""".toByteArray()
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.createContext("/api/models") { ex ->
            modelCalls += 1
            if (modelCalls == 1) {
                ex.sendResponseHeaders(401, -1)
                ex.close()
                return@createContext
            }
            val body = """{"models":[]}""".toByteArray()
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.createContext("/api/auth") { ex ->
            ex.responseHeaders.add("Set-Cookie", "proxy_lb=node-2; Path=/")
            ex.responseHeaders.add("Set-Cookie", "tona_app_live=session-456; Path=/; HttpOnly")
            val body = """{"device_token":"tona_dev_2","device_id":"dev-1"}""".toByteArray()
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}")
            val auth = client.exchangePairingToken("a1b2".repeat(8))
            assertEquals("tona_app_live=session-123", auth.cookieHeader)

            client.listTodos()
            assertEquals("view=all", capturedQuery.get())

            client.listModels()
            assertEquals("tona_app_live=session-456", client.currentCookie())
            assertEquals("tona_dev_2", client.currentDeviceToken())
        } finally {
            server.stop(0)
        }
    }
}
