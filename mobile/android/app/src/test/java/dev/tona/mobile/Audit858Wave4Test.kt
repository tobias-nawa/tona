// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.CalcHistoryEntry
import dev.tona.mobile.data.CanvasWidget
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.DocumentLineItem
import dev.tona.mobile.data.MainTab
import dev.tona.mobile.data.MessageSource
import dev.tona.mobile.data.NavigationCoordinator
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaRemoteActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.CachedChat
import dev.tona.mobile.sync.CachedChatMessage
import dev.tona.mobile.sync.CachedDocument
import dev.tona.mobile.sync.CachedDocumentLine
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncWireMappers
import dev.tona.mobile.sync.WorkspaceSnapshot
import dev.tona.mobile.sync.toCached
import dev.tona.mobile.ui.chat.routeMessageSource
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicInteger

class Audit858Wave4Test {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun canvasMapperParsesGoWireChartsAndLegacySeries() {
        val raw = """
            {
              "widgets": [
                {
                  "id": "w-bar",
                  "type": "chart",
                  "title": "Monthly Spend",
                  "content": {
                    "chart": {
                      "spec": {"kind": "horizontal_bar", "unit": "EUR"},
                      "categories": ["Jan", "Feb"],
                      "series": [{"name": "Cloud", "values": [120.5, 180.0]}]
                    }
                  }
                },
                {
                  "id": "w-line",
                  "type": "chart",
                  "title": "Trend",
                  "content": {"type": "line", "labels": ["Q1", "Q2"], "series": [10, 25]}
                }
              ]
            }
        """.trimIndent()
        val widgets = TonaJsonMappers.parseCanvasWidgets(TonaJsonMappers.parseObject(raw))
        assertEquals(2, widgets.size)

        val bar = widgets[0] as CanvasWidget.Chart
        assertTrue(bar.isBar)
        assertEquals("EUR", bar.meta)
        assertEquals(listOf("Jan", "Feb"), bar.points.map { it.label })
        assertEquals(listOf(120.5, 180.0), bar.points.map { it.value })

        val line = widgets[1] as CanvasWidget.Chart
        assertFalse(line.isBar)
        assertEquals(listOf("Q1", "Q2"), line.points.map { it.label })
        assertEquals(listOf(10.0, 25.0), line.points.map { it.value })
    }

    @Test
    fun canvasMapperParsesKeyPointsAndCalculatorHistory() {
        val raw = """
            {
              "widgets": [
                {
                  "id": "w-kp",
                  "type": "keypoints",
                  "title": "Meeting Points",
                  "content": {
                    "caption": "Audio summary",
                    "points": [{"text": "Approve budget", "t": 65}, {"text": "Owner: Alice"}, "Follow up Friday"]
                  }
                },
                {
                  "id": "w-kp-md",
                  "type": "keypoints",
                  "title": "Markdown Points",
                  "content": {"markdown": "- Due: Apr 14\n- Total: 1420"}
                },
                {
                  "id": "w-calc",
                  "type": "calculator",
                  "title": "VAT Calc",
                  "content": {
                    "expression": "100 * 1.19",
                    "result": "119",
                    "history": [
                      {"expression": "50 + 25", "result": "75", "note": "Base"},
                      {"expression": "75 * 2", "result": "150"}
                    ]
                  }
                }
              ]
            }
        """.trimIndent()
        val widgets = TonaJsonMappers.parseCanvasWidgets(TonaJsonMappers.parseObject(raw))
        assertEquals(3, widgets.size)

        val kp = widgets[0] as CanvasWidget.KeyPoints
        assertEquals("Audio summary", kp.meta)
        assertEquals(listOf("1:05", "Owner", "Item 3"), kp.rows.map { it.label })
        assertEquals(listOf("Approve budget", "Alice", "Follow up Friday"), kp.rows.map { it.value })

        val kpMd = widgets[1] as CanvasWidget.KeyPoints
        assertEquals(listOf("Due", "Total"), kpMd.rows.map { it.label })
        assertEquals(listOf("Apr 14", "1420"), kpMd.rows.map { it.value })

        val calc = widgets[2] as CanvasWidget.Calculator
        assertEquals("100 * 1.19", calc.expression)
        assertEquals(listOf(CalcHistoryEntry("50 + 25", "75", "Base"), CalcHistoryEntry("75 * 2", "150", "")), calc.history)
    }

    @Test
    fun syncDeltaAndSnapshotMergePreserveChatMessagesCitationsAndCanvasWidgets() = runTest {
        val initialSnap = WorkspaceSnapshot(
            syncCursor = 5L,
            chats = listOf(
                CachedChat(
                    id = "c1",
                    title = "Old Title",
                    updated = "10:00",
                    messages = listOf(CachedChatMessage("m1", "user", "Check invoice")),
                ),
            ),
        )
        val sparseDelta = SyncDeltaResponse(
            cursor = 6L,
            chats = listOf(CachedChat(id = "c1", title = "Updated Title", updated = "10:05", messages = emptyList())),
        )
        val mergedSnap = SyncMutations.applyDelta(initialSnap, sparseDelta)
        assertEquals(1, mergedSnap.chats.size)
        assertEquals("Updated Title", mergedSnap.chats[0].title)
        assertEquals(1, mergedSnap.chats[0].messages.size)
        assertEquals("Check invoice", mergedSnap.chats[0].messages[0].text)

        val store = OfflineWorkspaceStore(tempFolder.newFolder("chat-wipe"), coalesceDelayMs = 0L)
        store.save(mergedSnap)
        val engine = SyncEngine(store, StaticConnectivityObserver(true))
        engine.ensureLoaded()

        val richWidget = CanvasWidget.Calculator("w1", "Calc", "2+2", listOf(CalcHistoryEntry("2+2", "4")))
        val richCitation = MessageSource(docId = "doc-1", label = "Invoice", kind = "document")
        val richChat = ChatThread(
            id = "c1",
            title = "Old Title",
            group = "today",
            updated = "10:00",
            messages = listOf(
                ChatMessage(id = "m1", role = "user", text = "Check invoice"),
                ChatMessage(id = "m2", role = "assistant", text = "Total is 100 EUR.", sources = listOf(richCitation)),
            ),
            widgets = listOf(richWidget),
        )
        val uiBefore = TonaUiState(showOnboarding = false, chats = listOf(richChat), activeChatId = "c1")
        val uiAfter = TonaRemoteActions.mergeSnapshotIntoUiState(uiBefore, engine.snapshot.value, engine)

        assertEquals(1, uiAfter.chats.size)
        val surviving = uiAfter.chats[0]
        assertEquals("Updated Title", surviving.title)
        assertEquals("10:05", surviving.updated)
        assertEquals(2, surviving.messages.size)
        assertEquals(listOf(richCitation), surviving.messages[1].sources)
        assertEquals(listOf(richWidget), surviving.widgets)
    }

    @Test
    fun noteVersionLoadedFlagRoundTripsAndFetchesHistoricalVersionBody() = runTest {
        val v1 = NoteVersion(id = "v1", label = "v1", body = "", loaded = false)
        val current = NoteVersion(id = "current", label = "Current", body = "Latest text", loaded = true)
        assertFalse(v1.toCached().loaded)
        assertFalse(v1.toCached().toNoteVersion().loaded)
        assertTrue(current.toCached().loaded)

        val storeDir = tempFolder.newFolder("note-versions")
        val legacyFile = File(storeDir, "workspace.json")
        legacyFile.writeText(
            """
            {
              "notes": [
                {
                  "id": "ops/plan.md",
                  "path": "ops/plan.md",
                  "title": "Plan",
                  "content": "Latest text",
                  "versions": [
                    {"id": "v1", "label": "v1", "body": ""},
                    {"id": "current", "label": "Current", "body": "Latest text"}
                  ]
                }
              ]
            }
            """.trimIndent(),
        )
        val store = OfflineWorkspaceStore(storeDir, coalesceDelayMs = 0L)
        val loadedSnap = store.load()
        val restoredNote = loadedSnap.notes.single().toNoteItem()
        assertFalse(restoredNote.versions[0].loaded)
        assertTrue(restoredNote.versions[1].loaded)

        val versionCalls = AtomicInteger(0)
        val server = startLocalServer { path, _ ->
            if (path == "/api/notes/version") {
                versionCalls.incrementAndGet()
                """{"text": "Historical body v1"}"""
            } else {
                "{}"
            }
        }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val engine = SyncEngine(store, StaticConnectivityObserver(true))
            engine.ensureLoaded()
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(restoredNote)))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.client = TonaClient("http://127.0.0.1:${server.address.port}")
            val nav = NavigationCoordinator(host, engine)

            nav.loadNoteVersion("ops/plan.md", "v1")
            waitUntil {
                state.value.notes.singleOrNull()?.versions?.firstOrNull { it.id == "v1" }?.loaded == true
            }
            val updatedVersion = state.value.notes.single().versions.first { it.id == "v1" }
            assertEquals("Historical body v1", updatedVersion.body)
            assertTrue(updatedVersion.loaded)
            assertEquals(1, versionCalls.get())

            val cachedVersion = engine.visibleNotes().single().versions.first { it.id == "v1" }
            assertEquals("Historical body v1", cachedVersion.body)
            assertTrue(cachedVersion.loaded)
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun sparseDocumentSyncDeltaPreservesRichCachedMetadata() {
        val richDoc = CachedDocument(
            id = "doc-9",
            title = "March Invoice",
            filename = "march-2026.pdf",
            folder = "Inbox",
            date = "2026-03-14",
            amount = "EUR 149.50",
            pages = 4,
            summary = "Monthly hosting charges",
            lineItems = listOf(CachedDocumentLine("Compute", "EUR 149.50")),
        )
        val cur = WorkspaceSnapshot(syncCursor = 3L, documents = listOf(richDoc))
        val deltaJson = """
            {
              "protocol_version": 1,
              "cursor": 4,
              "epoch": "ep-1",
              "documents": [
                {
                  "id": "doc-9",
                  "title": "March Hosting Invoice",
                  "doc_type": "invoice",
                  "folder": "Taxes",
                  "updated_at": "2026-04-12T09:00:00Z",
                  "state": "filed"
                }
              ]
            }
        """.trimIndent()
        val delta = SyncWireMappers.parseDeltaResponse(TonaJsonMappers.parseObject(deltaJson))
        val next = SyncMutations.applyDelta(cur, delta)
        val merged = next.documents.single()

        assertEquals("March Hosting Invoice", merged.title)
        assertEquals("Taxes", merged.folder)
        assertEquals("march-2026.pdf", merged.filename)
        assertEquals("2026-03-14", merged.date)
        assertEquals("EUR 149.50", merged.amount)
        assertEquals(4, merged.pages)
        assertEquals("Monthly hosting charges", merged.summary)
        assertEquals(listOf(CachedDocumentLine("Compute", "EUR 149.50")), merged.lineItems)
    }

    @Test
    fun openNoteStripsLineFragmentAndOpenDocumentHydratesLineItems() = runTest {
        val server = startLocalServer { path, _ ->
            when (path) {
                "/api/notes/page" -> """{"text": "Line 42 content", "rev": "r2", "sync_rev": 2}"""
                "/api/notes/versions" -> """{"versions": []}"""
                "/api/documents/doc-7" -> """
                    {
                      "document": {
                        "id": "doc-7",
                        "orig_name": "aws-april.pdf",
                        "title": "AWS April",
                        "folder": "Cloud",
                        "doc_date": "2026-04-01",
                        "page_count": 2,
                        "amount": "88.00",
                        "currency": "EUR",
                        "summary": "Detailed cloud invoice",
                        "line_items": [
                          {"line_no": 1, "service": "EC2", "amount": 58.0, "currency": "EUR"},
                          {"line_no": 2, "service": "S3", "amount": 30.0, "currency": "EUR"}
                        ]
                      }
                    }
                """.trimIndent()
                else -> "{}"
            }
        }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val store = OfflineWorkspaceStore(tempFolder.newFolder("nav-hydrate"), coalesceDelayMs = 0L)
            val engine = SyncEngine(store, StaticConnectivityObserver(true))
            engine.ensureLoaded()
            val note = NoteItem("projects/plan.md", "projects/plan.md", "Plan", "Today", versions = listOf(NoteVersion("current", "Current", "")))
            val docSummary = DocumentItem("doc-7", "AWS April", "aws-april.pdf", "Cloud", "2026-04-01", "EUR 88.00", 2, "", emptyList())
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, notes = listOf(note), documents = listOf(docSummary)))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), { "" }, { a, b -> "$a $b" })
            host.client = TonaClient("http://127.0.0.1:${server.address.port}")
            val nav = NavigationCoordinator(host, engine)

            nav.openNote("projects/plan.md#42")
            assertEquals("projects/plan.md", state.value.activeNoteId)
            assertEquals(MainTab.NOTES, state.value.activeTab)
            waitUntil { state.value.notes.single().versions.last().body == "Line 42 content" }

            nav.openDocument("doc-7")
            waitUntil { state.value.documents.single().lineItems.size == 2 }
            val hydrated = state.value.documents.single()
            assertEquals("Detailed cloud invoice", hydrated.summary)
            assertEquals(listOf(DocumentLineItem("EC2", "EUR 58.00"), DocumentLineItem("S3", "EUR 30.00")), hydrated.lineItems)
            assertEquals(2, engine.visibleDocuments().single().lineItems.size)
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun chatCitationsPreserveKindAndRouteNotesSeparatelyFromDocuments() {
        val chatJson = """
            {
              "id": "chat-1",
              "title": "Research",
              "messages": [
                {
                  "role": "assistant",
                  "content": "See both sources.",
                  "citations": [
                    {"kind": "note", "ref": "ops/runbook.md#19", "title": "Runbook"},
                    {"kind": "document", "ref": "doc-42", "title": "Invoice"},
                    {"ref": "doc-99", "title": "Default Kind"}
                  ]
                }
              ]
            }
        """.trimIndent()
        val parsed = TonaJsonMappers.parseChatDetail(TonaJsonMappers.parseObject(chatJson))
        val sources = parsed.messages.single().sources
        assertEquals(3, sources.size)
        assertEquals("note", sources[0].kind)
        assertEquals("document", sources[1].kind)
        assertEquals("document", sources[2].kind)

        val openedDocs = mutableListOf<String>()
        val openedNotes = mutableListOf<String>()
        sources.forEach { routeMessageSource(it, openedDocs::add, openedNotes::add) }
        assertEquals(listOf("ops/runbook.md"), openedNotes)
        assertEquals(listOf("doc-42", "doc-99"), openedDocs)
    }

    @Test
    fun shareSpoolViewModelCleansUpAndOnlineUploadUpdatesSyncEngine() = runTest {
        val spoolDir = tempFolder.newFolder("share_spool")
        val stale = File(spoolDir, "share-stale.bin").apply {
            writeText("stale")
            setLastModified(1_000L)
        }
        val active = File(spoolDir, "share-active.bin").apply {
            writeText("active")
            setLastModified(1_000L)
        }
        val vm = ShareSpoolViewModel()
        vm.trackFile(active)
        vm.setExtractedItems(listOf(PendingShareItem("a.pdf", "application/pdf", 6L, active)))
        assertTrue(vm.extracted)

        val pruned = ShareSpoolViewModel.pruneStaleSpoolFiles(
            spoolDir = spoolDir,
            keepPaths = vm.activeFilePaths(),
            nowMs = 10_000_000L,
            maxAgeMs = 60_000L,
        )
        assertEquals(1, pruned)
        assertFalse(stale.exists())
        assertTrue(active.exists())

        assertEquals(1, vm.clearTrackedFilesSync())
        assertFalse(active.exists())

        val server = startLocalServer { path, _ ->
            if (path == "/api/documents") {
                """{"document": {"id": "doc-up-1", "orig_name": "scan.pdf", "title": "Scan", "folder": "Inbox", "doc_date": "2026-04-12", "page_count": 1}}"""
            } else {
                "{}"
            }
        }
        try {
            val store = OfflineWorkspaceStore(tempFolder.newFolder("upload-sync"), coalesceDelayMs = 0L)
            store.save(WorkspaceSnapshot(syncCursor = 10L))
            val engine = SyncEngine(store, StaticConnectivityObserver(true))
            engine.ensureLoaded()
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))
            val client = TonaClient("http://127.0.0.1:${server.address.port}")

            TonaRemoteActions.uploadOrQueueDocument(
                activeClient = client,
                syncEngine = engine,
                state = state,
                filename = "scan.pdf",
                mimeType = "application/pdf",
                bytes = byteArrayOf(1, 2, 3),
                queuedBanner = "Queued",
            )
            val afterMerge = TonaRemoteActions.mergeSnapshotIntoUiState(state.value, engine.snapshot.value, engine)
            assertEquals(listOf("doc-up-1"), afterMerge.documents.map { it.id })
        } finally {
            server.stop(0)
        }
    }

    private fun startLocalServer(handler: (String, String?) -> String): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val body = handler(ex.requestURI.path, ex.requestURI.query).toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        server.start()
        return server
    }

    private suspend fun waitUntil(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!predicate()) {
            assertTrue("Condition timed out", System.currentTimeMillis() < deadline)
            // Real delay: runTest's virtual clock would skip it and spin the CPU while worker threads need it.
            withContext(Dispatchers.Default) { delay(20L) }
        }
    }
}
