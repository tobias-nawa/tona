// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import android.content.res.Configuration
import androidx.appcompat.app.AppCompatDelegate
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextReplacement
import androidx.core.os.LocaleListCompat
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.LocalizedStringResolver
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.ServerInfo
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.SseDeltaAccumulator
import dev.tona.mobile.data.SseEvent
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.data.TonaRemoteDetailActions
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.NoteSaveRequest
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncWireMappers
import dev.tona.mobile.sync.WorkspaceSnapshot
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.notes.NoteDetailScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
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
import java.io.File
import java.net.InetSocketAddress
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1177HardeningTest {
    @get:Rule
    val composeRule = createComposeRule()

    @get:Rule
    val tempFolder = TemporaryFolder()

    private val createdViewModels = mutableListOf<TonaAppViewModel>()
    private val defaultLocaleBackup: Locale = Locale.getDefault()

    @After
    fun tearDown(): Unit = runBlocking {
        val jobs = createdViewModels.mapNotNull { it.cancelForTest() }
        createdViewModels.clear()
        val deadline = System.nanoTime() + 2_000L * 1_000_000L
        while (jobs.any { !it.isCompleted } && System.nanoTime() < deadline) {
            ShadowLooper.idleMainLooper()
            Thread.sleep(5L)
        }
        Locale.setDefault(defaultLocaleBackup)
        runCatching { AppCompatDelegate.setApplicationLocales(LocaleListCompat.getEmptyLocaleList()) }
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private fun testPrefs(name: String) = app().getSharedPreferences(name, Context.MODE_PRIVATE).apply {
        edit().clear().commit()
    }

    private fun buildEngine(folderName: String, online: Boolean = true): SyncEngine = SyncEngine(
        OfflineWorkspaceStore(tempFolder.newFolder(folderName), coalesceDelayMs = 0L),
        StaticConnectivityObserver(online),
        ioDispatcher = Dispatchers.Unconfined,
    )

    @Test
    fun duplicateConflictCopyRetryPreservesConflictAndDoesNotRebasePendingSave() = runBlocking {
        val note = NoteItem("n-plan", "ops/plan.md", "Plan", "Today", rev = "sha-3", syncRev = 3L, versions = listOf(NoteVersion("current", "Current", "Base v3", loaded = true)))
        val seeded = SyncMutations.seedSnapshot(WorkspaceSnapshot(), emptyList(), listOf(note), emptyList(), emptyList(), now = 1_000L)
        val afterFirst = SyncMutations.saveNote(seeded, NoteSaveRequest(note, "First mobile draft", 0, 3L, "sha-3"), now = 2_000L)
        val op1 = afterFirst.outbox.single()
        val conflictPath = "ops/plan (conflict).md"

        // Case A: Retried conflict_copy returns status="duplicate" with non-blank conflict_path and no newer save.
        val dupConflictResp = SyncPushResponse(listOf(SyncPushOpResult(op1.opId, "duplicate", 7L, conflictPath)))
        val outcomeNoPending = SyncMutations.applyPushBatch(afterFirst, listOf(op1), dupConflictResp, now = 3_000L)
        assertEquals(listOf(conflictPath), outcomeNoPending.conflicts)
        val invalidated = outcomeNoPending.snapshot.notes.single { it.path == "ops/plan.md" }
        assertEquals(0L, invalidated.syncRev)
        assertFalse(invalidated.bodyLoaded)
        assertEquals("", invalidated.content)

        // Case B: While op1 is in-flight, user makes op2; retried duplicate+conflict_path must NOT rebase op2 to rev 7.
        val withPending = SyncMutations.saveNote(afterFirst, NoteSaveRequest(note, "Second mobile draft", 0), 2_500L, setOf(op1.opId))
        assertEquals(2, withPending.outbox.size)
        val outcomeWithPending = SyncMutations.applyPushBatch(withPending, listOf(op1), dupConflictResp, now = 3_000L)
        assertEquals(3L, outcomeWithPending.snapshot.outbox.single().baseRev)
        assertEquals(listOf(conflictPath), outcomeWithPending.conflicts)

        // Contrast: Genuine accepted duplicate (no conflict_path) DOES rebase op2 to rev 7.
        val acceptedDupResp = SyncPushResponse(listOf(SyncPushOpResult(op1.opId, "duplicate", 7L, null)))
        val acceptedOutcome = SyncMutations.applyPushBatch(withPending, listOf(op1), acceptedDupResp, now = 3_000L)
        assertEquals(7L, acceptedOutcome.snapshot.outbox.single().baseRev)
        assertTrue(acceptedOutcome.conflicts.isEmpty())
    }

    @Test
    fun noteDetailSnapshotsBaseRevisionAcrossConcurrentSyncUpdate() = runBlocking {
        val noteV5 = NoteItem(
            id = "n-conc",
            path = "ops/conc.md",
            title = "Concurrent",
            updated = "Today",
            rev = "sha-5",
            syncRev = 5L,
            versions = listOf(NoteVersion("current", "Current", "Server v5", loaded = true)),
        )
        val noteV7 = noteV5.copy(
            rev = "sha-7",
            syncRev = 7L,
            versions = listOf(NoteVersion("current", "Current", "Desktop v7", loaded = true)),
        )
        val vm = createSeededViewModel("note_base_rev_1177", listOf(noteV5))
        var displayedNote by mutableStateOf(noteV5)

        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                NoteDetailScreen(note = displayedNote, showBack = true, viewModel = vm)
            }
        }
        composeRule.waitForIdle()

        // Enter edit mode at syncRev=5, rev="sha-5".
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()

        // Concurrent delta advances cached note and UI state to syncRev=7, rev="sha-7".
        vm.syncEngine.updateCachedNote(noteV7)
        waitForCondition { vm.state.value.notes.firstOrNull { it.id == "n-conc" }?.syncRev == 7L }
        composeRule.runOnUiThread { displayedNote = noteV7 }
        composeRule.waitForIdle()

        // Save the mobile edit based on v5; outbox op must carry baseRev=5 and content_rev="sha-5".
        composeRule.onNodeWithTag(TestTags.NOTE_BODY_EDITOR).performTextReplacement("Mobile edit from v5")
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.NOTE_EDIT_BUTTON).performClick()
        composeRule.waitForIdle()

        waitForCondition { vm.syncEngine.snapshot.value.outbox.any { it.kind == SyncOpKind.NOTE_SAVE } }
        val op = vm.syncEngine.snapshot.value.outbox.single { it.kind == SyncOpKind.NOTE_SAVE }
        assertEquals(5L, op.baseRev)
        assertEquals("sha-5", (op.payload["content_rev"] as? JsonPrimitive)?.contentOrNull)
        assertEquals("Mobile edit from v5", (op.payload["text"] as? JsonPrimitive)?.contentOrNull)

        // Verify explicit baseSyncRev=0L is honored over newer cached syncRev, and existing pending op takes precedence.
        val engine = buildEngine("note_base_rev_edges", online = false)
        val cachedV4 = noteV5.copy(id = "n-edge", path = "ops/edge.md", rev = "sha-4", syncRev = 4L)
        engine.seedWorkspace(emptyList(), listOf(cachedV4), emptyList(), emptyList())
        engine.saveNote(cachedV4, "Edit from rev 0", 0, baseSyncRev = 0L, baseContentRev = "")
        val zeroOp = engine.snapshot.value.outbox.single { it.entityId == "ops/edge.md" }
        assertEquals(0L, zeroOp.baseRev)
        assertFalse("content_rev" in zeroOp.payload)

        // With an un-sent outbox op already at baseRev=0L, a later save with baseSyncRev=5L keeps earlier 0L.
        engine.saveNote(cachedV4, "Follow-up edit", 0, baseSyncRev = 5L, baseContentRev = "sha-5")
        val keptOp = engine.snapshot.value.outbox.single { it.entityId == "ops/edge.md" }
        assertEquals(0L, keptOp.baseRev)
    }

    @Test
    fun nonPrimitiveJsonPayloadsDoNotCrashAndPreserveApiExceptionClassification() = runBlocking {
        val server = startNonPrimitiveJsonServer()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val revokedCount = AtomicInteger(0)
            val client = TonaClient(
                baseUrl = baseUrl,
                cookieHeader = "tona_app_8667=c1",
                deviceToken = "tok-live",
                deviceId = "dev-1",
                onAuthRevoked = { revokedCount.incrementAndGet() },
            )

            // 502 reverse-proxy object error envelope must throw TonaApiException(502), never IllegalArgumentException.
            val err502 = runCatching { client.listModels() }.exceptionOrNull()
            assertTrue("Expected TonaApiException, got $err502", err502 is TonaApiException)
            val api502 = err502 as TonaApiException
            assertEquals(502, api502.code)
            assertEquals("Proxy upstream unavailable", api502.message)
            assertNull(api502.errorCode)
            assertFalse(api502.isAuthRevoked)

            // 401 reverse-proxy object error envelope must throw TonaApiException(401) and NOT revoke credentials.
            val err401 = runCatching { client.listDocuments() }.exceptionOrNull()
            assertTrue("Expected TonaApiException, got $err401", err401 is TonaApiException)
            val api401 = err401 as TonaApiException
            assertEquals(401, api401.code)
            assertFalse(api401.isAuthRevoked)
            assertEquals(0, revokedCount.get())
            assertEquals("tok-live", client.currentDeviceToken())

            // Non-primitive fields in note detail must not crash.
            val baseNote = NoteItem("n1", "ops/weird.md", "Weird", "Today", rev = "r1", syncRev = 9L, versions = emptyList())
            val loaded = client.loadNoteDetail(baseNote)
            assertEquals("", loaded.rev)
            assertEquals(9L, loaded.syncRev)
            assertEquals("", loaded.versions.last().body)

            // Non-primitive fields in SyncWireMappers, SseDeltaAccumulator, and ServerInfo must not crash.
            val weirdPush = TonaJsonMappers.parseObject(
                """{"protocol_version":{"bad":1},"cursor":[2],"results":[{"op_id":"o1","status":{"x":1},"note_rev":{"n":3},"conflict_path":["a"],"error":{"e":1}}]}""",
            )
            val pushResp = SyncWireMappers.parsePushResponse(weirdPush)
            assertEquals(1, pushResp.results.size)
            assertEquals("applied", pushResp.results.single().status)

            val weirdDelta = TonaJsonMappers.parseObject(
                """{"cursor":{"c":1},"todos":[{"id":"t1","title":{"t":1},"done":[true],"deleted_at":{"ts":1}}],"notes":[{"path":"a.md","updated_at":[1],"rev":{"r":2}}]}""",
            )
            val deltaResp = SyncWireMappers.parseDeltaResponse(weirdDelta)
            assertEquals(1, deltaResp.todos.size)
            assertEquals(1, deltaResp.notes.size)

            val acc = SseDeltaAccumulator(onDelta = {})
            acc.accept(SseEvent("delta", """{"text":{"nested":"ignored"}}"""))
            acc.accept(SseEvent("done", """{"content":["ignored"]}"""))
            val sseErr = runCatching { acc.accept(SseEvent("error", """{"message":{"nested":"err"}}""")) }.exceptionOrNull()
            assertTrue(sseErr is TonaApiException && sseErr.code == 500)

            val info = ServerInfo.fromJson(
                TonaJsonMappers.parseObject("""{"api_version":{"v":1},"min_client_api":[1],"capabilities":[{"c":1},"sync_v1"],"version":{"s":"1"}}"""),
            )
            assertEquals(0, info.apiVersion)
            assertEquals(setOf("sync_v1"), info.capabilities)
            assertEquals("", info.version)
        } finally {
            server.stop(0)
        }
    }

    @Test
    @Config(sdk = [28])
    fun inAppLanguageSwitchUpdatesViewModelClientAndSyncEngineStringsOnApi28() = runBlocking {
        Locale.setDefault(Locale.ENGLISH)
        val application = app()
        val expectedEn = localizedResourceString(application, AppLanguage.EN, R.string.offline_host_required)
        val expectedDe = localizedResourceString(application, AppLanguage.DE, R.string.offline_host_required)
        val expectedSyncDe = localizedResourceString(application, AppLanguage.DE, R.string.sync_op_too_large)
        assertNotEquals(expectedEn, expectedDe)

        val graph = TonaAppGraph.get(application)
        graph.sessionStore.saveLanguage(AppLanguage.EN)
        assertEquals(expectedEn, graph.stringResolver.getString(R.string.offline_host_required))

        val vm = TonaAppViewModel(
            application = application,
            store = graph.sessionStore,
            connectivity = StaticConnectivityObserver(false),
            syncEngine = graph.syncEngine,
            enableNsdDiscovery = false,
        )
        createdViewModels += vm
        vm.enterOfflineDemo()
        waitForCondition { !vm.state.value.showOnboarding }
        vm.setLanguage(AppLanguage.DE)

        // On API 28, Application context stays English while LocalizedStringResolver switches to German.
        assertEquals(expectedEn, application.getString(R.string.offline_host_required))
        assertEquals(expectedDe, graph.stringResolver.getString(R.string.offline_host_required))
        assertEquals(expectedSyncDe, graph.stringResolver.getString(R.string.sync_op_too_large))

        val resolver = LocalizedStringResolver(application) { vm.state.value.language }
        assertEquals(expectedDe, resolver.getString(R.string.offline_host_required))
        assertEquals(
            localizedResourceString(application, AppLanguage.DE, R.string.paired_banner, "Studio", "10.0.0.5"),
            resolver.getString(R.string.paired_banner, "Studio", "10.0.0.5"),
        )

        // Reset AppCompatDelegate locales to simulate cold start with system EN while store persists DE.
        AppCompatDelegate.setApplicationLocales(LocaleListCompat.getEmptyLocaleList())
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val prefs = testPrefs("a1177_bootstrap_locale")
            val store = SessionStore(null, prefs, keystoreUnavailable = true, ioDispatcher = Dispatchers.Unconfined)
            store.saveLanguage(AppLanguage.DE)
            val state = MutableStateFlow(TonaUiState())
            val hostResolver = LocalizedStringResolver(application) { state.value.language }
            val host = SessionHost(
                scope,
                state,
                MutableStateFlow(""),
                MutableStateFlow(null),
                hostResolver::getString,
                { n, h -> hostResolver.getString(R.string.paired_banner, n, h) },
            )
            val applied = mutableListOf<AppLanguage>()
            val auth = AuthCoordinator(host, store, buildEngine("a1177_locale_boot"), false, { emptyFlow() }) { applied += it }
            auth.startBootstrap {}
            waitForCondition { !state.value.isInitializing && applied.isNotEmpty() }
            assertEquals(listOf(AppLanguage.DE), applied)
            assertEquals(
                localizedResourceString(application, AppLanguage.DE, R.string.keystore_error_notice),
                state.value.errorMessage,
            )

            // When active AppCompat locale already matches persisted DE, bootstrap does not re-apply.
            AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags("de"))
            applied.clear()
            auth.startBootstrap {}
            waitForCondition { !state.value.isInitializing }
            assertTrue(applied.isEmpty())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun offlineUploadQueueFailureSurfacesErrorBannerAndDemoFlushDeletesOrphanBlobs() = runBlocking {
        // Part 1: Demo flush removes pendingUploads AND deletes their backing blob files on disk.
        val demoDir = tempFolder.newFolder("demo_flush_blobs")
        val demoStore = OfflineWorkspaceStore(demoDir, coalesceDelayMs = 0L)
        val demoConn = StaticConnectivityObserver(false)
        val demoEngine = SyncEngine(demoStore, demoConn, ioDispatcher = Dispatchers.Unconfined)
        val up1 = demoEngine.queueUpload("scan1.jpg", "image/jpeg", byteArrayOf(1, 2, 3))
        val up2 = demoEngine.queueUpload("scan2.pdf", "application/pdf", byteArrayOf(4, 5, 6))
        assertNotNull(up1)
        assertNotNull(up2)
        val blob1 = File(demoDir, up1!!.relativeFile)
        val blob2 = File(demoDir, up2!!.relativeFile)
        assertTrue(blob1.isFile)
        assertTrue(blob2.isFile)

        demoConn.setOfflineOverride(false)
        demoEngine.flushDemoOutbox()
        assertTrue(demoEngine.snapshot.value.pendingUploads.isEmpty())
        assertFalse("Orphan blob 1 must be deleted on demo flush", blob1.exists())
        assertFalse("Orphan blob 2 must be deleted on demo flush", blob2.exists())

        // Part 2: Blocking uploads path with a regular file forces IOException inside queueUpload.
        val blockedDir = tempFolder.newFolder("blocked_upload_dir")
        assertTrue(File(blockedDir, "uploads").createNewFile())
        val failingStore = OfflineWorkspaceStore(blockedDir, coalesceDelayMs = 0L)
        val failingEngine = SyncEngine(failingStore, StaticConnectivityObserver(false), ioDispatcher = Dispatchers.Unconfined)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val server = startTransient503Server()
        try {
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, offlineDemo = true))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), app()::getString) { n, h -> "$n ($h)" }
            val workspace = WorkspaceCoordinator(host, failingEngine, onSyncNow = {}, ioDispatcher = Dispatchers.Unconfined)
            workspace.uploadCapturedDocument("broken.jpg", byteArrayOf(9, 8, 7), "image/jpeg")
            waitForCondition { !state.value.errorMessage.isNullOrBlank() }
            assertNotNull(state.value.errorMessage)
            assertTrue(failingEngine.snapshot.value.pendingUploads.isEmpty())

            // Part 3: Online upload 503 -> fallback queueUpload throws IOException -> caught, isBusy=false, error set.
            val remoteState = MutableStateFlow(TonaUiState(showOnboarding = false, offlineDemo = false))
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            failingEngine.attachTransport(client)
            TonaRemoteDetailActions.uploadOrQueueDocument(client, failingEngine, remoteState, "retry.pdf", "application/pdf", byteArrayOf(1, 2, 3), "Queued")
            assertFalse(remoteState.value.isBusy)
            assertFalse(remoteState.value.errorMessage.isNullOrBlank())
            assertNull(remoteState.value.statusBanner)
        } finally {
            server.stop(0)
            scope.cancel()
        }
    }

    private fun localizedResourceString(base: Context, lang: AppLanguage, resId: Int, vararg args: Any): String {
        val cfg = Configuration(base.resources.configuration).apply { setLocale(Locale.forLanguageTag(lang.tag)) }
        val ctx = base.createConfigurationContext(cfg)
        return if (args.isEmpty()) ctx.getString(resId) else ctx.getString(resId, *args)
    }

    private fun createSeededViewModel(name: String, notes: List<NoteItem>): TonaAppViewModel {
        val application = app()
        val store = SessionStore(null, testPrefs(name), keystoreUnavailable = true)
        val engine = buildEngine(name, online = false)
        val vm = TonaAppViewModel(application, store, StaticConnectivityObserver(false), engine, enableNsdDiscovery = false)
        createdViewModels += vm
        vm.enterOfflineDemo()
        waitForCondition { !vm.state.value.showOnboarding && vm.syncEngine.visibleNotes().isNotEmpty() }
        val job = CoroutineScope(Dispatchers.IO).launch {
            vm.syncEngine.seedWorkspace(emptyList(), notes, emptyList(), emptyList())
        }
        waitForCondition { job.isCompleted && notes.all { n -> vm.state.value.notes.any { it.id == n.id } } }
        return vm
    }

    private fun startNonPrimitiveJsonServer(): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/models") {
            writeResponse(it, 502, """{"error":{"code":"upstream_down","message":"Proxy upstream unavailable"}}""")
        }
        server.createContext("/api/documents") {
            writeResponse(it, 401, """{"error":{"code":"bad_token","message":"Gateway rejected"}}""")
        }
        server.createContext("/api/auth") {
            writeResponse(it, 401, """{"error":{"code":"bad_token","message":"Gateway rejected"}}""")
        }
        server.createContext("/api/notes/page") {
            writeResponse(it, 200, """{"text":{"nested":1},"rev":[1],"sync_rev":{"x":2}}""")
        }
        server.createContext("/api/notes/versions") {
            writeResponse(it, 200, """{"versions":[{"id":{"n":1},"time":[2026]}]}""")
        }
        return server.apply { start() }
    }

    private fun startTransient503Server(): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/documents") {
            writeResponse(it, 503, """{"error":"busy","message":"Server restarting"}""")
        }
        return server.apply { start() }
    }

    private fun writeResponse(ex: HttpExchange, code: Int, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    private fun waitForCondition(timeoutMs: Long = 30_000L, predicate: () -> Boolean) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (!predicate()) {
            if (System.nanoTime() > deadline) error("Condition not satisfied within $timeoutMs ms")
            ShadowLooper.idleMainLooper()
            Thread.sleep(15L)
        }
        ShadowLooper.idleMainLooper()
    }
}
