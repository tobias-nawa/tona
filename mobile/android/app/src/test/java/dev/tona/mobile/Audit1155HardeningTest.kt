// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.ContentProvider
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.ProviderInfo
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AesGcmSessionCipher
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.DecryptResult
import dev.tona.mobile.data.LocalScopeExcludedException
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.SessionCipher
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowContentResolver
import org.robolectric.shadows.ShadowLooper
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import javax.crypto.KeyGenerator

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1155HardeningTest {
    @get:Rule
    val composeRule = createComposeRule()

    @get:Rule
    val tempFolder = TemporaryFolder()

    @After
    fun tearDown() {
        TonaAppGraph.resetForTest()
        ShadowLooper.idleMainLooper()
    }

    private fun app(): Application = ApplicationProvider.getApplicationContext()

    private fun testPrefs(name: String) = app().getSharedPreferences(name, Context.MODE_PRIVATE)

    private fun buildEngine(folderName: String): SyncEngine = SyncEngine(
        OfflineWorkspaceStore(tempFolder.newFolder(folderName), coalesceDelayMs = 0L),
        StaticConnectivityObserver(true),
        ioDispatcher = Dispatchers.Unconfined,
    )

    @Test
    fun saveSessionIfMatchingPreservesPersistedDeviceTokenOnTransientKeystoreError() {
        val securePrefs = testPrefs("a1155_f1_sec_${System.nanoTime()}")
        val uiPrefs = testPrefs("a1155_f1_ui_${System.nanoTime()}")
        val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
        val delegate = AesGcmSessionCipher.forTestKey(key)
        val failEncrypt = AtomicBoolean(false)
        val flakyCipher = object : SessionCipher {
            override fun encrypt(plaintext: String, aad: String): String? =
                if (failEncrypt.get()) null else delegate.encrypt(plaintext, aad)

            override fun decrypt(envelope: String, aad: String): String? = delegate.decrypt(envelope, aad)

            override fun decryptDetailed(envelope: String, aad: String): DecryptResult =
                delegate.decryptDetailed(envelope, aad)
        }

        val initial = StoredSession("Studio", "https://studio.example.com", "tona_app=c1", "HTTPS", "tok-valid", "dev-1")
        val store = SessionStore(securePrefs, uiPrefs, flakyCipher, keystoreUnavailable = false, ioDispatcher = Dispatchers.Unconfined)
        assertTrue(store.saveSession(initial))
        assertTrue(securePrefs.contains(SessionStore.KEY_SESSION_BLOB))

        // Simulate transient Keystore/TEE encryption error during cookie refresh.
        failEncrypt.set(true)
        assertTrue(store.saveSessionIfMatching(initial.copy(cookieHeader = "tona_app=c2"), initial.baseUrl, initial.deviceId))
        assertEquals("tona_app=c2", store.loadSession()?.cookieHeader)
        assertTrue(securePrefs.contains(SessionStore.KEY_SESSION_BLOB))

        // After process restart once Keystore recovers, the valid deviceToken must reload from disk.
        failEncrypt.set(false)
        val restarted = SessionStore(securePrefs, uiPrefs, delegate, keystoreUnavailable = false, ioDispatcher = Dispatchers.Unconfined)
        val recovered = restarted.loadSession()
        assertNotNull(recovered)
        assertEquals("tok-valid", recovered?.deviceToken)
        assertEquals("dev-1", recovered?.deviceId)

        // Switching servers via saveSession on encryption failure still wipes stale ciphertext.
        failEncrypt.set(true)
        val otherServer = StoredSession("Other", "https://other.example.com", "tona_app=other", "HTTPS", "tok-other", "dev-2")
        assertFalse(store.saveSession(otherServer))
        assertFalse(securePrefs.contains(SessionStore.KEY_SESSION_BLOB))
    }

    @Test
    fun http403AndNonTona401PreserveCredentialsWhileTona401Revokes() = runBlocking {
        val authMode = AtomicReference("403")
        val server = startAuthModeServer(authMode)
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

            val nonRevoking = listOf("403" to 403, "proxy_html_401" to 401, "proxy_json_401" to 401, "www_auth_401" to 401)
            for ((mode, expectedCode) in nonRevoking) {
                authMode.set(mode)
                val err = runCatching { client.listModels() }.exceptionOrNull() as? TonaApiException
                assertEquals(expectedCode, err?.code)
                assertFalse("Mode $mode must not mark isAuthRevoked", err?.isAuthRevoked == true)
                assertEquals("Mode $mode must not invoke onAuthRevoked", 0, revokedCount.get())
                assertEquals("tok-live", client.currentDeviceToken())
                assertEquals("tona_app_8667=c1", client.currentCookie())
            }

            val legacyRevoked = AtomicInteger(0)
            val legacyClient = TonaClient(baseUrl, cookieHeader = "tona_app_8667=legacy", onAuthRevoked = { legacyRevoked.incrementAndGet() })
            for (mode in listOf("legacy_proxy_401", "legacy_unknown_json_401")) {
                authMode.set(mode)
                val err = runCatching { legacyClient.listModels() }.exceptionOrNull() as? TonaApiException
                assertEquals(401, err?.code)
                assertFalse(err?.isAuthRevoked == true)
                assertEquals(0, legacyRevoked.get())
                assertEquals("tona_app_8667=legacy", legacyClient.currentCookie())
            }

            authMode.set("tona_bad_token_401")
            val revokedErr = runCatching { client.listModels() }.exceptionOrNull() as? TonaApiException
            assertEquals(401, revokedErr?.code)
            assertTrue(revokedErr?.isAuthRevoked == true)
            assertEquals(1, revokedCount.get())
            assertNull(client.currentDeviceToken())
            assertEquals("", client.currentCookie())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun shareUploaderPreservesSessionAndWorkspaceOn403AndNonTona401() = runBlocking {
        val uploadMode = AtomicReference("403")
        val server = startShareUploadServer(uploadMode)
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}"
            val session = StoredSession("OfficeMac", baseUrl, "tona_app_8667=live", "LAN", "tok-1", "dev-1")
            val store = SessionStore(null, testPrefs("a1155_f2_share_${System.nanoTime()}"), keystoreUnavailable = true)
            val engine = buildEngine("a1155_f2_ws")
            store.saveSession(session)
            engine.seedWorkspace(listOf(TodoItem("t1", "Keep offline task", false, "", "today", "General")), emptyList(), emptyList(), emptyList())
            val file = tempFolder.newFile("note.pdf").apply { writeBytes(byteArrayOf(1, 2, 3)) }

            for ((mode, expectedCode) in listOf("403" to 403, "proxy_401" to 401)) {
                uploadMode.set(mode)
                val wiped = AtomicInteger(0)
                val client = ShareBatchUploader.buildClient(session, store, engine) { wiped.incrementAndGet() }
                val res = ShareBatchUploader.uploadWithOfflineFallback(
                    items = listOf(file),
                    uploadItem = { client.uploadDocumentFile("note.pdf", it) },
                    queueOffline = { fail("HTTP $expectedCode must not queue offline"); error("unreachable") },
                    onAuthRevoked = { wiped.incrementAndGet(); ShareBatchUploader.wipeSessionAndWorkspace(store, engine, session) },
                )
                val failed = res as? ShareBatchResult.Failed ?: error("Expected Failed, got $res")
                assertEquals(expectedCode, failed.code)
                assertFalse("Mode $mode must not set authRevoked", failed.authRevoked)
                assertEquals(0, wiped.get())
                assertEquals(session, store.loadSession())
                assertEquals(1, engine.visibleTodos().size)
            }

            uploadMode.set("tona_401")
            val wiped = AtomicInteger(0)
            val client = ShareBatchUploader.buildClient(session, store, engine) { wiped.incrementAndGet() }
            val revokedRes = ShareBatchUploader.uploadWithOfflineFallback(
                items = listOf(file),
                uploadItem = { client.uploadDocumentFile("note.pdf", it) },
                queueOffline = { fail("HTTP 401 must not queue offline"); error("unreachable") },
                onAuthRevoked = {
                    if (wiped.get() == 0) ShareBatchUploader.wipeSessionAndWorkspace(store, engine, session) { wiped.incrementAndGet() }
                },
            )
            assertTrue(revokedRes is ShareBatchResult.Failed && revokedRes.code == 401 && revokedRes.authRevoked)
            assertNull(store.loadSession())
            assertTrue(engine.visibleTodos().isEmpty())
            assertEquals(1, wiped.get())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun shareUploadScreenShows403ErrorWithoutClearingActiveSession() {
        val file = tempFolder.newFile("ui.pdf").apply { writeBytes(byteArrayOf(1, 2, 3)) }
        val session = StoredSession("OfficeMac", "http://127.0.0.1:8667", "tona_app_8667=live", "LAN", "tok-1", "dev-1")
        val item = PendingShareItem("ui.pdf", "application/pdf", file.length(), file)
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                ShareUploadScreen(
                    state = ShareUploadState(
                        loadingItems = false,
                        items = listOf(item),
                        session = session,
                    ),
                    callbacks = ShareUploadCallbacks(
                        onUploadBatch = { _, _, _ -> ShareBatchResult.Failed(0, 403, "Host blocked", authRevoked = false) },
                        onClose = {},
                    ),
                )
            }
        }
        composeRule.onNodeWithText(app().getString(R.string.save_to_tona)).performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Host blocked").assertIsDisplayed()
        composeRule.onNodeWithText("OfficeMac · http://127.0.0.1:8667").assertIsDisplayed()
        assertTrue(composeRule.onAllNodes(hasText(app().getString(R.string.share_pair_first))).fetchSemanticsNodes().isEmpty())
    }

    @Test
    fun allLocalChatsAndLocalScopeCanvasWidgetsAreExcluded() = runBlocking {
        val server = startLocalScopeChatServer()
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            for (excludedId in listOf("all-local", "compact-and-local")) {
                val err = runCatching { client.getChat(excludedId) }.exceptionOrNull()
                assertTrue("Expected LocalScopeExcludedException for $excludedId, got $err", err is LocalScopeExcludedException)
            }

            val emptyChat = client.getChat("empty-new")
            assertEquals("empty-new", emptyChat.id)
            assertTrue(emptyChat.messages.isEmpty())

            val mixedChat = client.getChat("mixed")
            assertEquals(listOf("public question"), mixedChat.messages.map { it.text })
            assertEquals(listOf("w-shared"), mixedChat.widgets.map { it.id })

            val localWidget = TonaJsonMappers.parseObject(
                """{"id":"w1","type":"chart","title":"Secret","content":{"local":true,"values":[42]}}""",
            )
            assertNull(TonaJsonMappers.parseWidget(localWidget))
            val scopedWidget = TonaJsonMappers.parseObject(
                """{"id":"w2","type":"calc","title":"Secret","scope":"local","content":{"expression":"1+1"}}""",
            )
            assertNull(TonaJsonMappers.parseWidget(scopedWidget))
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun shareIntentExtractorNormalizesBlankDisplayNameAndUsesMimeFallback() {
        assertEquals("shared-image.png", ShareIntentExtractor.defaultFilenameForMime("image/png"))
        assertEquals("shared-image.png", ShareIntentExtractor.defaultFilenameForMime("IMAGE/PNG; charset=binary"))
        assertEquals("shared-image.webp", ShareIntentExtractor.defaultFilenameForMime("image/webp"))
        assertEquals("shared-image.jpg", ShareIntentExtractor.defaultFilenameForMime("image/jpeg"))
        assertEquals("shared-image.jpg", ShareIntentExtractor.defaultFilenameForMime("image/heic"))
        assertEquals("shared-note.txt", ShareIntentExtractor.defaultFilenameForMime("text/plain; charset=utf-8"))
        assertEquals("shared-document.pdf", ShareIntentExtractor.defaultFilenameForMime("application/pdf"))
        assertEquals("shared-document.pdf", ShareIntentExtractor.defaultFilenameForMime("application/octet-stream"))

        val authority = "com.example.share1155.provider"
        val backingDir = tempFolder.newFolder("provider_files")
        val entries = linkedMapOf(
            "blank-png" to FakeShareEntry(displayName = "   ", mime = "image/png", bytes = byteArrayOf(1, 2, 3)),
            "null-webp" to FakeShareEntry(displayName = null, mime = "image/webp", bytes = byteArrayOf(4, 5)),
            "null-jpeg" to FakeShareEntry(displayName = null, mime = "image/jpeg", bytes = byteArrayOf(6, 7)),
            "empty-text" to FakeShareEntry(displayName = "", mime = "text/plain", bytes = "hello".toByteArray()),
            "trimmed-name" to FakeShareEntry(displayName = "  receipt.png  ", mime = "image/png", bytes = byteArrayOf(8, 9)),
            "null-pdf" to FakeShareEntry(displayName = null, mime = "application/pdf", bytes = "%PDF-1.4".toByteArray()),
        )
        val provider = FakeShareContentProvider(backingDir, entries)
        provider.attachInfo(app(), ProviderInfo().apply { this.authority = authority })
        ShadowContentResolver.registerProviderInternal(authority, provider)

        val uris = ArrayList(entries.keys.map { Uri.parse("content://$authority/$it") })
        val intent = Intent(Intent.ACTION_SEND_MULTIPLE).apply {
            type = "*/*"
            putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
        }
        val spoolVm = ShareSpoolViewModel()
        try {
            val extracted = ShareIntentExtractor.extractSharedItems(app(), spoolVm, intent)
            assertEquals(entries.size, extracted.size)
            assertEquals(
                listOf(
                    "shared-image.png" to "image/png",
                    "shared-image.webp" to "image/webp",
                    "shared-image.jpg" to "image/jpeg",
                    "shared-note.txt" to "text/plain",
                    "receipt.png" to "image/png",
                    "shared-document.pdf" to "application/pdf",
                ),
                extracted.map { it.filename to it.mimeType },
            )
        } finally {
            spoolVm.clearAndReset()
        }
    }

    private fun startAuthModeServer(authMode: AtomicReference<String>): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/models") { ex ->
            when (authMode.get()) {
                "legacy_proxy_401" -> {
                    ex.responseHeaders.add("WWW-Authenticate", "Basic realm=\"proxy\"")
                    writeResponse(ex, 401, "text/html", "<html>401 Proxy Auth</html>")
                }
                "legacy_unknown_json_401" -> writeResponse(ex, 401, "application/json", """{"error":"proxy_auth"}""")
                else -> writeResponse(ex, 401, "application/json", """{"error":"signed_out"}""")
            }
        }
        server.createContext("/api/auth") { ex ->
            when (authMode.get()) {
                "403" -> writeResponse(ex, 403, "application/json", """{"error":"forbidden","message":"Origin rejected"}""")
                "proxy_html_401" -> writeResponse(ex, 401, "text/html", "<html>401 Authorization Required</html>")
                "proxy_json_401" -> writeResponse(ex, 401, "application/json", """{"error":"proxy_auth","message":"Proxy gate"}""")
                "www_auth_401" -> {
                    ex.responseHeaders.add("WWW-Authenticate", "Basic realm=\"gateway\"")
                    writeResponse(ex, 401, "application/json", """{"error":"bad_token"}""")
                }
                else -> writeResponse(ex, 401, "application/json", """{"error":"bad_token","message":"Revoked"}""")
            }
        }
        return server.apply { start() }
    }

    private fun startShareUploadServer(uploadMode: AtomicReference<String>): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/documents") { ex ->
            when (uploadMode.get()) {
                "403" -> writeResponse(ex, 403, "application/json", """{"error":"forbidden","message":"Host blocked"}""")
                "proxy_401" -> {
                    ex.responseHeaders.add("WWW-Authenticate", "Basic realm=\"waf\"")
                    writeResponse(ex, 401, "text/html", "<html>WAF Auth</html>")
                }
                else -> writeResponse(ex, 401, "application/json", """{"error":"signed_out","message":"Signed out"}""")
            }
        }
        server.createContext("/api/auth") { ex ->
            writeResponse(ex, 401, "application/json", """{"error":"bad_token","message":"Revoked"}""")
        }
        return server.apply { start() }
    }

    private fun startLocalScopeChatServer(): HttpServer {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val allLocalBody = """{"id":"all-local","title":"Secret","messages":[{"role":"user","content":"p","scope":"local"},{"role":"assistant","content":"a","scope":"local"}]}"""
        val compactBody = """{"id":"compact-and-local","title":"Compacted","messages":[{"role":"compact","content":"s"},{"role":"user","content":"p","scope":"local"}]}"""
        val mixedBody = """{"id":"mixed","title":"Mixed","messages":[{"role":"user","content":"public question"},{"role":"user","content":"secret","scope":"local"}]}"""
        val canvasBody = """{"widgets":[
            {"id":"w-scope","type":"keypoints","title":"S","scope":"local","content":{"text":"secret"}},
            {"id":"w-content-local","type":"chart","title":"C","content":{"local":true,"values":[1,2]}},
            {"id":"w-content-scope","type":"keypoints","title":"CS","content":{"scope":"local","text":"secret"}},
            {"id":"w-shared","type":"keypoints","title":"Shared","content":{"local":false,"text":"Visible"}}
        ]}"""
        server.createContext("/api/chats/all-local") { writeResponse(it, 200, "application/json", allLocalBody) }
        server.createContext("/api/chats/compact-and-local") { writeResponse(it, 200, "application/json", compactBody) }
        server.createContext("/api/chats/empty-new") { writeResponse(it, 200, "application/json", """{"id":"empty-new","title":"New","messages":[]}""") }
        server.createContext("/api/chats/empty-new/canvas") { writeResponse(it, 200, "application/json", """{"widgets":[]}""") }
        server.createContext("/api/chats/mixed") { writeResponse(it, 200, "application/json", mixedBody) }
        server.createContext("/api/chats/mixed/canvas") { writeResponse(it, 200, "application/json", canvasBody) }
        return server.apply { start() }
    }

    private fun writeResponse(ex: HttpExchange, code: Int, contentType: String, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", contentType)
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    private data class FakeShareEntry(val displayName: String?, val mime: String, val bytes: ByteArray)

    private class FakeShareContentProvider(
        private val dir: File,
        private val entries: Map<String, FakeShareEntry>,
    ) : ContentProvider() {
        override fun onCreate(): Boolean = true

        override fun getType(uri: Uri): String? = entries[uri.lastPathSegment]?.mime

        override fun query(
            uri: Uri,
            projection: Array<out String>?,
            selection: String?,
            selectionArgs: Array<out String>?,
            sortOrder: String?,
        ): Cursor? {
            val entry = entries[uri.lastPathSegment] ?: return null
            val cols = projection ?: arrayOf(OpenableColumns.DISPLAY_NAME)
            return MatrixCursor(cols).apply {
                addRow(cols.map { if (it == OpenableColumns.DISPLAY_NAME) entry.displayName else null }.toTypedArray())
            }
        }

        override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor? {
            val key = uri.lastPathSegment ?: return null
            val entry = entries[key] ?: return null
            val file = File(dir, "$key.bin").apply { writeBytes(entry.bytes) }
            return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
        }

        override fun insert(uri: Uri, values: ContentValues?): Uri? = null
        override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?): Int = 0
        override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?): Int = 0
    }
}
