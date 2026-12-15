// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPhase
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.UuidV7
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.util.concurrent.TimeUnit

class LiveServerWireIntegrationTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private val rawHttp = OkHttpClient.Builder()
        .followRedirects(false)
        .followSslRedirects(false)
        .connectTimeout(5, TimeUnit.SECONDS)
        .readTimeout(15, TimeUnit.SECONDS)
        .writeTimeout(15, TimeUnit.SECONDS)
        .build()

    private val jsonMedia = "application/json; charset=utf-8".toMediaType()

    @Test
    fun fullLiveWireProtocolLifecycle() = runBlocking {
        val serverBin = System.getenv("TONA_LIVE_SERVER_BIN")?.takeIf { it.isNotBlank() }
        Assume.assumeTrue("Skipping live wire test: TONA_LIVE_SERVER_BIN is not set.", serverBin != null)
        val binaryFile = File(requireNotNull(serverBin))
        assertTrue("TONA_LIVE_SERVER_BIN does not exist or is not executable: $serverBin", binaryFile.canExecute())

        val dataDir = tempFolder.newFolder("tona-data")
        val tokenFile = File(tempFolder.newFolder("tona-cfg"), "app-token")
        val logFile = File(tempFolder.root, "tona-app.log")
        val syncDir = tempFolder.newFolder("android-sync")
        val port = allocateFreePort()
        val server = LiveTonaAppProcess(binaryFile, port, dataDir, tokenFile, logFile)

        try {
            server.start()
            val baseUrl = server.baseUrl
            val masterToken = tokenFile.readText().trim()
            assertTrue("Master token file was empty.", masterToken.length == 64)

            // 1. Create a real single-use pairing link via POST /api/session + POST /api/pair/create.
            val adminCookie = signInAdmin(baseUrl, masterToken)
            val pairUrl = createPairingUrl(baseUrl, adminCookie)
            val parsed = PairingUrl.parse(pairUrl, requireToken = true)
            assertTrue("Expected valid pairing URL, got: $parsed", parsed is PairingParseResult.Valid)
            val validLink = (parsed as PairingParseResult.Valid).value
            assertEquals(baseUrl, validLink.baseUrl)
            assertNotNull(validLink.token)

            // 2. Pair via real TonaClient -> POST /api/pair/exchange -> persistent device_token.
            val client = TonaClient(baseUrl = validLink.baseUrl)
            val auth = client.exchangePairingToken(
                token = requireNotNull(validLink.token),
                deviceName = "Android Wire CI",
            )
            val deviceToken = requireNotNull(auth.deviceToken) { "Expected persistent device_token from pair/exchange." }
            val deviceId = requireNotNull(auth.deviceId) { "Expected device_id from pair/exchange." }
            assertTrue("Unexpected device token prefix: $deviceToken", deviceToken.startsWith("tona_dev_"))
            assertTrue("device_id must not be blank.", deviceId.isNotBlank())

            // 3. Handshake via real GET /api/devices/info.
            val serverInfo = client.fetchServerInfo()
            assertEquals(1, serverInfo.apiVersion)
            assertEquals(1, serverInfo.minClientApi)
            assertTrue("Missing sync_v1 capability: ${serverInfo.capabilities}", ApiCompatibility.CAP_SYNC_V1 in serverInfo.capabilities)
            assertTrue(
                "Missing device_tokens_v1 capability: ${serverInfo.capabilities}",
                ApiCompatibility.CAP_DEVICE_TOKENS_V1 in serverInfo.capabilities,
            )
            assertEquals(CompatibilityState.Compatible, ApiCompatibility.evaluateServerCompatibility(serverInfo))

            // 4. Queue todo.upsert, todo.patch, todo.reorder, note.save offline and push via real SyncEngine + TonaClient.
            var logicalClockMs = System.currentTimeMillis()
            val store = OfflineWorkspaceStore(syncDir)
            val connectivity = StaticConnectivityObserver(initialOnline = false)
            val engine = SyncEngine(
                store = store,
                connectivity = connectivity,
                clockMs = {
                    logicalClockMs += 1_000L
                    logicalClockMs
                },
            )
            val created = engine.upsertTodo(
                title = "Live Android Todo",
                bucket = "today",
                due = "",
                listName = "WireQA",
            )
            engine.patchTodo(
                created.copy(
                    title = "Live Android Todo Patched",
                    done = true,
                ),
            )
            val reorderedKey = engine.reorderTodo(
                id = created.id,
                prevId = created.id,
                nextId = null,
            )
            assertNotNull("Expected a new fractional sort_key.", reorderedKey)
            assertNotEquals("Expected reorder sort_key to differ from initial key.", created.sortKey, reorderedKey)
            engine.saveNote(
                note = NoteItem(
                    id = "LiveAndroidNote",
                    path = "LiveAndroidNote",
                    title = "Live Android Note",
                    updated = "Today",
                    rev = "",
                    syncRev = 0L,
                    versions = emptyList(),
                ),
                body = "# Live Android Note\nSynced over localhost wire.",
                versionIndex = 0,
            )

            val queuedOps = engine.snapshot.value.outbox
            assertEquals(
                listOf(
                    SyncOpKind.TODO_UPSERT,
                    SyncOpKind.TODO_PATCH,
                    SyncOpKind.TODO_REORDER,
                    SyncOpKind.NOTE_SAVE,
                ),
                queuedOps.map { it.kind },
            )

            val spy = RecordingSyncTransport(client)
            engine.attachTransport(spy)
            engine.setOfflineOverride(false)
            val syncStatus = engine.syncNow()

            assertEquals("Expected SyncPhase.Synced, got $syncStatus", SyncPhase.Synced, syncStatus.phase)
            assertEquals(0, syncStatus.pendingCount)
            assertEquals(1, spy.pushResponses.size)
            val pushResults = spy.pushResponses.single().results
            assertEquals("Expected 4 sync push results: $pushResults", 4, pushResults.size)
            for (result in pushResults) {
                assertEquals("Op ${result.opId} failed: ${result.error}", "applied", result.status)
            }

            // 5. Verify idempotent replay of the first op returns duplicate.
            val replay = client.pushSync(engine.snapshot.value.clientId, listOf(queuedOps.first()))
            assertEquals(1, replay.results.size)
            assertEquals("duplicate", replay.results.first().status)

            // 6. Pull full snapshot from GET /api/sync?since=0 and verify todo fields, sort_key, and note.
            val pulled = client.pullSync(0L)
            assertTrue("Expected positive sync cursor, got ${pulled.cursor}", pulled.cursor > 0L)
            val syncedTodo = pulled.todos.firstOrNull { it.id == created.id }
            assertNotNull("Synced todo missing from GET /api/sync?since=0: ${pulled.todos}", syncedTodo)
            assertEquals("Live Android Todo Patched", syncedTodo!!.title)
            assertTrue("Expected synced todo done=true.", syncedTodo.done)
            assertEquals(reorderedKey, syncedTodo.sortKey)
            val syncedNote = pulled.notes.firstOrNull { it.path == "LiveAndroidNote" }
            assertNotNull("Synced note missing from GET /api/sync?since=0: ${pulled.notes}", syncedNote)

            // 7. Restart tona-app on the same data-dir; verify cookie-less Bearer device_token survives restart.
            server.restart()
            val bearerClient = TonaClient(
                baseUrl = baseUrl,
                cookieHeader = "",
                deviceToken = deviceToken,
                deviceId = deviceId,
            )
            assertEquals("", bearerClient.currentCookie())

            // GET /api/todos (default open-today view) succeeds with Bearer auth only (no session cookie).
            bearerClient.listTodos()

            val postRestartId = UuidV7.generate(logicalClockMs + 5_000L)
            val postRestartOp = SyncOperation(
                opId = UuidV7.generate(logicalClockMs + 6_000L),
                kind = SyncOpKind.TODO_UPSERT,
                entityId = postRestartId,
                timestampMs = logicalClockMs + 6_000L,
                payload = buildJsonObject {
                    put("id", postRestartId)
                    put("title", "Post-restart Bearer todo")
                    put("done", false)
                    put("due_bucket", "today")
                    put("list_name", "WireQA")
                },
            )
            val postRestartPush = bearerClient.pushSync("android-wire-ci", listOf(postRestartOp))
            assertEquals(1, postRestartPush.results.size)
            assertEquals("applied", postRestartPush.results.first().status)

            val todosAfterRestart = bearerClient.listTodos()
            assertTrue(
                "Post-restart open todo missing from GET /api/todos: $todosAfterRestart",
                todosAfterRestart.any { it.id == postRestartId && it.title == "Post-restart Bearer todo" },
            )
            val pullAfterRestart = bearerClient.pullSync(0L)
            val persistedTodo = pullAfterRestart.todos.firstOrNull { it.id == created.id }
            assertNotNull("Pre-restart todo missing from GET /api/sync?since=0 after restart.", persistedTodo)
            assertEquals("Live Android Todo Patched", persistedTodo!!.title)
            assertTrue("Todo done flag did not survive restart.", persistedTodo.done)
            assertEquals("Cookie-less Bearer auth should not require a cookie.", "", bearerClient.currentCookie())

            // 8. Revoke device via DELETE /api/devices/{id} and assert subsequent Bearer requests return 401.
            val adminCookieAfterRestart = signInAdmin(baseUrl, masterToken)
            revokeDevice(baseUrl, adminCookieAfterRestart, deviceId)

            val revokedClient = TonaClient(
                baseUrl = baseUrl,
                cookieHeader = "",
                deviceToken = deviceToken,
                deviceId = deviceId,
            )
            assertUnauthorized("GET /api/todos with revoked device_token") {
                revokedClient.listTodos()
            }
            val revokedPushOp = postRestartOp.copy(opId = UuidV7.generate(logicalClockMs + 7_000L))
            assertUnauthorized("POST /api/sync/push with revoked device_token") {
                revokedClient.pushSync("android-wire-ci", listOf(revokedPushOp))
            }
            assertFalse("Revoked client must not keep device token.", revokedClient.currentDeviceToken() != null)
        } finally {
            server.stop()
        }
    }

    private suspend fun assertUnauthorized(label: String, block: suspend () -> Unit) {
        try {
            block()
            fail("Expected HTTP 401 for $label, but request succeeded.")
        } catch (err: TonaApiException) {
            assertEquals("Expected HTTP 401 for $label, got ${err.code}: ${err.message}", 401, err.code)
        }
    }

    private fun signInAdmin(baseUrl: String, masterToken: String): String {
        val body = buildJsonObject { put("token", masterToken) }.toString()
        val req = Request.Builder()
            .url("$baseUrl/api/session")
            .header("X-Tona-App", "1")
            .header("Origin", baseUrl)
            .post(body.toRequestBody(jsonMedia))
            .build()
        rawHttp.newCall(req).execute().use { resp ->
            assertTrue("POST /api/session failed with ${resp.code}", resp.isSuccessful)
            val cookie = resp.headers("Set-Cookie").firstOrNull()?.substringBefore(';')?.trim().orEmpty()
            assertTrue("POST /api/session did not return a session cookie.", cookie.startsWith("tona_app_"))
            return cookie
        }
    }

    private fun createPairingUrl(baseUrl: String, adminCookie: String): String {
        val req = Request.Builder()
            .url("$baseUrl/api/pair/create")
            .header("X-Tona-App", "1")
            .header("Origin", baseUrl)
            .header("Cookie", adminCookie)
            .post("{}".toRequestBody(jsonMedia))
            .build()
        rawHttp.newCall(req).execute().use { resp ->
            val raw = resp.body?.string().orEmpty()
            assertEquals("POST /api/pair/create failed (${resp.code}): $raw", 200, resp.code)
            val url = TonaJsonMappers.parseObject(raw)["url"]?.jsonPrimitive?.contentOrNull.orEmpty()
            assertTrue("POST /api/pair/create returned empty URL: $raw", url.isNotBlank())
            return url
        }
    }

    private fun revokeDevice(baseUrl: String, adminCookie: String, deviceId: String) {
        val req = Request.Builder()
            .url("$baseUrl/api/devices/$deviceId")
            .header("X-Tona-App", "1")
            .header("Origin", baseUrl)
            .header("Cookie", adminCookie)
            .delete()
            .build()
        rawHttp.newCall(req).execute().use { resp ->
            val raw = resp.body?.string().orEmpty()
            assertEquals("DELETE /api/devices/$deviceId failed (${resp.code}): $raw", 200, resp.code)
        }
    }

    private fun allocateFreePort(): Int {
        repeat(20) {
            ServerSocket(0, 1, InetAddress.getByName("127.0.0.1")).use { sock ->
                val port = sock.localPort
                if (port in 1024..65535 && port != 8662) {
                    return port
                }
            }
        }
        error("Could not allocate a free localhost port.")
    }

    private class RecordingSyncTransport(private val delegate: SyncTransport) : SyncTransport {
        val pushResponses = mutableListOf<SyncPushResponse>()

        override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse {
            val response = delegate.pushSync(clientId, ops)
            pushResponses.add(response)
            return response
        }

        override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = delegate.pullSync(since, epoch)

        override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem? =
            delegate.uploadDocument(filename, bytes)
    }

    private inner class LiveTonaAppProcess(
        private val binary: File,
        private val port: Int,
        private val dataDir: File,
        private val tokenFile: File,
        private val logFile: File,
    ) {
        val baseUrl: String = "http://127.0.0.1:$port"
        private var process: Process? = null

        fun start() {
            stop()
            val proc = ProcessBuilder(
                binary.absolutePath,
                "--port",
                port.toString(),
                "--host",
                "127.0.0.1",
                "--data-dir",
                dataDir.absolutePath,
                "--token-file",
                tokenFile.absolutePath,
                "--engine-key-file",
                "none",
                "--engine-control",
                "off",
            )
                .redirectErrorStream(true)
                .redirectOutput(ProcessBuilder.Redirect.appendTo(logFile))
                .start()
            process = proc
            waitForReady(proc)
        }

        fun restart() {
            stop()
            start()
        }

        fun stop() {
            val proc = process ?: return
            process = null
            proc.destroy()
            if (!proc.waitFor(5, TimeUnit.SECONDS)) {
                proc.destroyForcibly()
                proc.waitFor(5, TimeUnit.SECONDS)
            }
        }

        private fun waitForReady(proc: Process) {
            val deadlineNanos = System.nanoTime() + TimeUnit.SECONDS.toNanos(15)
            val probe = Request.Builder()
                .url("$baseUrl/api/session")
                .header("X-Tona-App", "1")
                .get()
                .build()
            while (System.nanoTime() < deadlineNanos) {
                if (!proc.isAlive) {
                    val logs = if (logFile.exists()) logFile.readText() else "(no log)"
                    error("tona-app exited early with code ${proc.exitValue()}:\n$logs")
                }
                val ready = runCatching {
                    rawHttp.newCall(probe).execute().use { it.code == 401 || it.code == 200 }
                }.getOrDefault(false)
                if (ready && tokenFile.isFile) {
                    return
                }
                Thread.sleep(50)
            }
            val logs = if (logFile.exists()) logFile.readText() else "(no log)"
            error("tona-app did not become ready on $baseUrl within 15 s:\n$logs")
        }
    }
}
