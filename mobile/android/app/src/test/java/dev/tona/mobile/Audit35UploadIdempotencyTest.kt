// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.UPLOAD_READ_TIMEOUT_MS
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class Audit35UploadIdempotencyTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private val docJson = """{"document":{"id":"d1","title":"Inv","orig_name":"a.pdf","folder":"Inbox","page_count":1}}"""

    private fun reply(ex: HttpExchange, code: Int, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        ex.responseHeaders.add("Content-Type", "application/json")
        ex.sendResponseHeaders(code, bytes.size.toLong())
        ex.responseBody.use { it.write(bytes) }
    }

    private fun newServer(handler: (HttpExchange) -> Unit): HttpServer =
        HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
            executor = Executors.newCachedThreadPool()
            createContext("/api/documents") { ex ->
                try {
                    handler(ex)
                } catch (_: IOException) {
                    // The client gave up on this attempt; the server side has nothing left to answer.
                }
            }
            start()
        }

    private fun stopServer(server: HttpServer) {
        server.stop(0)
        (server.executor as? ExecutorService)?.shutdownNow()
    }

    private fun engine() = SyncEngine(
        OfflineWorkspaceStore(tempFolder.newFolder("ws_${System.nanoTime()}"), coalesceDelayMs = 0L),
        StaticConnectivityObserver(true),
        ioDispatcher = Dispatchers.Unconfined,
    )

    private class KeyedTransport(val onUpload: (String) -> DocumentItem?) : SyncTransport {
        val keys = CopyOnWriteArrayList<String>()
        override suspend fun pushSync(clientId: String, ops: List<SyncOperation>) = SyncPushResponse(emptyList())
        override suspend fun pullSync(since: Long, epoch: String) =
            SyncDeltaResponse(0L, "", false, emptyList(), emptyList(), emptyList(), emptyList())
        override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem? = error("unkeyed upload")
        override suspend fun uploadDocumentFileKeyed(filename: String, file: File, idempotencyKey: String): DocumentItem? {
            keys += idempotencyKey
            return onUpload(idempotencyKey)
        }
    }

    private fun doc() = DocumentItem("d1", "a.pdf", "a.pdf", "Inbox", "", "", 1, "", emptyList())

    @Test
    fun uploadReadTimeoutCoversTheServerFiveMinuteDeadline() {
        assertTrue(UPLOAD_READ_TIMEOUT_MS >= 5 * 60_000L)
    }

    @Test
    fun retryAfterAHeadersDelayLongerThanTheReadTimeoutReusesTheSameKey() = runBlocking {
        val keys = CopyOnWriteArrayList<String?>()
        val releaseFirst = CountDownLatch(1)
        val server = newServer { ex ->
            val n = keys.size
            keys += ex.requestHeaders.getFirst("Idempotency-Key")
            ex.requestBody.readBytes()
            if (n == 0) releaseFirst.await(10, TimeUnit.SECONDS)
            reply(ex, if (n == 0) 201 else 200, docJson)
        }
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok", uploadReadTimeoutMs = 300L)
            val first = runCatching { client.uploadDocumentKeyed("a.pdf", byteArrayOf(1, 2), "key-0001-abcdef") }
            assertTrue("first attempt must hit the read timeout", first.exceptionOrNull() is IOException)
            releaseFirst.countDown()
            val retry = client.uploadDocumentKeyed("a.pdf", byteArrayOf(1, 2), "key-0001-abcdef")
            assertEquals("d1", retry?.id)
            assertEquals(listOf<String?>("key-0001-abcdef", "key-0001-abcdef"), keys.toList())
        } finally {
            releaseFirst.countDown()
            stopServer(server)
        }
    }

    @Test
    fun everyUploadVariantSendsAKey() = runBlocking {
        val keys = CopyOnWriteArrayList<String?>()
        val server = newServer { ex ->
            keys += ex.requestHeaders.getFirst("Idempotency-Key")
            ex.requestBody.readBytes()
            reply(ex, 201, docJson)
        }
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            client.uploadDocument("a.pdf", byteArrayOf(1))
            client.uploadDocumentFile("a.pdf", tempFolder.newFile().apply { writeBytes(byteArrayOf(2)) })
            assertEquals(2, keys.size)
            keys.forEach { assertTrue(Regex("[A-Za-z0-9_-]{8,64}").matches(it.orEmpty())) }
        } finally {
            stopServer(server)
        }
    }

    @Test
    fun idempotencyConflictSurfacesAsApiErrorWithItsCode() = runBlocking {
        val server = newServer { ex ->
            ex.requestBody.readBytes()
            reply(ex, 409, """{"error":"idempotency_conflict"}""")
        }
        try {
            val client = TonaClient("http://127.0.0.1:${server.address.port}", cookieHeader = "tona_app_8667=ok")
            val err = runCatching { client.uploadDocumentKeyed("a.pdf", byteArrayOf(1), "key-0002-abcdef") }.exceptionOrNull()
            assertTrue(err is TonaApiException)
            assertEquals(409, (err as TonaApiException).code)
            assertEquals("idempotency_conflict", err.errorCode)
        } finally {
            stopServer(server)
        }
    }

    @Test
    fun queuedUploadKeepsTheKeyAndAFlushSendsIt() = runBlocking {
        val engine = engine()
        val transport = KeyedTransport { doc() }
        engine.attachTransport(transport)
        engine.setOfflineOverride(true)
        val queued = engine.queueUploadFile("a.pdf", "application/pdf", tempFolder.newFile().apply { writeBytes(byteArrayOf(1)) }, idempotencyKey = "key-0003-abcdef")
        assertEquals("key-0003-abcdef", queued?.id)
        engine.setOfflineOverride(false)
        engine.syncNow()
        assertEquals(listOf("key-0003-abcdef"), transport.keys.toList())
    }

    @Test
    fun repeatedSuccessClearsTheQueueEntry() = runBlocking {
        val engine = engine()
        val transport = KeyedTransport { doc() }
        engine.attachTransport(transport)
        engine.setOfflineOverride(false)
        engine.queueUploadFile("a.pdf", "application/pdf", tempFolder.newFile().apply { writeBytes(byteArrayOf(1)) })
        engine.syncNow()
        assertTrue(engine.snapshot.value.pendingUploads.isEmpty())
        assertEquals(1, transport.keys.size)
    }

    @Test
    fun idempotencyConflictIsDroppedWithAVisibleErrorAndNotRetried() = runBlocking {
        val engine = engine()
        val transport = KeyedTransport { throw TonaApiException(409, "Idempotency key reused", errorCode = "idempotency_conflict") }
        engine.attachTransport(transport)
        engine.setOfflineOverride(false)
        engine.queueUploadFile("a.pdf", "application/pdf", tempFolder.newFile().apply { writeBytes(byteArrayOf(1)) })
        engine.syncNow()
        assertTrue(engine.snapshot.value.pendingUploads.isEmpty())
        assertTrue("a visible notice is recorded", engine.status.value.rejectedNotices.isNotEmpty())
        engine.syncNow()
        assertEquals(1, transport.keys.size)
    }

    @Test
    fun shareItemsGetADistinctValidKeyOnceAtConstruction() {
        val file = tempFolder.newFile()
        val a = PendingShareItem("a.pdf", "application/pdf", 1L, file)
        val b = PendingShareItem("a.pdf", "application/pdf", 1L, file)
        assertTrue(Regex("[A-Za-z0-9_-]{8,64}").matches(a.idempotencyKey))
        assertTrue(a.idempotencyKey != b.idempotencyKey)
        assertEquals(a.idempotencyKey, a.copy(filename = "b.pdf").idempotencyKey)
    }
}
