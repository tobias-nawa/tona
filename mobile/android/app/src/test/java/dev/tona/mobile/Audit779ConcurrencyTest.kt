// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.NsdDiscovery
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.VoiceRecorder
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.WorkspaceSnapshot
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class Audit779ConcurrencyTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun concurrent401ResponsesCoalesceIntoSingleAuthRefresh() = runTest {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val pool = Executors.newCachedThreadPool()
        server.executor = pool
        val authHits = AtomicInteger(0)
        val arrivalLatch = CountDownLatch(4)
        server.createContext("/api/models") { ex ->
            val auth = ex.requestHeaders.getFirst("Authorization").orEmpty()
            if (auth == "Bearer tok-new") {
                val body = """{"models":[{"id":"m1","name":"Qwen","state":"loaded"}]}"""
                ex.sendResponseHeaders(200, body.toByteArray().size.toLong())
                ex.responseBody.use { it.write(body.toByteArray()) }
            } else {
                arrivalLatch.countDown()
                arrivalLatch.await(5, TimeUnit.SECONDS)
                ex.sendResponseHeaders(401, -1)
                ex.close()
            }
        }
        server.createContext("/api/auth") { ex ->
            authHits.incrementAndGet()
            Thread.sleep(50L)
            val body = """{"device_token":"tok-new","device_id":"dev-1"}"""
            ex.responseHeaders.add("Set-Cookie", "tona_session=cookie-new; Path=/")
            ex.sendResponseHeaders(200, body.toByteArray().size.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.start()
        try {
            val client = TonaClient(
                baseUrl = "http://127.0.0.1:${server.address.port}",
                cookieHeader = "tona_session=cookie-old",
                deviceToken = "tok-old",
                deviceId = "dev-1",
            )
            val results = coroutineScope {
                List(4) { async { client.listModels() } }.awaitAll()
            }
            assertEquals("Concurrent 401s must trigger exactly one /api/auth call", 1, authHits.get())
            assertTrue(results.all { it.size == 1 && it.first().id == "m1" })
            assertEquals("tok-new", client.currentDeviceToken())
            assertEquals("tona_session=cookie-new", client.currentCookie())
        } finally {
            server.stop(0)
            pool.shutdownNow()
        }
    }

    @Test
    fun voiceRecorderStopFlagAndInterruptPreventStartStopRace() {
        val recorder = VoiceRecorder(maxPcmBytes = 4096)
        val preStopped = AtomicBoolean(true)
        var readCalls = 0
        recorder.runCaptureLoop(
            sampleBufSize = 16,
            readSamples = { _, _, _ ->
                readCalls++
                16
            },
            onAmplitude = {},
            stopFlag = preStopped,
        )
        assertEquals("Pre-stopped session must exit immediately without reading", 0, readCalls)

        val stopFlag = AtomicBoolean(false)
        val started = CountDownLatch(1)
        val exited = CountDownLatch(1)
        val worker = Thread {
            started.countDown()
            recorder.runCaptureLoop(
                sampleBufSize = 16,
                readSamples = { _, _, _ -> 0 },
                onAmplitude = {},
                stopFlag = stopFlag,
            )
            exited.countDown()
        }
        recorder.attachTestSession(stopFlag, worker)
        worker.start()
        assertTrue(started.await(1, TimeUnit.SECONDS))
        val wav = recorder.stopAndBuildWav()
        assertTrue("stopAndBuildWav must interrupt and join sleeping capture thread", exited.await(1, TimeUnit.SECONDS))
        assertEquals(44, wav.size)
    }

    @Test
    fun nsdCallbackRegistryStopsBeforeDrainAndPreventsPostCloseRegistration() {
        val registry = NsdDiscovery.CallbackRegistry<String>()
        val events = mutableListOf<String>()
        assertTrue(registry.register("cb-1", { events.add("reg-1") }, { events.add("unreg-$it") }))

        registry.closeAndDrain(
            stopDiscovery = { events.add("stop-discovery") },
            unregisterCallback = { events.add("unreg-$it") },
            shutdownExecutor = { events.add("shutdown-executor") },
        )
        assertEquals(listOf("reg-1", "stop-discovery", "unreg-cb-1", "shutdown-executor"), events)
        assertFalse(
            "Registration after close must be skipped",
            registry.register("cb-2", { events.add("reg-2") }, { events.add("unreg-$it") }),
        )
        assertFalse("reg-2" in events)

        // Closing while registerAction is in flight must immediately unregister the callback.
        val raceRegistry = NsdDiscovery.CallbackRegistry<String>()
        val raceEvents = mutableListOf<String>()
        val regResult = raceRegistry.register(
            callback = "cb-race",
            registerAction = {
                raceEvents.add("reg-race")
                raceRegistry.closeAndDrain(
                    stopDiscovery = { raceEvents.add("stop") },
                    unregisterCallback = { raceEvents.add("drain-$it") },
                    shutdownExecutor = { raceEvents.add("shutdown") },
                )
            },
            unregisterAction = { raceEvents.add("late-unreg-$it") },
        )
        assertFalse(regResult)
        assertTrue("late-unreg-cb-race" in raceEvents)
    }

    @Test
    fun offlineWorkspaceStoreCoalescesNonOutboxSavesWhileKeepingDurableSavesImmediate() {
        val dir = tempFolder.newFolder("coalesce_store")
        val store = OfflineWorkspaceStore(dir, coalesceDelayMs = 500L)
        repeat(10) { idx ->
            store.scheduleSave(WorkspaceSnapshot(clientId = "c", syncCursor = idx.toLong()))
        }
        assertEquals("Rapid scheduled saves should not fsync synchronously", 0, store.diskWriteCount())
        store.flushPending()
        assertEquals("Coalesced flush writes once", 1, store.diskWriteCount())
        assertEquals(9L, OfflineWorkspaceStore(dir).load().syncCursor)

        // Durable save cancels any older scheduled write and persists immediately.
        store.scheduleSave(WorkspaceSnapshot(clientId = "c", syncCursor = 5L))
        assertTrue("Scheduled save should register a pending flush", store.hasPendingFlush())
        store.save(
            WorkspaceSnapshot(
                clientId = "c",
                syncCursor = 20L,
                outbox = listOf(SyncOperation("op-1", SyncOpKind.TODO_UPSERT, "t1", 100L)),
            ),
        )
        assertFalse("Durable save must cancel any pending coalesced flush", store.hasPendingFlush())
        assertEquals(2, store.diskWriteCount())
        store.flushPending()
        assertEquals("Cancelled scheduled write must not overwrite durable save", 2, store.diskWriteCount())
        assertEquals(20L, OfflineWorkspaceStore(dir).load().syncCursor)
    }
}
