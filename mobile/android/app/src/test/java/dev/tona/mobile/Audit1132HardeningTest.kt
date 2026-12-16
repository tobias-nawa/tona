// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.Manifest
import android.app.Application
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.test.core.app.ApplicationProvider
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import dev.tona.mobile.data.AesGcmSessionCipher
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.AuthCoordinator
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.VoiceRecorder
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.chat.VoiceDictationSheetContent
import dev.tona.mobile.ui.onboarding.OnboardingScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.Runnable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.launch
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
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import javax.crypto.KeyGenerator
import kotlin.coroutines.CoroutineContext

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Audit1132HardeningTest {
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
    fun signOutSynchronouslyClearsUiAndRapidDemoEntrySurvivesDelayedWipe(): Unit = runBlocking {
        val gate = GatedDispatcher(Dispatchers.IO)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val store = SessionStore(null, testPrefs("a1132_f1_demo_${System.nanoTime()}"), keystoreUnavailable = true, ioDispatcher = gate)
            val engine = buildEngine("a1132_f1_demo_ws")
            store.saveSession(StoredSession("OldPC", "http://127.0.0.1:8667", "tona_app=old", "LAN", "tok-old", "dev-old"))
            val secretTodo = TodoItem("t-secret", "Confidential", false, "", "today", "General")
            engine.seedWorkspace(listOf(secretTodo), emptyList(), emptyList(), emptyList())

            val state = MutableStateFlow(
                TonaUiState(
                    showOnboarding = false,
                    offlineDemo = false,
                    isBusy = true,
                    isLocked = true,
                    biometricError = "Retry",
                    todos = listOf(secretTodo),
                ),
            )
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), app()::getString) { a, b -> "$a $b" }
            val auth = AuthCoordinator(host, store, engine, enableNsdDiscovery = true, discoverServers = { emptyFlow() })
            val revokedEvents = AtomicInteger(0)
            val evJob = scope.launch { store.authRevokedEvents.collect { revokedEvents.incrementAndGet() } }

            // Pause store.clearSessionAsync inside signOut's disk cleanup.
            gate.pauseNext()
            auth.signOut(revokeAll = false)

            // UI must clear synchronously BEFORE disk cleanup finishes.
            assertTrue("signOut must synchronously set showOnboarding", state.value.showOnboarding)
            assertFalse(state.value.offlineDemo)
            assertFalse(state.value.isBusy)
            assertFalse(state.value.isLocked)
            assertNull(state.value.biometricError)
            assertTrue("signOut must synchronously clear workspace todos", state.value.todos.isEmpty())
            assertTrue("signOut wipe must be paused on gate", gate.awaitPaused())

            // Rapid signOut -> openOnboarding -> enterOfflineDemo while old wipe is still in flight.
            auth.openOnboarding()
            auth.enterOfflineDemo()
            assertFalse(state.value.showOnboarding)
            assertTrue(state.value.offlineDemo)

            // Release the delayed wipe and let serialized demo seeding finish.
            gate.releaseAll()
            waitForCondition { !state.value.showOnboarding && state.value.offlineDemo && engine.visibleTodos().isNotEmpty() }

            assertFalse("Stale signOut must not kick user back to onboarding", state.value.showOnboarding)
            assertTrue("Stale signOut must not clear offlineDemo", state.value.offlineDemo)
            assertFalse("Stale signOut must not flip authRevoked", state.value.authRevoked)
            assertNull("Stale signOut must not emit signed-out banner over demo", state.value.statusBanner)
            assertEquals("Stale signOut must not emit notifyAuthRevoked", 0, revokedEvents.get())
            assertFalse("Stale signOut must not restart discovery over demo", auth.isDiscoveryActive())
            assertTrue("Demo workspace must remain populated in syncEngine", engine.visibleTodos().isNotEmpty())
            assertNull("Old session must still be wiped on disk", store.loadSession())
            evJob.cancel()
        } finally {
            gate.releaseAll()
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }

    @Test
    fun signOutFollowedByRapidPairWithNewServerNeverWipesNewSession(): Unit = runBlocking {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/pair/exchange") { ex ->
            ex.responseHeaders.add("Set-Cookie", "tona_app_8667=new-cookie; Path=/; HttpOnly")
            writeJson(ex, 200, """{"device_token":"new-dev-tok","device_id":"dev-new"}""")
        }
        server.start()
        val gate = GatedDispatcher(Dispatchers.IO)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
            val secPrefs = testPrefs("a1132_f1_pair_sec_${System.nanoTime()}")
            val uiPrefs = testPrefs("a1132_f1_pair_ui_${System.nanoTime()}")
            val store = SessionStore(
                securePrefs = secPrefs,
                uiPrefs = uiPrefs,
                cipher = AesGcmSessionCipher.forTestKey(key),
                keystoreUnavailable = false,
                ioDispatcher = gate,
            )
            val engine = buildEngine("a1132_f1_pair_ws")
            store.saveSession(StoredSession("OldPC", "http://127.0.0.1:8667", "tona_app=old", "LAN", "tok-old", "dev-old"))
            val state = MutableStateFlow(TonaUiState(showOnboarding = false))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), app()::getString) { a, b -> "Paired $a ($b)" }
            val auth = AuthCoordinator(host, store, engine, enableNsdDiscovery = true, discoverServers = { emptyFlow() })

            gate.pauseNext()
            auth.signOut(revokeAll = false)
            assertTrue(gate.awaitPaused())

            val pairedCalled = AtomicBoolean(false)
            val newBaseUrl = "http://127.0.0.1:${server.address.port}"
            auth.pairWithUrl("$newBaseUrl/#token=${"a1b2".repeat(4)}", displayName = "NewPC") {
                pairedCalled.set(true)
            }

            // Release the delayed signOut wipe; pairing must await it and then persist NewPC cleanly.
            gate.releaseAll()
            waitForCondition { pairedCalled.get() && !state.value.showOnboarding && state.value.server.baseUrl == newBaseUrl }

            val stored = store.loadSession()
            assertNotNull("New server session must survive delayed signOut wipe", stored)
            assertEquals(newBaseUrl, stored?.baseUrl)
            assertEquals("dev-new", stored?.deviceId)
            assertFalse(state.value.showOnboarding)
            assertFalse(auth.isDiscoveryActive())
            assertTrue("Banner must be paired banner, not signed-out banner", state.value.statusBanner?.startsWith("Paired NewPC") == true)
        } finally {
            gate.releaseAll()
            scope.coroutineContext[Job]?.cancelAndJoin()
            server.stop(0)
        }
    }

    @Test
    fun observeRevocationsIgnoresOfflineDemoAndToctouDemoTransition(): Unit = runBlocking {
        val gate = GatedDispatcher(Dispatchers.IO)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val store = SessionStore(null, testPrefs("a1132_f2_${System.nanoTime()}"), keystoreUnavailable = true, ioDispatcher = gate)
            val engine = buildEngine("a1132_f2_ws")
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, offlineDemo = false))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), app()::getString) { a, b -> "$a $b" }
            val auth = AuthCoordinator(host, store, engine, enableNsdDiscovery = false, discoverServers = { emptyFlow() })
            auth.observeRevocations()

            // 1. Direct revocation event while in offlineDemo must be ignored.
            auth.enterOfflineDemo()
            waitForCondition { !state.value.showOnboarding && state.value.offlineDemo }
            store.notifyAuthRevoked()
            // Negative check: the event must be ignored, so a fixed pause is intended.
            Thread.sleep(50L)
            assertTrue("Offline demo must ignore authRevokedEvents", state.value.offlineDemo)
            assertFalse(state.value.showOnboarding)
            assertFalse(state.value.authRevoked)

            // 2. TOCTOU: transition into offlineDemo while observeRevocations is suspended inside loadSessionAsync().
            state.value = TonaUiState(showOnboarding = false, offlineDemo = false)
            gate.pauseNext()
            store.notifyAuthRevoked()
            assertTrue("observeRevocations must suspend inside loadSessionAsync", gate.awaitPaused())

            auth.enterOfflineDemo()
            gate.releaseAll()
            waitForCondition { !state.value.showOnboarding && state.value.offlineDemo && engine.visibleTodos().isNotEmpty() }
            // Negative check: the revocation must stay ignored after the gate opens, so a fixed pause is intended.
            Thread.sleep(50L)

            assertTrue("TOCTOU transition into offlineDemo must not be revoked", state.value.offlineDemo)
            assertFalse(state.value.showOnboarding)
            assertFalse(state.value.authRevoked)
        } finally {
            gate.releaseAll()
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }

    @Test
    fun voiceRecorderCancelIfGenerationRespectsCurrentGeneration() {
        val recorder = VoiceRecorder()
        val stopFlag = AtomicBoolean(false)
        val worker = Thread {
            while (!stopFlag.get() && !Thread.currentThread().isInterrupted) {
                try {
                    Thread.sleep(5L)
                } catch (_: InterruptedException) {
                    break
                }
            }
        }.apply { start() }
        try {
            recorder.attachTestSession(stopFlag, worker)
            val stopGen = recorder.invalidatePendingStart()
            assertEquals(1L, stopGen)
            val resumeGen = recorder.invalidatePendingStart()
            assertEquals(2L, resumeGen)

            assertFalse("Stale cancelIfGeneration must be a no-op", recorder.cancelIfGeneration(stopGen))
            assertFalse("Stale cancelIfGeneration must not stop active capture", stopFlag.get())
            assertEquals("Stale cancelIfGeneration must not bump generation", resumeGen, recorder.currentGeneration())

            assertTrue("Matching cancelIfGeneration must stop capture", recorder.cancelIfGeneration(resumeGen))
            assertTrue("Matching cancelIfGeneration must set stopFlag", stopFlag.get())
            assertEquals("Matching cancelIfGeneration must not re-increment generation", resumeGen, recorder.currentGeneration())
        } finally {
            stopFlag.set(true)
            worker.interrupt()
            worker.join(500L)
        }
    }

    @Test
    fun voiceDictationSheetRapidStopResumeDoesNotKillResumedCapture() {
        val app = app()
        shadowOf(app).grantPermissions(Manifest.permission.RECORD_AUDIO)
        val starts = AtomicInteger(0)
        val staleCancelAttempted = CountDownLatch(1)
        val releaseStopCancel = CountDownLatch(1)
        val staleCancelSucceeded = AtomicBoolean(false)
        val racingRecorder = object : VoiceRecorder() {
            override fun start(
                onAmplitude: (Float) -> Unit,
                onError: (Int) -> Unit,
                onMaxDurationReached: () -> Unit,
            ): Boolean {
                starts.incrementAndGet()
                return true
            }

            override fun cancelIfGeneration(expectedGeneration: Long): Boolean {
                releaseStopCancel.await(5, TimeUnit.SECONDS)
                val cancelled = super.cancelIfGeneration(expectedGeneration)
                if (cancelled) staleCancelSucceeded.set(true)
                staleCancelAttempted.countDown()
                return cancelled
            }
        }
        val owner = object : LifecycleOwner {
            val registry = LifecycleRegistry(this)
            override val lifecycle: Lifecycle get() = registry
        }
        owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_CREATE)
        owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_START)
        owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)

        var showSheet by mutableStateOf(true)
        composeRule.mainClock.autoAdvance = false
        try {
            composeRule.setContent {
                TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                    if (showSheet) {
                        CompositionLocalProvider(LocalLifecycleOwner provides owner) {
                            VoiceDictationSheetContent(
                                offlineDemo = false,
                                onTranscribe = { Result.success("ok") },
                                onSendTranscript = {},
                                onCancel = {},
                                recorder = racingRecorder,
                            )
                        }
                    }
                }
            }
            waitForCondition { starts.get() == 1 }

            // Rapid ON_STOP -> ON_RESUME while ON_STOP's cancelIfGeneration is still blocked on IO.
            composeRule.runOnUiThread {
                owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_PAUSE)
                owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_STOP)
                owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_START)
                owner.registry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)
            }
            composeRule.mainClock.advanceTimeByFrame()
            waitForCondition { starts.get() == 2 }

            releaseStopCancel.countDown()
            assertTrue(staleCancelAttempted.await(5, TimeUnit.SECONDS))
            assertFalse("Stale ON_STOP cancelIfGeneration must NOT cancel resumed capture", staleCancelSucceeded.get())
            composeRule.mainClock.advanceTimeByFrame()
            composeRule.onNodeWithTag(TestTags.VOICE_SEND_BUTTON).assertIsEnabled()
        } finally {
            releaseStopCancel.countDown()
            composeRule.runOnUiThread { showSheet = false }
            composeRule.mainClock.advanceTimeByFrame()
        }
    }

    @Test
    fun voiceRecorderStartCatchesAudioRecordAndStartRecordingExceptions() {
        // 1. AudioRecord constructor throws -> start() returns false and does not poison activeStopFlag.
        val ctorAttempts = AtomicInteger(0)
        val ctorThrowingRecorder = object : VoiceRecorder() {
            override fun minBufferSize(): Int = 1024
            override fun createAudioRecord(bufferSize: Int): AudioRecord {
                ctorAttempts.incrementAndGet()
                throw SecurityException("mic permission revoked")
            }
        }
        assertFalse(ctorThrowingRecorder.start(onAmplitude = {}))
        assertFalse("Subsequent start must retry instead of returning stale true", ctorThrowingRecorder.start(onAmplitude = {}))
        assertEquals(2, ctorAttempts.get())

        // 2. startRecording() throws -> start() catches, releases record, and does not poison activeStopFlag.
        val startAttempts = AtomicInteger(0)
        val startThrowingRecorder = object : VoiceRecorder() {
            override fun minBufferSize(): Int = 1024
            override fun createAudioRecord(bufferSize: Int): AudioRecord = AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufferSize,
            )

            override fun beginRecording(record: AudioRecord) {
                startAttempts.incrementAndGet()
                throw IllegalStateException("mic busy")
            }
        }
        assertFalse(startThrowingRecorder.start(onAmplitude = {}))
        assertFalse("Subsequent start must not falsely succeed after startRecording exception", startThrowingRecorder.start(onAmplitude = {}))
        assertTrue(startAttempts.get() >= 1)
    }

    @Test
    fun authRevokedSetsErrorNoticeAndOnboardingDisplaysRevokedMessage(): Unit = runBlocking {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val store = SessionStore(null, testPrefs("a1132_f5_${System.nanoTime()}"), keystoreUnavailable = true, ioDispatcher = Dispatchers.Unconfined)
            val engine = buildEngine("a1132_f5_ws")
            val state = MutableStateFlow(TonaUiState(showOnboarding = false, statusBanner = "Old banner"))
            val host = SessionHost(scope, state, MutableStateFlow(""), MutableStateFlow(null), app()::getString) { a, b -> "$a $b" }
            val auth = AuthCoordinator(host, store, engine, enableNsdDiscovery = false, discoverServers = { emptyFlow() })
            auth.observeRevocations()

            store.clearSession()
            store.notifyAuthRevoked()
            waitForCondition { state.value.showOnboarding && state.value.authRevoked }

            val expectedNotice = app().getString(R.string.auth_revoked_notice)
            assertEquals("handleAuthRevoked must populate errorMessage with auth_revoked_notice", expectedNotice, state.value.errorMessage)
            assertNull("handleAuthRevoked must clear statusBanner", state.value.statusBanner)

            // Verify OnboardingScreen displays auth_revoked_notice even if errorMessage is null (defense in depth).
            var uiState by mutableStateOf(state.value)
            composeRule.setContent {
                TonaAppTheme(themeMode = AppThemeMode.LIGHT) {
                    OnboardingScreen(
                        state = uiState,
                        onSelectLanguage = {},
                        onOpenQrScanner = {},
                        onPairServer = { _, _ -> },
                        onEnterOfflineDemo = {},
                    )
                }
            }
            composeRule.waitForIdle()
            composeRule.onNodeWithText(expectedNotice).assertIsDisplayed()

            composeRule.runOnUiThread { uiState = uiState.copy(errorMessage = null, authRevoked = true) }
            composeRule.waitForIdle()
            composeRule.onNodeWithText(expectedNotice).assertIsDisplayed()
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }

    private class GatedDispatcher(private val delegate: CoroutineDispatcher) : CoroutineDispatcher() {
        private val pauseNextCount = AtomicLong(0L)
        private val pausedSignal = CountDownLatch(1)
        private val pending = mutableListOf<Pair<CoroutineContext, Runnable>>()
        private val lock = Any()

        fun pauseNext() {
            pauseNextCount.incrementAndGet()
        }

        fun awaitPaused(timeoutMs: Long = 5_000L): Boolean = pausedSignal.await(timeoutMs, TimeUnit.MILLISECONDS)

        fun releaseAll() {
            pauseNextCount.set(0L)
            val drained = synchronized(lock) {
                pending.toList().also { pending.clear() }
            }
            drained.forEach { (ctx, block) -> delegate.dispatch(ctx, block) }
        }

        override fun dispatch(context: CoroutineContext, block: Runnable) {
            val shouldPause = pauseNextCount.getAndUpdate { if (it > 0L) it - 1L else 0L } > 0L
            if (shouldPause) {
                synchronized(lock) { pending += context to block }
                pausedSignal.countDown()
                return
            }
            delegate.dispatch(context, block)
        }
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
