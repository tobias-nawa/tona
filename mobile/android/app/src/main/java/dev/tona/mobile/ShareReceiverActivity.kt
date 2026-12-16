// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.os.Bundle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.biometric.BiometricPrompt
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableStateOf
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.lifecycleScope
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.BiometricPolicy
import dev.tona.mobile.data.OfflineQueueOutcome
import dev.tona.mobile.data.OfflineQueueTarget
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.SessionBootstrap
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.ShareExtraction
import dev.tona.mobile.data.ShareSkipSummary
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.suspendRunCatching
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.ui.theme.TonaAppTheme
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Collections
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class ShareReceiverActivity : AppCompatActivity() {
    private val unlockedState = mutableStateOf(false)
    private val bioErrorState = mutableStateOf<String?>(null)
    private val bootstrapState = mutableStateOf<SessionBootstrap?>(null)
    private val loadingItemsState = mutableStateOf(false)
    private val itemsState = mutableStateOf<List<PendingShareItem>>(emptyList())
    private val completedState = mutableStateOf(false)
    private val skippedState = mutableStateOf(ShareSkipSummary.NONE)
    private var biometricEnabled = false
    private var extractJob: Job? = null
    private val clearInFlight = AtomicInteger(0)
    private val stopGeneration = AtomicInteger(0)
    private lateinit var appGraph: TonaAppGraph
    private lateinit var spoolViewModel: ShareSpoolViewModel

    internal var beforeExtractForTest: (() -> Unit)? = null
    internal var afterInitialBootstrapForTest: (suspend () -> Unit)? = null
    internal var afterUnlockBootstrapForTest: (suspend () -> Unit)? = null
    internal val extractCountForTest = AtomicInteger(0)

    internal val isUnlockedForTest: Boolean
        get() = unlockedState.value

    internal val isLoadingItemsForTest: Boolean
        get() = loadingItemsState.value

    internal val isExtractingOrClearingForTest: Boolean
        get() = extractJob?.isActive == true || clearInFlight.get() > 0

    internal val currentSessionForTest: StoredSession?
        get() = bootstrapState.value?.session

    internal val spooledItemsForTest: List<PendingShareItem>
        get() = itemsState.value

    internal val isCompletedForTest: Boolean
        get() = completedState.value || spoolViewModel.completed

    internal fun setSpooledItemsForTest(items: List<PendingShareItem>) {
        items.forEach { spoolViewModel.trackFile(it.spooledFile) }
        spoolViewModel.setExtractedItems(items)
        itemsState.value = items
        completedState.value = false
    }

    internal fun setUnlockedForTest(unlocked: Boolean, biometricRequired: Boolean) {
        biometricEnabled = biometricRequired
        BiometricPolicy.applyWindowSecurity(this, biometricRequired)
        unlockedState.value = unlocked
    }

    internal fun triggerUnlockForTest() {
        onBiometricUnlocked()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        appGraph = TonaAppGraph.get(applicationContext)
        BiometricPolicy.applyWindowSecurity(this, appGraph.sessionStore.isBiometricEnabled())
        // Initialize on Main so ViewModelStore is never touched from Dispatchers.IO during clearSpooledState.
        spoolViewModel = ViewModelProvider(this)[ShareSpoolViewModel::class.java]
        if (finishIfCompleted()) return
        val restoredUnlocked = savedInstanceState?.getBoolean(KEY_UNLOCKED, false) ?: false
        lifecycleScope.launch {
            appGraph.authRevokedEvents.collect { handleSessionRevoked() }
        }
        lifecycleScope.launch {
            loadInitialBootstrap(restoredUnlocked)
        }
        setContent { ShareReceiverContent() }
    }

    override fun onResume() {
        super.onResume()
        if (finishIfCompleted()) return
        if (bootstrapState.value != null) {
            lifecycleScope.launch { reloadBootstrapAndMaybeExtract() }
        }
    }

    @Composable
    private fun ShareReceiverContent() {
        val currentBootstrap = bootstrapState.value
        TonaAppTheme(
            themeMode = currentBootstrap?.themeMode ?: AppThemeMode.SYSTEM,
            language = currentBootstrap?.language ?: AppLanguage.EN,
        ) {
            when {
                currentBootstrap == null -> ShareLoadingScreen()
                !unlockedState.value -> ShareBiometricGate(
                    errorText = bioErrorState.value,
                    onUnlock = ::promptBiometricUnlock,
                    onCancel = ::finish,
                )
                else -> ShareUploadScreen(
                    state = ShareUploadState(
                        loadingItems = loadingItemsState.value,
                        items = itemsState.value,
                        session = currentBootstrap.session,
                        completed = completedState.value,
                        skipped = skippedState.value,
                    ),
                    callbacks = ShareUploadCallbacks(
                        onUploadBatch = { activeSession, batch, onRevoked ->
                            uploadSharedBatch(
                                graph = appGraph,
                                session = activeSession,
                                items = batch,
                                onRevoked = {
                                    lifecycleScope.launch { handleSessionRevoked() }
                                    onRevoked()
                                },
                            )
                        },
                        onPruneSettled = ::pruneSettledShareItems,
                        onMarkCompleted = ::markShareCompleted,
                        onClose = ::finish,
                    ),
                )
            }
        }
    }

    private suspend fun loadInitialBootstrap(restoredUnlocked: Boolean) {
        val capturedStopGen = stopGeneration.get()
        val loaded = appGraph.sessionStore.loadBootstrapAsync()
        afterInitialBootstrapForTest?.invoke()
        biometricEnabled = loaded.biometricEnabled
        BiometricPolicy.applyWindowSecurity(this, loaded.biometricEnabled)
        bootstrapState.value = loaded
        val canRestoreUnlocked = restoredUnlocked &&
            stopGeneration.get() == capturedStopGen &&
            lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
        unlockedState.value = if (loaded.biometricEnabled) canRestoreUnlocked else true
        if (loaded.session == null) {
            clearSpooledState()
            return
        }
        if (unlockedState.value) {
            extractAndPublishItems()
        }
    }

    private suspend fun reloadBootstrapAndMaybeExtract() {
        val fresh = appGraph.sessionStore.loadBootstrapAsync()
        applyRefreshedBootstrap(fresh)
        if (fresh.session == null) {
            clearSpooledState()
            return
        }
        if (unlockedState.value) {
            extractAndPublishItems()
        }
    }

    private fun applyRefreshedBootstrap(fresh: SessionBootstrap) {
        val wasBiometricEnabled = biometricEnabled
        biometricEnabled = fresh.biometricEnabled
        BiometricPolicy.applyWindowSecurity(this, fresh.biometricEnabled)
        bootstrapState.value = fresh
        if (!fresh.biometricEnabled) {
            unlockedState.value = true
        } else if (!wasBiometricEnabled) {
            unlockedState.value = false
        }
    }

    private fun extractAndPublishItems() {
        if (finishIfCompleted()) return
        if (spoolViewModel.extracted) {
            itemsState.value = spoolViewModel.items
            skippedState.value = spoolViewModel.skipped
            loadingItemsState.value = false
            return
        }
        if (extractJob?.isActive == true) {
            return
        }
        loadingItemsState.value = true
        val job = lifecycleScope.launch(start = CoroutineStart.LAZY) {
            try {
                val extracted = suspendRunCatching {
                    withContext(Dispatchers.IO) {
                        beforeExtractForTest?.invoke()
                        coroutineContext.ensureActive()
                        extractCountForTest.incrementAndGet()
                        ShareIntentExtractor.extractShare(
                            this@ShareReceiverActivity,
                            spoolViewModel,
                            intent,
                            isActive = { coroutineContext.isActive },
                        )
                    }
                }.getOrElse { ShareExtraction(emptyList()) }
                if (!unlockedState.value || bootstrapState.value?.session == null) {
                    clearSpooledState()
                    return@launch
                }
                spoolViewModel.setExtractedItems(extracted.items, extracted.skipped)
                itemsState.value = extracted.items
                skippedState.value = extracted.skipped
                loadingItemsState.value = false
            } finally {
                if (extractJob === coroutineContext[Job]) {
                    extractJob = null
                    loadingItemsState.value = false
                }
            }
        }
        extractJob = job
        job.start()
    }

    private fun finishIfCompleted(): Boolean {
        if (!spoolViewModel.completed) return false
        completedState.value = true
        itemsState.value = emptyList()
        loadingItemsState.value = false
        finish()
        return true
    }

    private fun markShareCompleted() {
        spoolViewModel.markCompleted()
        completedState.value = true
    }

    private fun pruneSettledShareItem(item: PendingShareItem) {
        pruneSettledShareItems(listOf(item))
    }

    private fun pruneSettledShareItems(settledItems: Collection<PendingShareItem>) {
        if (settledItems.isEmpty()) return
        val (remainder, filesToDelete) = spoolViewModel.pruneSettledItems(settledItems)
        itemsState.value = remainder
        if (spoolViewModel.completed) {
            completedState.value = true
        }
        if (filesToDelete.isNotEmpty()) {
            lifecycleScope.launch(NonCancellable + Dispatchers.IO) {
                filesToDelete.forEach { runCatching { it.delete() } }
            }
        }
    }

    private suspend fun handleSessionRevoked() {
        if (finishIfCompleted()) return
        bootstrapState.value = bootstrapState.value?.copy(session = null)
        clearSpooledState()
    }

    private suspend fun clearSpooledState() {
        clearInFlight.incrementAndGet()
        try {
            val currentJob = currentCoroutineContext()[Job]
            val activeExtract = extractJob
            extractJob = null
            if (activeExtract != null && activeExtract !== currentJob) {
                activeExtract.cancel()
            }
            itemsState.value = emptyList()
            skippedState.value = ShareSkipSummary.NONE
            loadingItemsState.value = false
            completedState.value = false
            val spool = spoolViewModel
            val spoolDir = File(File(cacheDir, SPOOL_DIR_NAME), spool.spoolId)
            withContext(NonCancellable + Dispatchers.IO) {
                if (activeExtract != null && activeExtract !== currentJob) {
                    activeExtract.join()
                }
                spool.clearAndReset()
                if (spoolDir.exists()) spoolDir.deleteRecursively()
            }
        } finally {
            clearInFlight.decrementAndGet()
        }
    }

    override fun onStop() {
        super.onStop()
        stopGeneration.incrementAndGet()
        if (!isChangingConfigurations && biometricEnabled) {
            unlockedState.value = false
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putBoolean(KEY_UNLOCKED, unlockedState.value && isChangingConfigurations)
    }

    private fun promptBiometricUnlock() {
        val status = BiometricPolicy.checkAvailability(this)
        val deviceSecure = BiometricPolicy.isDeviceSecured(this)
        if (BiometricPolicy.shouldAutoUnlock(status, deviceSecure)) {
            onBiometricUnlocked()
            return
        }
        if (!BiometricPolicy.canPrompt(status)) {
            bioErrorState.value = getString(R.string.biometric_unavailable_error)
            return
        }
        val prompt = BiometricPrompt(
            this,
            ContextCompat.getMainExecutor(this),
            object : BiometricPrompt.AuthenticationCallback() {
                override fun onAuthenticationSucceeded(result: BiometricPrompt.AuthenticationResult) {
                    onBiometricUnlocked()
                }

                override fun onAuthenticationError(errorCode: Int, errString: CharSequence) {
                    bioErrorState.value = errString.toString()
                }
            },
        )
        val info = BiometricPrompt.PromptInfo.Builder()
            .setTitle(getString(R.string.biometric_unlock))
            .setSubtitle(getString(R.string.biometric_prompt_subtitle))
            .setAllowedAuthenticators(BiometricPolicy.allowedAuthenticators())
            .build()
        prompt.authenticate(info)
    }

    private fun onBiometricUnlocked() {
        if (finishIfCompleted()) return
        bioErrorState.value = null
        val capturedStopGen = stopGeneration.get()
        lifecycleScope.launch {
            val fresh = appGraph.sessionStore.loadBootstrapAsync()
            afterUnlockBootstrapForTest?.invoke()
            if (stopGeneration.get() != capturedStopGen || !lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
                return@launch
            }
            if (finishIfCompleted()) return@launch
            applyRefreshedBootstrap(fresh)
            unlockedState.value = true
            if (fresh.session == null) {
                clearSpooledState()
            } else {
                extractAndPublishItems()
            }
        }
    }

    private suspend fun uploadSharedBatch(
        graph: TonaAppGraph,
        session: StoredSession,
        items: List<PendingShareItem>,
        onRevoked: () -> Unit,
        onItemSettled: (PendingShareItem) -> Unit = ::pruneSettledShareItem,
    ): ShareBatchResult {
        val syncGen = graph.syncEngine.currentTransportGeneration()
        val settledPaths = Collections.synchronizedSet(HashSet<String>())
        val notifySettled: (PendingShareItem) -> Unit = { item ->
            if (settledPaths.add(item.spooledFile.absolutePath)) onItemSettled(item)
        }
        if (!graph.syncEngine.isOnline()) {
            val target = OfflineQueueTarget(graph.sessionStore, graph.syncEngine, session.baseUrl, session.deviceId, syncGen)
            return mapOfflineQueueOutcome(ShareBatchUploader.queueItemsOffline(target, items, notifySettled), items.size)
        }
        val wiped = AtomicBoolean(false)
        val client = ShareBatchUploader.buildClient(
            session = session,
            sessionStore = graph.sessionStore,
            syncEngine = graph.syncEngine,
            onRevoked = { if (wiped.compareAndSet(false, true)) onRevoked() },
            stringProvider = ::getString,
        )
        return try {
            ShareBatchUploader.uploadWithOfflineFallback(
                items = items,
                uploadItem = { item ->
                    val uploaded = client.uploadDocumentFileKeyed(item.filename, item.spooledFile, item.idempotencyKey)
                    notifySettled(item)
                    if (uploaded != null && graph.sessionStore.matchesSession(session.baseUrl, client.lastKnownDeviceId())) {
                        graph.syncEngine.updateCachedDocument(uploaded, expectedGeneration = syncGen)
                    }
                },
                queueOffline = { pending ->
                    val target = OfflineQueueTarget(
                        graph.sessionStore,
                        graph.syncEngine,
                        session.baseUrl,
                        client.lastKnownDeviceId(),
                        syncGen,
                    )
                    ShareBatchUploader.queueItemsOffline(target, pending, notifySettled)
                },
                onAuthRevoked = {
                    if (wiped.compareAndSet(false, true)) {
                        ShareBatchUploader.wipeSessionAndWorkspace(
                            sessionStore = graph.sessionStore,
                            syncEngine = graph.syncEngine,
                            onRevoked = onRevoked,
                            expectedSession = session.copy(
                                deviceId = client.lastKnownDeviceId(),
                                deviceToken = client.lastKnownDeviceToken(),
                            ),
                        )
                    }
                },
                onItemSettled = notifySettled,
            )
        } finally {
            client.detach()
        }
    }

    internal fun mapOfflineQueueOutcome(outcome: OfflineQueueOutcome, expectedCount: Int): ShareBatchResult =
        ShareBatchUploader.mapOfflineQueueOutcome(outcome, expectedCount)

    internal suspend fun uploadSharedBatchForTest(
        graph: TonaAppGraph,
        session: StoredSession,
        items: List<PendingShareItem>,
        onRevoked: () -> Unit = {},
    ): ShareBatchResult = uploadSharedBatch(graph, session, items, onRevoked)

    internal suspend fun queueItemsOfflineForTest(
        graph: TonaAppGraph,
        session: StoredSession,
        client: TonaClient,
        syncGen: Long,
        items: List<PendingShareItem>,
    ): OfflineQueueOutcome = ShareBatchUploader.queueItemsOffline(
        OfflineQueueTarget(graph.sessionStore, graph.syncEngine, session.baseUrl, client.lastKnownDeviceId(), syncGen),
        items,
    )

    companion object {
        internal const val KEY_UNLOCKED = "share_biometric_unlocked"
        internal const val SPOOL_DIR_NAME = OfflineWorkspaceStore.SHARE_SPOOL_DIR
    }
}
