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
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.SessionBootstrap
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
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
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class ShareReceiverActivity : AppCompatActivity() {
    private val unlockedState = mutableStateOf(false)
    private val bioErrorState = mutableStateOf<String?>(null)
    private val bootstrapState = mutableStateOf<SessionBootstrap?>(null)
    private val loadingItemsState = mutableStateOf(false)
    private val itemsState = mutableStateOf<List<PendingShareItem>>(emptyList())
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
                    loadingItems = loadingItemsState.value,
                    items = itemsState.value,
                    session = currentBootstrap.session,
                    onUploadBatch = { activeSession, batch, onRevoked ->
                        uploadSharedBatch(appGraph, activeSession, batch) {
                            lifecycleScope.launch { handleSessionRevoked() }
                            onRevoked()
                        }
                    },
                    onPruneUploaded = ::pruneUploadedShareItems,
                    onClose = ::finish,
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
        if (spoolViewModel.extracted) {
            itemsState.value = spoolViewModel.items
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
                        ShareIntentExtractor.extractSharedItems(
                            this@ShareReceiverActivity,
                            spoolViewModel,
                            intent,
                            isActive = { coroutineContext.isActive },
                        )
                    }
                }.getOrElse { emptyList() }
                if (!unlockedState.value || bootstrapState.value?.session == null) {
                    clearSpooledState()
                    return@launch
                }
                spoolViewModel.setExtractedItems(extracted)
                itemsState.value = extracted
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

    private fun pruneUploadedShareItems(uploadedCount: Int) {
        if (uploadedCount <= 0) return
        val (remainder, filesToDelete) = spoolViewModel.pruneUploadedItems(uploadedCount)
        itemsState.value = remainder
        if (filesToDelete.isNotEmpty()) {
            lifecycleScope.launch(NonCancellable + Dispatchers.IO) {
                filesToDelete.forEach { runCatching { it.delete() } }
            }
        }
    }

    private suspend fun handleSessionRevoked() {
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
            loadingItemsState.value = false
            val spool = spoolViewModel
            val spoolDir = File(cacheDir, SPOOL_DIR_NAME)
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
        bioErrorState.value = null
        val capturedStopGen = stopGeneration.get()
        lifecycleScope.launch {
            val fresh = appGraph.sessionStore.loadBootstrapAsync()
            afterUnlockBootstrapForTest?.invoke()
            if (stopGeneration.get() != capturedStopGen || !lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
                return@launch
            }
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
    ): ShareBatchResult {
        val syncGen = graph.syncEngine.currentTransportGeneration()
        if (!graph.syncEngine.isOnline()) {
            return mapOfflineQueueOutcome(queueItemsOfflineByIdentity(graph, session.baseUrl, session.deviceId, syncGen, items), items.size)
        }
        val wiped = AtomicBoolean(false)
        val client = ShareBatchUploader.buildClient(
            session = session,
            sessionStore = graph.sessionStore,
            syncEngine = graph.syncEngine,
            onRevoked = {
                if (wiped.compareAndSet(false, true)) onRevoked()
            },
            stringProvider = ::getString,
        )
        return try {
            ShareBatchUploader.uploadWithOfflineFallback(
                items = items,
                uploadItem = { item ->
                    val uploaded = client.uploadDocumentFile(item.filename, item.spooledFile)
                    if (uploaded != null && graph.sessionStore.matchesSession(session.baseUrl, client.lastKnownDeviceId())) {
                        graph.syncEngine.updateCachedDocument(uploaded, expectedGeneration = syncGen)
                    }
                },
                queueOffline = { pending ->
                    queueItemsOffline(graph, session, client, syncGen, pending)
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
            )
        } finally {
            client.detach()
        }
    }

    private fun mapOfflineQueueOutcome(outcome: OfflineQueueOutcome, expectedCount: Int): ShareBatchResult = when (outcome) {
        is OfflineQueueOutcome.Queued -> {
            if (outcome.count >= expectedCount) {
                ShareBatchResult.QueuedRemainder(uploadedCount = 0, queuedCount = outcome.count)
            } else {
                ShareBatchResult.Failed(uploadedCount = 0, code = 0, message = "")
            }
        }
        OfflineQueueOutcome.SessionMismatch -> ShareBatchResult.Failed(uploadedCount = 0, code = 401, message = "")
        is OfflineQueueOutcome.Failed -> ShareBatchResult.Failed(uploadedCount = 0, code = 0, message = outcome.message)
    }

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
    ): OfflineQueueOutcome = queueItemsOffline(graph, session, client, syncGen, items)

    private suspend fun queueItemsOffline(
        graph: TonaAppGraph,
        session: StoredSession,
        client: TonaClient,
        syncGen: Long,
        items: List<PendingShareItem>,
    ): OfflineQueueOutcome = queueItemsOfflineByIdentity(graph, session.baseUrl, client.lastKnownDeviceId(), syncGen, items)

    private suspend fun queueItemsOfflineByIdentity(
        graph: TonaAppGraph,
        baseUrl: String,
        deviceId: String?,
        syncGen: Long,
        items: List<PendingShareItem>,
    ): OfflineQueueOutcome {
        var queuedCount = 0
        for (item in items) {
            if (!graph.sessionStore.matchesSession(baseUrl, deviceId)) {
                return OfflineQueueOutcome.SessionMismatch
            }
            val result = suspendRunCatching {
                graph.syncEngine.queueUploadFile(
                    filename = item.filename,
                    mimeType = item.mimeType,
                    sourceFile = item.spooledFile,
                    suggestedFolder = item.suggestedFolder,
                    expectedGeneration = syncGen,
                )
            }
            val err = result.exceptionOrNull()
            if (err != null) {
                return OfflineQueueOutcome.Failed(err.message.orEmpty(), queuedCount = queuedCount)
            }
            if (result.getOrNull() == null) {
                return OfflineQueueOutcome.SessionMismatch
            }
            queuedCount += 1
        }
        return OfflineQueueOutcome.Queued(queuedCount)
    }

    companion object {
        internal const val KEY_UNLOCKED = "share_biometric_unlocked"
        internal const val SPOOL_DIR_NAME = OfflineWorkspaceStore.SHARE_SPOOL_DIR
    }
}
