// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.biometric.BiometricManager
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
import dev.tona.mobile.data.ShareUriValidator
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
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayInputStream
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
    private val stopGeneration = AtomicInteger(0)
    private lateinit var appGraph: TonaAppGraph
    private val spoolViewModel: ShareSpoolViewModel by lazy {
        ViewModelProvider(this)[ShareSpoolViewModel::class.java]
    }

    internal var beforeExtractForTest: (() -> Unit)? = null
    internal var afterUnlockBootstrapForTest: (suspend () -> Unit)? = null
    internal val extractCountForTest = AtomicInteger(0)

    internal val isUnlockedForTest: Boolean
        get() = unlockedState.value

    internal val currentSessionForTest: StoredSession?
        get() = bootstrapState.value?.session

    internal val spooledItemsForTest: List<PendingShareItem>
        get() = itemsState.value

    internal fun setUnlockedForTest(unlocked: Boolean, biometricRequired: Boolean) {
        biometricEnabled = biometricRequired
        unlockedState.value = unlocked
    }

    internal fun triggerUnlockForTest() {
        onBiometricUnlocked()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        appGraph = TonaAppGraph.get(applicationContext)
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
                    onClose = ::finish,
                )
            }
        }
    }

    private suspend fun loadInitialBootstrap(restoredUnlocked: Boolean) {
        val loaded = appGraph.sessionStore.loadBootstrapAsync()
        biometricEnabled = loaded.biometricEnabled
        bootstrapState.value = loaded
        unlockedState.value = if (loaded.biometricEnabled) restoredUnlocked else true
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
                val extracted = withContext(Dispatchers.IO) {
                    beforeExtractForTest?.invoke()
                    extractCountForTest.incrementAndGet()
                    extractSharedItems(intent)
                }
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
                }
            }
        }
        extractJob = job
        job.start()
    }

    private suspend fun handleSessionRevoked() {
        bootstrapState.value = bootstrapState.value?.copy(session = null)
        clearSpooledState()
    }

    private suspend fun clearSpooledState() {
        val currentJob = currentCoroutineContext()[Job]
        val activeExtract = extractJob
        extractJob = null
        if (activeExtract != null && activeExtract !== currentJob) {
            activeExtract.cancel()
        }
        itemsState.value = emptyList()
        loadingItemsState.value = false
        withContext(NonCancellable + Dispatchers.IO) {
            if (activeExtract != null && activeExtract !== currentJob) {
                activeExtract.join()
            }
            spoolViewModel.clearAndReset()
            val spoolDir = File(cacheDir, SPOOL_DIR_NAME)
            if (spoolDir.exists()) spoolDir.deleteRecursively()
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
        val manager = BiometricManager.from(this)
        val status = manager.canAuthenticate(BiometricPolicy.AUTHENTICATORS)
        if (BiometricPolicy.shouldAutoUnlock(status)) {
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
            .setAllowedAuthenticators(BiometricPolicy.AUTHENTICATORS)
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
        val wiped = AtomicBoolean(false)
        val syncGen = graph.syncEngine.currentTransportGeneration()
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
                    if (graph.sessionStore.matchesSession(session.baseUrl, client.currentDeviceId())) {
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
                            expectedSession = session,
                        )
                    }
                },
            )
        } finally {
            client.detach()
        }
    }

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
    ): OfflineQueueOutcome {
        var queuedCount = 0
        for (item in items) {
            if (!graph.sessionStore.matchesSession(session.baseUrl, client.currentDeviceId())) {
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
                return OfflineQueueOutcome.Failed(err.message.orEmpty())
            }
            if (result.getOrNull() == null) {
                return OfflineQueueOutcome.SessionMismatch
            }
            queuedCount += 1
        }
        return OfflineQueueOutcome.Queued(queuedCount)
    }

    private fun extractSharedItems(intent: Intent?): List<PendingShareItem> {
        if (intent == null) return emptyList()
        val spoolDir = File(cacheDir, SPOOL_DIR_NAME).apply { mkdirs() }
        ShareSpoolViewModel.pruneStaleSpoolFiles(spoolDir, keepPaths = spoolViewModel.activeFilePaths())
        val uris = mutableListOf<Uri>()
        when (intent.action) {
            Intent.ACTION_SEND -> {
                parcelableUri(intent, Intent.EXTRA_STREAM)?.let { uris.add(it) }
                if (uris.isEmpty()) {
                    val plain = intent.getStringExtra(Intent.EXTRA_TEXT)
                    if (!plain.isNullOrBlank()) {
                        val bytes = plain.toByteArray(Charsets.UTF_8)
                        if (bytes.size.toLong() <= ShareUriValidator.MAX_SHARE_BYTES) {
                            val file = createSpoolFile(spoolDir)
                            val written = ShareUriValidator.copyBoundedToFile(
                                ByteArrayInputStream(bytes),
                                file,
                                ShareUriValidator.MAX_SHARE_BYTES,
                            ) ?: return emptyList()
                            return listOf(PendingShareItem("shared-note.txt", "text/plain", written, file))
                        }
                    }
                }
            }
            Intent.ACTION_SEND_MULTIPLE -> uris.addAll(
                parcelableUriList(intent, Intent.EXTRA_STREAM).take(ShareUriValidator.MAX_SHARE_ITEMS),
            )
        }
        var remainingBudget = ShareUriValidator.MAX_AGGREGATE_SHARE_BYTES
        val extracted = mutableListOf<PendingShareItem>()
        for (uri in uris.take(ShareUriValidator.MAX_SHARE_ITEMS)) {
            if (remainingBudget <= 0L) break
            val perFileLimit = minOf(ShareUriValidator.MAX_SHARE_BYTES, remainingBudget)
            val item = spoolUri(uri, intent.type ?: "application/octet-stream", spoolDir, perFileLimit) ?: continue
            remainingBudget -= item.sizeBytes
            extracted.add(item)
        }
        return extracted
    }

    private fun createSpoolFile(spoolDir: File): File {
        val file = File.createTempFile("share-", ".bin", spoolDir)
        file.setReadable(false, false)
        file.setWritable(false, false)
        file.setReadable(true, true)
        file.setWritable(true, true)
        spoolViewModel.trackFile(file)
        return file
    }

    @Suppress("DEPRECATION")
    private fun parcelableUri(intent: Intent, key: String): Uri? =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(key, Uri::class.java)
        } else {
            intent.getParcelableExtra(key)
        }

    @Suppress("DEPRECATION")
    private fun parcelableUriList(intent: Intent, key: String): List<Uri> =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableArrayListExtra(key, Uri::class.java).orEmpty()
        } else {
            intent.getParcelableArrayListExtra<Uri>(key).orEmpty()
        }

    private fun spoolUri(
        uri: Uri,
        fallbackMime: String,
        spoolDir: File,
        maxBytes: Long,
    ): PendingShareItem? {
        if (!ShareUriValidator.isAllowedUri(uri.scheme, uri.authority, packageName)) {
            return null
        }
        val target = createSpoolFile(spoolDir)
        val written = runCatching {
            contentResolver.openInputStream(uri)?.use { ShareUriValidator.copyBoundedToFile(it, target, maxBytes) }
        }.getOrNull()
        if (written == null) {
            spoolViewModel.untrackAndDelete(target)
            return null
        }
        val filename = queryDisplayName(uri) ?: "shared-document.pdf"
        val mime = contentResolver.getType(uri) ?: fallbackMime
        return PendingShareItem(filename, mime, written, target)
    }

    private fun queryDisplayName(uri: Uri): String? =
        runCatching {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull()

    companion object {
        internal const val KEY_UNLOCKED = "share_biometric_unlocked"
        internal const val SPOOL_DIR_NAME = OfflineWorkspaceStore.SHARE_SPOOL_DIR
    }
}
