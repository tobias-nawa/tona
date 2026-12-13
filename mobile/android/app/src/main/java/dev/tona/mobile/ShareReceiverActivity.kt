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
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.ViewModelProvider
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.BiometricPolicy
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.SessionBootstrap
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.ShareBatchUploader
import dev.tona.mobile.data.ShareSpoolViewModel
import dev.tona.mobile.data.ShareUriValidator
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.suspendRunCatching
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.ui.components.TonaAppIconTile
import dev.tona.mobile.ui.theme.TonaAppTheme
import dev.tona.mobile.ui.theme.TonaTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayInputStream
import java.io.File

class ShareReceiverActivity : AppCompatActivity() {
    private val unlockedState = mutableStateOf(false)
    private val bioErrorState = mutableStateOf<String?>(null)
    private val spoolViewModel: ShareSpoolViewModel by lazy {
        ViewModelProvider(this)[ShareSpoolViewModel::class.java]
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val graph = TonaAppGraph.get(applicationContext)
        val restoredUnlocked = savedInstanceState?.getBoolean(KEY_UNLOCKED, false) ?: false

        setContent {
            var bootstrap by remember { mutableStateOf<SessionBootstrap?>(null) }
            var loadingItems by remember { mutableStateOf(!spoolViewModel.extracted) }
            var items by remember { mutableStateOf(spoolViewModel.items) }

            LaunchedEffect(intent) {
                val loadedBootstrap = graph.sessionStore.loadBootstrapAsync()
                bootstrap = loadedBootstrap
                unlockedState.value = if (loadedBootstrap.biometricEnabled) restoredUnlocked else true
                if (spoolViewModel.extracted) {
                    items = spoolViewModel.items
                    loadingItems = false
                } else {
                    loadingItems = true
                    val extracted = withContext(Dispatchers.IO) { extractSharedItems(intent) }
                    spoolViewModel.setExtractedItems(extracted)
                    items = extracted
                    loadingItems = false
                }
            }

            val currentBootstrap = bootstrap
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
                        loadingItems = loadingItems,
                        items = items,
                        session = currentBootstrap.session,
                        onUploadBatch = { activeSession, batch, onRevoked ->
                            uploadSharedBatch(graph, activeSession, batch, onRevoked)
                        },
                        onClose = ::finish,
                    )
                }
            }
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putBoolean(KEY_UNLOCKED, unlockedState.value)
    }

    private fun promptBiometricUnlock() {
        val manager = BiometricManager.from(this)
        val status = manager.canAuthenticate(BiometricPolicy.AUTHENTICATORS)
        if (BiometricPolicy.shouldAutoUnlock(status)) {
            unlockedState.value = true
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
                    bioErrorState.value = null
                    unlockedState.value = true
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

    private suspend fun uploadSharedBatch(
        graph: TonaAppGraph,
        session: StoredSession,
        items: List<PendingShareItem>,
        onRevoked: () -> Unit,
    ): ShareBatchResult {
        val client = ShareBatchUploader.buildClient(
            session = session,
            sessionStore = graph.sessionStore,
            syncEngine = graph.syncEngine,
            onRevoked = onRevoked,
        )
        return ShareBatchUploader.uploadWithOfflineFallback(
            items = items,
            uploadItem = { item ->
                val uploaded = client.uploadDocumentFile(item.filename, item.spooledFile)
                graph.syncEngine.updateCachedDocument(uploaded)
            },
            queueOffline = { pending -> queueItemsOffline(graph.syncEngine, pending) },
        )
    }

    private suspend fun queueItemsOffline(syncEngine: SyncEngine, items: List<PendingShareItem>) {
        for (item in items) {
            suspendRunCatching {
                syncEngine.queueUploadFile(
                    filename = item.filename,
                    mimeType = item.mimeType,
                    sourceFile = item.spooledFile,
                    suggestedFolder = item.suggestedFolder,
                )
            }
        }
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
        private const val KEY_UNLOCKED = "share_biometric_unlocked"
        private const val SPOOL_DIR_NAME = "share_spool"
    }
}

@Composable
private fun ShareLoadingScreen() {
    Box(
        modifier = Modifier.fillMaxSize().background(TonaTheme.colors.sheet),
        contentAlignment = Alignment.Center,
    ) {
        CircularProgressIndicator(color = TonaTheme.colors.accent)
    }
}

@Composable
private fun ShareBiometricGate(
    errorText: String?,
    onUnlock: () -> Unit,
    onCancel: () -> Unit,
) {
    val colors = TonaTheme.colors
    LaunchedEffect(Unit) { onUnlock() }
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(colors.sheet)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        TonaAppIconTile(tileSize = 56.dp)
        Spacer(Modifier.height(16.dp))
        Text(stringResource(R.string.biometric_locked_title), color = colors.ink, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
        errorText?.let {
            Spacer(Modifier.height(8.dp))
            Text(it, color = colors.danger, fontSize = 13.sp)
        }
        Spacer(Modifier.height(16.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            OutlinedButton(onClick = onCancel, shape = RoundedCornerShape(8.dp)) {
                Text(stringResource(R.string.cancel), color = colors.ink)
            }
            Button(
                onClick = onUnlock,
                shape = RoundedCornerShape(8.dp),
                colors = ButtonDefaults.buttonColors(containerColor = colors.cta, contentColor = colors.ctaInk),
            ) {
                Text(stringResource(R.string.biometric_unlock_cta))
            }
        }
    }
}

@Composable
private fun ShareUploadScreen(
    loadingItems: Boolean,
    items: List<PendingShareItem>,
    session: StoredSession?,
    onUploadBatch: suspend (StoredSession, List<PendingShareItem>, () -> Unit) -> ShareBatchResult,
    onClose: () -> Unit,
) {
    val colors = TonaTheme.colors
    val scope = rememberCoroutineScope()
    var activeSession by remember(session) { mutableStateOf(session) }
    var uploading by remember { mutableStateOf(false) }
    var closing by remember { mutableStateOf(false) }
    var statusText by remember { mutableStateOf<String?>(null) }
    var isErrorStatus by remember { mutableStateOf(false) }
    val queuedMsg = stringResource(R.string.share_queued_offline)
    val pairFirstMsg = stringResource(R.string.share_pair_first)
    val uploadFailedMsg = stringResource(R.string.share_upload_failed)
    val pairedSession = activeSession?.takeIf { it.baseUrl.isNotBlank() }

    Box(
        modifier = Modifier.fillMaxSize().background(colors.shell).statusBarsPadding().navigationBarsPadding(),
        contentAlignment = Alignment.BottomCenter,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
                .background(colors.sheet)
                .padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            ShareHeaderRow(loadingItems = loadingItems, items = items)
            ShareDestinationCard(session = pairedSession)
            if (!loadingItems && items.isEmpty()) {
                Text(stringResource(R.string.share_no_supported_files), color = colors.danger, fontSize = 13.sp)
            }
            statusText?.let { Text(it, color = if (isErrorStatus) colors.danger else colors.accent, fontSize = 13.sp) }
            ShareActionButtons(
                uploading = uploading || loadingItems,
                enabled = pairedSession != null && !loadingItems && !closing && items.isNotEmpty(),
                onCancel = onClose,
                onSave = {
                    val current = pairedSession ?: return@ShareActionButtons
                    uploading = true
                    statusText = null
                    isErrorStatus = false
                    scope.launch {
                        val outcome = onUploadBatch(current, items) { activeSession = null }
                        uploading = false
                        when (outcome) {
                            ShareBatchResult.AllUploaded -> onClose()
                            is ShareBatchResult.QueuedRemainder -> {
                                closing = true
                                statusText = queuedMsg
                                delay(1_200L)
                                onClose()
                            }
                            is ShareBatchResult.Failed -> {
                                isErrorStatus = true
                                if (outcome.code == 401 || outcome.code == 403) activeSession = null
                                statusText = if (outcome.code == 401 || outcome.code == 403) pairFirstMsg else outcome.message.ifBlank { uploadFailedMsg }
                            }
                        }
                    }
                },
            )
            Spacer(Modifier.height(4.dp))
        }
    }
}

@Composable
private fun ShareHeaderRow(loadingItems: Boolean, items: List<PendingShareItem>) {
    val colors = TonaTheme.colors
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        TonaAppIconTile(tileSize = 44.dp)
        Column(modifier = Modifier.weight(1f)) {
            Text(stringResource(R.string.share_filing_title), color = colors.ink, fontSize = 15.5.sp, fontWeight = FontWeight.SemiBold)
            val summary = when {
                loadingItems -> stringResource(R.string.share_loading_items)
                items.size == 1 -> stringResource(R.string.share_single_file_summary, items.first().filename, (items.first().sizeBytes / 1024).coerceAtLeast(1))
                else -> stringResource(R.string.share_files_count, items.size)
            }
            Text(summary, color = colors.muted, fontFamily = FontFamily.Monospace, fontSize = 12.sp)
        }
    }
}

@Composable
private fun ShareDestinationCard(session: StoredSession?) {
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(colors.subpane).padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Text(stringResource(R.string.scanner_auto_file), color = colors.muted, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold)
        if (session != null) {
            Text(stringResource(R.string.share_auto_folder_hint), color = colors.accent, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
            Text("${session.serverName} · ${session.baseUrl}", color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
        } else {
            Text(stringResource(R.string.share_pair_first), color = colors.danger, fontSize = 13.sp, fontWeight = FontWeight.Medium)
        }
    }
}

@Composable
private fun ShareActionButtons(
    uploading: Boolean,
    enabled: Boolean,
    onCancel: () -> Unit,
    onSave: () -> Unit,
) {
    val colors = TonaTheme.colors
    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        OutlinedButton(
            onClick = onCancel,
            modifier = Modifier.weight(1f).height(44.dp),
            shape = RoundedCornerShape(8.dp),
            enabled = !uploading,
        ) {
            Text(stringResource(R.string.cancel), color = colors.ink)
        }
        Button(
            onClick = onSave,
            modifier = Modifier.weight(1f).height(44.dp),
            shape = RoundedCornerShape(8.dp),
            colors = ButtonDefaults.buttonColors(containerColor = colors.cta, contentColor = colors.ctaInk),
            enabled = !uploading && enabled,
        ) {
            if (uploading) {
                CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp, color = colors.ctaInk)
            } else {
                Text(stringResource(R.string.save_to_tona))
            }
        }
    }
}
