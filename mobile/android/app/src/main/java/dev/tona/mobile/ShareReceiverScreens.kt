// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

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
import dev.tona.mobile.data.PendingShareItem
import dev.tona.mobile.data.ShareBatchResult
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.ui.components.TonaAppIconTile
import dev.tona.mobile.ui.theme.TonaTheme
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

@Composable
internal fun ShareLoadingScreen() {
    Box(
        modifier = Modifier.fillMaxSize().background(TonaTheme.colors.sheet),
        contentAlignment = Alignment.Center,
    ) {
        CircularProgressIndicator(color = TonaTheme.colors.accent)
    }
}

@Composable
internal fun ShareBiometricGate(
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
internal fun ShareUploadScreen(
    loadingItems: Boolean,
    items: List<PendingShareItem>,
    session: StoredSession?,
    onUploadBatch: suspend (StoredSession, List<PendingShareItem>, () -> Unit) -> ShareBatchResult,
    onPruneUploaded: (Int) -> Unit = {},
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
                                if (outcome.uploadedCount > 0) onPruneUploaded(outcome.uploadedCount)
                                closing = true
                                statusText = queuedMsg
                                delay(1_200L)
                                onClose()
                            }
                            is ShareBatchResult.Failed -> {
                                if (outcome.uploadedCount > 0) onPruneUploaded(outcome.uploadedCount)
                                isErrorStatus = true
                                if (outcome.authRevoked) activeSession = null
                                statusText = if (outcome.authRevoked) pairFirstMsg else outcome.message.ifBlank { uploadFailedMsg }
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
