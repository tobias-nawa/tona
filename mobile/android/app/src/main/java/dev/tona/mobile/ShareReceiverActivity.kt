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
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.StoredSession
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.ui.components.TonaAppIconTile
import dev.tona.mobile.ui.theme.TonaAppTheme
import dev.tona.mobile.ui.theme.TonaTheme
import kotlinx.coroutines.launch

class ShareReceiverActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val store = SessionStore(this)
        val session = store.loadSession()
        val items = extractSharedItems(intent)

        setContent {
            TonaAppTheme(themeMode = store.loadTheme()) {
                ShareUploadScreen(
                    items = items,
                    session = session,
                    onClose = ::finish,
                )
            }
        }
    }

    private fun extractSharedItems(intent: Intent?): List<PendingShareItem> {
        if (intent == null) return emptyList()
        val uris = mutableListOf<Uri>()
        when (intent.action) {
            Intent.ACTION_SEND -> {
                parcelableUri(intent, Intent.EXTRA_STREAM)?.let { uris.add(it) }
                if (uris.isEmpty()) {
                    val plain = intent.getStringExtra(Intent.EXTRA_TEXT)
                    if (!plain.isNullOrBlank()) {
                        val bytes = plain.toByteArray(Charsets.UTF_8)
                        return listOf(PendingShareItem("shared-note.txt", "text/plain", bytes.size.toLong(), bytes))
                    }
                }
            }
            Intent.ACTION_SEND_MULTIPLE -> uris.addAll(parcelableUriList(intent, Intent.EXTRA_STREAM))
        }
        return uris.mapNotNull { readUri(it, intent.type ?: "application/octet-stream") }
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

    private fun readUri(uri: Uri, fallbackMime: String): PendingShareItem? {
        val bytes = runCatching { contentResolver.openInputStream(uri)?.use { it.readBytes() } }.getOrNull()
            ?: return null
        val filename = queryDisplayName(uri) ?: "shared-document.pdf"
        val mime = contentResolver.getType(uri) ?: fallbackMime
        return PendingShareItem(filename, mime, bytes.size.toLong(), bytes)
    }

    private fun queryDisplayName(uri: Uri): String? =
        runCatching {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull()
}

@Composable
private fun ShareUploadScreen(
    items: List<PendingShareItem>,
    session: StoredSession?,
    onClose: () -> Unit,
) {
    val colors = TonaTheme.colors
    val scope = rememberCoroutineScope()
    var uploading by remember { mutableStateOf(false) }
    var statusText by remember { mutableStateOf<String?>(null) }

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
            ShareHeaderRow(items)
            ShareDestinationCard(
                serverName = session?.serverName ?: stringResource(R.string.connected_demo),
                serverUrl = session?.baseUrl,
            )
            statusText?.let { Text(it, color = colors.danger, fontSize = 13.sp) }
            ShareActionButtons(
                uploading = uploading,
                enabled = items.isNotEmpty(),
                onCancel = onClose,
                onSave = {
                    val baseUrl = session?.baseUrl
                    if (baseUrl.isNullOrBlank()) {
                        onClose()
                    } else {
                        uploading = true
                        statusText = null
                        scope.launch {
                            val client = TonaClient(baseUrl, session.cookieHeader)
                            val res = runCatching { items.forEach { client.uploadDocument(it.filename, it.bytes) } }
                            uploading = false
                            res.onSuccess { onClose() }.onFailure { statusText = it.message ?: "Upload failed." }
                        }
                    }
                },
            )
            Spacer(Modifier.height(4.dp))
        }
    }
}

@Composable
private fun ShareHeaderRow(items: List<PendingShareItem>) {
    val colors = TonaTheme.colors
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        TonaAppIconTile(tileSize = 44.dp)
        Column(modifier = Modifier.weight(1f)) {
            Text(stringResource(R.string.share_filing_title), color = colors.ink, fontSize = 15.5.sp, fontWeight = FontWeight.SemiBold)
            val summary = if (items.size == 1) {
                "${items.first().filename} · ${(items.first().sizeBytes / 1024).coerceAtLeast(1)} KB"
            } else {
                "${items.size} files"
            }
            Text(summary, color = colors.muted, fontFamily = FontFamily.Monospace, fontSize = 12.sp)
        }
    }
}

@Composable
private fun ShareDestinationCard(serverName: String, serverUrl: String?) {
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(colors.subpane).padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Text(stringResource(R.string.scanner_auto_file), color = colors.muted, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold)
        Text(stringResource(R.string.share_auto_folder_hint), color = colors.accent, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
        Text("$serverName · ${serverUrl ?: "Offline"}", color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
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
