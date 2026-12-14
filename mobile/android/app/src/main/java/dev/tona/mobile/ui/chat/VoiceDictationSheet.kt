// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.chat

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import dev.tona.mobile.R
import dev.tona.mobile.data.VoiceRecorder
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.theme.TonaTheme
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun VoiceDictationSheetContent(
    offlineDemo: Boolean,
    onTranscribe: suspend (ByteArray) -> Result<String>,
    onSendTranscript: (String) -> Unit,
    onCancel: () -> Unit,
    recorder: VoiceRecorder = remember { VoiceRecorder() },
) {
    val colors = TonaTheme.colors
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()
    var elapsedSeconds by remember { mutableIntStateOf(0) }
    var transcribing by remember { mutableStateOf(false) }
    var recorderStarted by remember { mutableStateOf(offlineDemo) }
    var capturedWav by remember { mutableStateOf<ByteArray?>(null) }
    var transcriptionFailed by remember { mutableStateOf(false) }
    var errorText by remember { mutableStateOf<String?>(null) }
    var resumeToken by remember { mutableIntStateOf(0) }
    var stoppedWhileCapturing by remember { mutableStateOf(false) }
    val bars = remember { mutableStateListOf<Float>().apply { repeat(24) { add(0.25f) } } }
    val micUnavailableMsg = stringResource(R.string.voice_mic_unavailable)
    val maxDurationMsg = stringResource(R.string.voice_max_duration)

    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        hasPermission = it
    }
    DisposableEffect(lifecycleOwner, context) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> {
                    hasPermission = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                        PackageManager.PERMISSION_GRANTED
                    if (stoppedWhileCapturing && capturedWav == null) {
                        stoppedWhileCapturing = false
                        recorder.invalidatePendingStart()
                        resumeToken += 1
                    }
                }
                Lifecycle.Event.ON_STOP -> {
                    if (!offlineDemo && capturedWav == null) {
                        stoppedWhileCapturing = true
                        recorderStarted = false
                        val stopGen = recorder.invalidatePendingStart()
                        scope.launch(Dispatchers.IO) { recorder.cancelIfGeneration(stopGen) }
                    }
                }
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
    LaunchedEffect(offlineDemo) {
        if (!offlineDemo && !hasPermission) {
            permissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
    }
    LaunchedEffect(hasPermission, offlineDemo, capturedWav, resumeToken) {
        if (!offlineDemo && hasPermission && capturedWav == null && !stoppedWhileCapturing) {
            val startGen = recorder.currentGeneration()
            val started = withContext(Dispatchers.IO) {
                recorder.startIfGeneration(
                    expectedGeneration = startGen,
                    onAmplitude = { amp ->
                        scope.launch {
                            if (bars.isNotEmpty()) bars.removeAt(0)
                            bars.add(amp.coerceIn(0.12f, 1f))
                        }
                    },
                    onError = {
                        scope.launch {
                            recorderStarted = false
                            withContext(Dispatchers.IO) { recorder.cancel() }
                            errorText = micUnavailableMsg
                        }
                    },
                    onMaxDurationReached = {
                        scope.launch {
                            recorderStarted = false
                            capturedWav = withContext(Dispatchers.IO) { recorder.stopAndBuildWav() }
                            errorText = maxDurationMsg
                        }
                    },
                )
            }
            if (!stoppedWhileCapturing && recorder.currentGeneration() == startGen) {
                recorderStarted = started
                errorText = if (!started) micUnavailableMsg else null
            }
        } else if (!offlineDemo && !hasPermission) {
            recorderStarted = false
        }
    }
    val canCapture = offlineDemo || (hasPermission && recorderStarted)
    val canSubmit = canCapture || capturedWav != null
    LaunchedEffect(offlineDemo, canCapture, transcribing) {
        if (!canCapture || transcribing) return@LaunchedEffect
        while (true) {
            delay(1000)
            elapsedSeconds += 1
            if (offlineDemo && bars.isNotEmpty()) {
                bars.removeAt(0)
                bars.add(((elapsedSeconds * 37) % 70 + 25) / 100f)
            }
        }
    }
    DisposableEffect(Unit) {
        onDispose {
            recorder.markDisposed()
            CoroutineScope(Dispatchers.IO).launch { recorder.close() }
        }
    }

    Column(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        VoiceSheetHeader(elapsedSeconds)
        if (!offlineDemo && !hasPermission) {
            VoicePermissionDeniedCard(
                onGrant = { permissionLauncher.launch(Manifest.permission.RECORD_AUDIO) },
                onOpenSettings = {
                    runCatching {
                        val intent = Intent(
                            Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                            Uri.fromParts("package", context.packageName, null),
                        ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                        context.startActivity(intent)
                    }
                },
            )
        } else {
            VoiceWaveformBox(bars)
        }
        if (offlineDemo) {
            Text(
                text = "\"${stringResource(R.string.voice_sample_transcript)}\"",
                color = colors.inkBody,
                fontSize = 14.sp,
                modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(colors.surface).padding(12.dp),
            )
        }
        errorText?.let { Text(text = it, color = colors.danger, fontSize = 13.sp) }
        VoiceLanCaption()
        val noSpeechMsg = stringResource(R.string.voice_no_speech)
        val failedMsg = stringResource(R.string.voice_failed)
        VoiceActionButtons(
            transcribing = transcribing,
            sendEnabled = canSubmit,
            isRetry = transcriptionFailed && capturedWav != null,
            onCancel = {
                capturedWav = null
                transcriptionFailed = false
                recorderStarted = false
                recorder.markDisposed()
                CoroutineScope(Dispatchers.IO).launch { recorder.close() }
                onCancel()
            },
            onSend = {
                transcribing = true
                transcriptionFailed = false
                errorText = null
                scope.launch {
                    val wav = capturedWav ?: run {
                        recorderStarted = false
                        val built = if (offlineDemo) {
                            ByteArray(0)
                        } else {
                            withContext(Dispatchers.IO) { recorder.stopAndBuildWav() }
                        }
                        capturedWav = built
                        built
                    }
                    val res = onTranscribe(wav)
                    transcribing = false
                    res.onSuccess { txt ->
                        if (txt.isNotBlank()) {
                            capturedWav = null
                            transcriptionFailed = false
                            onSendTranscript(txt)
                        } else {
                            transcriptionFailed = true
                            errorText = noSpeechMsg
                        }
                    }.onFailure { err ->
                        transcriptionFailed = true
                        errorText = err.message ?: failedMsg
                    }
                }
            },
        )
        Spacer(Modifier.height(16.dp))
    }
}

@Composable
private fun VoicePermissionDeniedCard(
    onGrant: () -> Unit,
    onOpenSettings: () -> Unit,
) {
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(colors.subpane)
            .padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text(
            text = stringResource(R.string.mic_permission_needed),
            color = colors.inkBody,
            fontSize = 13.5.sp,
            textAlign = TextAlign.Center,
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                onClick = onGrant,
                modifier = Modifier.testTag(TestTags.VOICE_GRANT_PERMISSION),
                shape = RoundedCornerShape(8.dp),
                colors = ButtonDefaults.buttonColors(containerColor = colors.cta, contentColor = colors.ctaInk),
            ) {
                Text(stringResource(R.string.grant_mic_permission), fontSize = 13.sp)
            }
            OutlinedButton(
                onClick = onOpenSettings,
                shape = RoundedCornerShape(8.dp),
            ) {
                Text(stringResource(R.string.open_app_settings), color = colors.ink, fontSize = 13.sp)
            }
        }
    }
}

@Composable
private fun VoiceSheetHeader(elapsedSeconds: Int) {
    val colors = TonaTheme.colors
    val mins = (elapsedSeconds / 60).toString().padStart(2, '0')
    val secs = (elapsedSeconds % 60).toString().padStart(2, '0')
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.voice_listening), color = colors.ink, fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
        Text("$mins:$secs", color = colors.accent, fontFamily = FontFamily.Monospace, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun VoiceWaveformBox(bars: List<Float>) {
    val colors = TonaTheme.colors
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(76.dp)
            .clip(RoundedCornerShape(12.dp))
            .background(colors.subpane)
            .padding(horizontal = 16.dp, vertical = 12.dp),
    ) {
        Canvas(modifier = Modifier.fillMaxWidth().height(52.dp)) {
            val count = bars.size.coerceAtLeast(1)
            val slot = size.width / count
            val barW = (slot * 0.5f).coerceAtMost(6.dp.toPx())
            bars.forEachIndexed { idx, level ->
                val h = (size.height * level).coerceAtLeast(6.dp.toPx())
                drawRoundRect(
                    color = colors.accent,
                    topLeft = Offset(idx * slot + (slot - barW) / 2f, (size.height - h) / 2f),
                    size = Size(barW, h),
                    cornerRadius = CornerRadius(barW / 2f, barW / 2f),
                )
            }
        }
    }
}

@Composable
private fun VoiceLanCaption() {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Icons.Outlined.CheckCircle, null, tint = colors.muted, modifier = Modifier.size(14.dp))
        Spacer(Modifier.size(6.dp))
        Text(stringResource(R.string.voice_lan_caption), color = colors.muted, fontSize = 12.sp)
    }
}

@Composable
private fun VoiceActionButtons(
    transcribing: Boolean,
    sendEnabled: Boolean,
    isRetry: Boolean,
    onCancel: () -> Unit,
    onSend: () -> Unit,
) {
    val colors = TonaTheme.colors
    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        OutlinedButton(
            onClick = onCancel,
            modifier = Modifier.weight(1f).height(44.dp),
            shape = RoundedCornerShape(8.dp),
            enabled = !transcribing,
        ) {
            Text(stringResource(R.string.cancel), color = colors.ink)
        }
        Button(
            onClick = onSend,
            modifier = Modifier.weight(1f).height(44.dp).testTag(TestTags.VOICE_SEND_BUTTON),
            shape = RoundedCornerShape(8.dp),
            colors = ButtonDefaults.buttonColors(containerColor = colors.cta, contentColor = colors.ctaInk),
            enabled = !transcribing && sendEnabled,
        ) {
            if (transcribing) {
                CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp, color = colors.ctaInk)
            } else {
                Text(stringResource(if (isRetry) R.string.retry else R.string.send))
            }
        }
    }
}
