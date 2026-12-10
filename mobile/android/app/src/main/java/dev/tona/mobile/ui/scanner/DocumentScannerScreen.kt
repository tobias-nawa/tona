// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.scanner

import android.content.Context
import android.util.Size
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import dev.tona.mobile.R
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.components.rememberDecodedBitmap
import dev.tona.mobile.ui.theme.ForceDarkSystemBars
import java.io.ByteArrayOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

private val DOC_BG = Color(0xFF0C0F15)
private val DOC_PANEL = Color(0xFF141820)
private val DOC_INK = Color(0xFFE5E8EE)
private val DOC_MUTED = Color(0xFFC4CBD6)
private val DOC_STEEL = Color(0xFF68AEE0)
private val DOC_CTA = Color(0xFF1D557A)
private val DOC_DANGER = Color(0xFFE87A75)
private const val MAX_CAPTURE_EDGE_PX = 2048

@Composable
fun DocumentScannerScreen(
    onSaveScan: (filename: String, bytes: ByteArray) -> Unit,
    onCancel: () -> Unit,
) {
    ForceDarkSystemBars()
    val context = LocalContext.current
    val permission = rememberCameraPermission()
    var capturedBytes by remember { mutableStateOf<ByteArray?>(null) }
    var cameraUnavailable by remember { mutableStateOf(false) }
    var captureError by remember { mutableStateOf<String?>(null) }
    var capturing by remember { mutableStateOf(false) }
    val captureExecutor = remember { Executors.newSingleThreadExecutor() }
    val imageCapture = remember {
        val resolutionSelector = ResolutionSelector.Builder()
            .setResolutionStrategy(
                ResolutionStrategy(
                    Size(MAX_CAPTURE_EDGE_PX, MAX_CAPTURE_EDGE_PX),
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER,
                ),
            )
            .build()
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .setResolutionSelector(resolutionSelector)
            .build()
    }
    DisposableEffect(captureExecutor) {
        onDispose { captureExecutor.shutdownNow() }
    }
    val captureFailedMsg = stringResource(R.string.scanner_capture_failed)

    Column(
        modifier = Modifier.fillMaxSize().background(DOC_BG).statusBarsPadding().navigationBarsPadding(),
    ) {
        val pill = if (capturedBytes == null) {
            stringResource(R.string.scanner_pill_capture, stringResource(R.string.scan))
        } else {
            stringResource(R.string.scanner_pill_review, stringResource(R.string.scanner_preview))
        }
        ScannerTopBar(pillText = pill, onCancel = onCancel)
        DocumentViewfinder(
            capturedBytes = capturedBytes,
            permission = permission,
            cameraUnavailable = cameraUnavailable,
            captureError = captureError,
            imageCapture = imageCapture,
            onCameraError = { cameraUnavailable = true },
            onOpenSettings = { openAppSettings(context) },
            modifier = Modifier.weight(1f),
        )
        val current = capturedBytes
        if (current != null) {
            ReviewControlBar(
                onRetake = {
                    capturedBytes = null
                    captureError = null
                },
                onSave = {
                    val stamp = SimpleDateFormat("yyyy-MM-dd-HHmmss", Locale.US).format(Date())
                    onSaveScan("scan-$stamp.jpg", current)
                },
            )
        } else if (permission.hasPermission && !cameraUnavailable) {
            CaptureControlBar(
                capturing = capturing,
                onCapture = {
                    capturing = true
                    captureError = null
                    capturePhoto(
                        context = context,
                        imageCapture = imageCapture,
                        captureExecutor = captureExecutor,
                        hasPermission = permission.hasPermission,
                        onBytes = { bytes ->
                            capturing = false
                            capturedBytes = bytes
                        },
                        onError = {
                            capturing = false
                            captureError = captureFailedMsg
                        },
                    )
                },
            )
        }
    }
}

@Composable
private fun DocumentViewfinder(
    capturedBytes: ByteArray?,
    permission: CameraPermissionState,
    cameraUnavailable: Boolean,
    captureError: String?,
    imageCapture: ImageCapture,
    onCameraError: () -> Unit,
    onOpenSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp, vertical = 8.dp)
            .clip(RoundedCornerShape(16.dp))
            .background(DOC_PANEL),
        contentAlignment = Alignment.Center,
    ) {
        when {
            capturedBytes != null -> {
                val bmp = rememberDecodedBitmap(capturedBytes, MAX_CAPTURE_EDGE_PX, MAX_CAPTURE_EDGE_PX)
                if (bmp != null) {
                    Image(
                        bitmap = bmp,
                        contentDescription = stringResource(R.string.scan),
                        contentScale = ContentScale.Fit,
                        modifier = Modifier.fillMaxSize().padding(16.dp).clip(RoundedCornerShape(8.dp)),
                    )
                }
            }
            !permission.hasPermission -> CameraPermissionPrompt(
                message = stringResource(R.string.camera_permission_needed),
                onGrant = permission.requestPermission,
                onOpenSettings = onOpenSettings,
            )
            cameraUnavailable -> CameraErrorView(message = stringResource(R.string.camera_unavailable))
            else -> {
                CameraXDocPreview(imageCapture = imageCapture, onCameraError = onCameraError)
                ScannerCornerFrame(modifier = Modifier.fillMaxSize().padding(28.dp))
                val bottomLabel = captureError ?: stringResource(R.string.scanner_frame_hint)
                val bottomColor = if (captureError != null) DOC_DANGER else DOC_INK
                Text(
                    text = bottomLabel,
                    color = bottomColor,
                    fontSize = 12.sp,
                    textAlign = TextAlign.Center,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(horizontal = 16.dp, vertical = 14.dp)
                        .clip(RoundedCornerShape(999.dp))
                        .background(DOC_BG)
                        .padding(horizontal = 12.dp, vertical = 5.dp),
                )
            }
        }
    }
}

@Composable
private fun CameraXDocPreview(
    imageCapture: ImageCapture,
    onCameraError: () -> Unit,
) {
    val lifecycleOwner = LocalLifecycleOwner.current
    val disposed = remember { AtomicBoolean(false) }
    var boundProvider by remember { mutableStateOf<ProcessCameraProvider?>(null) }

    DisposableEffect(Unit) {
        onDispose {
            disposed.set(true)
            runCatching { boundProvider?.unbindAll() }
            boundProvider = null
        }
    }

    AndroidView(
        modifier = Modifier.fillMaxSize(),
        factory = { ctx ->
            val previewView = PreviewView(ctx)
            val future = ProcessCameraProvider.getInstance(ctx)
            future.addListener(
                {
                    val provider = runCatching { future.get() }.getOrElse {
                        onCameraError()
                        return@addListener
                    }
                    if (disposed.get()) {
                        runCatching { provider.unbindAll() }
                        return@addListener
                    }
                    val selector = resolveCameraSelector(provider)
                    if (selector == null) {
                        onCameraError()
                        return@addListener
                    }
                    boundProvider = provider
                    val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
                    runCatching {
                        provider.unbindAll()
                        provider.bindToLifecycle(lifecycleOwner, selector, preview, imageCapture)
                    }.onFailure {
                        onCameraError()
                    }
                },
                ContextCompat.getMainExecutor(ctx),
            )
            previewView
        },
    )
}

@Composable
private fun CaptureControlBar(capturing: Boolean, onCapture: () -> Unit) {
    val shutterDescription = stringResource(R.string.scanner_shutter_description)
    Row(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp, vertical = 20.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.scanner_mode_label), color = DOC_MUTED, fontSize = 13.sp)
        Box(
            modifier = Modifier
                .size(68.dp)
                .testTag(TestTags.SCANNER_SHUTTER_BUTTON)
                .semantics {
                    contentDescription = shutterDescription
                    role = Role.Button
                }
                .clip(CircleShape)
                .border(3.dp, DOC_INK, CircleShape)
                .clickable(enabled = !capturing, onClick = onCapture)
                .padding(5.dp)
                .clip(CircleShape)
                .background(if (capturing) DOC_MUTED else Color.White),
        )
        Text("1/1", color = DOC_MUTED, fontSize = 13.sp)
    }
}

@Composable
private fun ReviewControlBar(onRetake: () -> Unit, onSave: () -> Unit) {
    Column(
        modifier = Modifier.fillMaxWidth().background(DOC_PANEL).padding(horizontal = 20.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(stringResource(R.string.scanner_auto_file), color = DOC_MUTED, fontSize = 13.sp)
            Text(stringResource(R.string.scanner_default_folder), color = DOC_STEEL, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
        }
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            OutlinedButton(onClick = onRetake, modifier = Modifier.weight(1f).height(44.dp), shape = RoundedCornerShape(8.dp)) {
                Text(stringResource(R.string.retake), color = DOC_INK)
            }
            Button(
                onClick = onSave,
                modifier = Modifier.weight(1f).height(44.dp),
                shape = RoundedCornerShape(8.dp),
                colors = ButtonDefaults.buttonColors(containerColor = DOC_CTA, contentColor = Color(0xFFF3F7FA)),
            ) {
                Text(stringResource(R.string.save_to_tona))
            }
        }
    }
}

private fun capturePhoto(
    context: Context,
    imageCapture: ImageCapture,
    captureExecutor: Executor,
    hasPermission: Boolean,
    onBytes: (ByteArray) -> Unit,
    onError: () -> Unit,
) {
    if (!hasPermission) {
        onError()
        return
    }
    val mainExecutor = ContextCompat.getMainExecutor(context)
    val stream = ByteArrayOutputStream()
    val outputOptions = ImageCapture.OutputFileOptions.Builder(stream).build()
    imageCapture.takePicture(
        outputOptions,
        captureExecutor,
        object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                val bytes = stream.toByteArray()
                mainExecutor.execute {
                    if (bytes.size > 4) onBytes(bytes) else onError()
                }
            }

            override fun onError(exception: ImageCaptureException) {
                mainExecutor.execute { onError() }
            }
        },
    )
}
