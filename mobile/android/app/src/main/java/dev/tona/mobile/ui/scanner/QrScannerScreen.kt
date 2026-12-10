// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.scanner

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.google.zxing.BarcodeFormat
import com.google.zxing.BinaryBitmap
import com.google.zxing.DecodeHintType
import com.google.zxing.MultiFormatReader
import com.google.zxing.PlanarYUVLuminanceSource
import com.google.zxing.common.HybridBinarizer
import dev.tona.mobile.R
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.theme.ForceDarkSystemBars
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

private val SCANNER_BG = Color(0xFF0C0F15)
private val SCANNER_PANEL = Color(0xFF141820)
private val SCANNER_PILL = Color(0xFF1D222C)
private val SCANNER_INK = Color(0xFFE5E8EE)
private val SCANNER_MUTED = Color(0xFFC4CBD6)
private val SCANNER_STEEL = Color(0xFF68AEE0)
private val SCANNER_CTA = Color(0xFF1D557A)

internal data class CameraPermissionState(
    val hasPermission: Boolean,
    val requestPermission: () -> Unit,
)

@Composable
fun QrScannerScreen(
    onCodeScanned: (String) -> Unit,
    onSimulateDemo: () -> Unit,
    onCancel: () -> Unit,
) {
    ForceDarkSystemBars()
    val context = LocalContext.current
    val permission = rememberCameraPermission()
    var cameraUnavailable by remember { mutableStateOf(false) }

    Column(
        modifier = Modifier.fillMaxSize().background(SCANNER_BG).statusBarsPadding().navigationBarsPadding(),
    ) {
        ScannerTopBar(pillText = stringResource(R.string.scan_qr_code), onCancel = onCancel)
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .padding(horizontal = 20.dp, vertical = 8.dp)
                .clip(RoundedCornerShape(16.dp))
                .background(SCANNER_PANEL),
            contentAlignment = Alignment.Center,
        ) {
            when {
                !permission.hasPermission -> CameraPermissionPrompt(
                    message = stringResource(R.string.camera_permission_needed),
                    onGrant = permission.requestPermission,
                    onOpenSettings = { openAppSettings(context) },
                )
                cameraUnavailable -> CameraErrorView(message = stringResource(R.string.camera_unavailable))
                else -> {
                    CameraXQrPreview(
                        onDecoded = onCodeScanned,
                        onCameraError = { cameraUnavailable = true },
                    )
                    ScannerCornerFrame(modifier = Modifier.size(224.dp))
                }
            }
        }
        QrScannerFooter(onSimulateDemo = onSimulateDemo)
    }
}

@Composable
internal fun rememberCameraPermission(): CameraPermissionState {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        hasPermission = it
    }
    DisposableEffect(lifecycleOwner, context) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                hasPermission = ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                    PackageManager.PERMISSION_GRANTED
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
    LaunchedEffect(Unit) {
        if (!hasPermission) launcher.launch(Manifest.permission.CAMERA)
    }
    return CameraPermissionState(
        hasPermission = hasPermission,
        requestPermission = { launcher.launch(Manifest.permission.CAMERA) },
    )
}

internal fun openAppSettings(context: Context) {
    runCatching {
        val intent = Intent(
            Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
            Uri.fromParts("package", context.packageName, null),
        ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        context.startActivity(intent)
    }
}

internal fun resolveCameraSelector(provider: ProcessCameraProvider): CameraSelector? = when {
    runCatching { provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA) }.getOrDefault(false) ->
        CameraSelector.DEFAULT_BACK_CAMERA
    runCatching { provider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA) }.getOrDefault(false) ->
        CameraSelector.DEFAULT_FRONT_CAMERA
    else -> null
}

@Composable
internal fun CameraPermissionPrompt(
    message: String,
    onGrant: () -> Unit,
    onOpenSettings: () -> Unit,
) {
    Column(
        modifier = Modifier.padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(
            text = message,
            color = SCANNER_MUTED,
            fontSize = 14.sp,
            textAlign = TextAlign.Center,
        )
        Button(
            onClick = onGrant,
            modifier = Modifier.testTag(TestTags.SCANNER_GRANT_PERMISSION),
            shape = RoundedCornerShape(8.dp),
            colors = ButtonDefaults.buttonColors(containerColor = SCANNER_CTA, contentColor = Color(0xFFF3F7FA)),
        ) {
            Text(stringResource(R.string.grant_camera_permission))
        }
        OutlinedButton(
            onClick = onOpenSettings,
            modifier = Modifier.testTag(TestTags.SCANNER_OPEN_SETTINGS),
            shape = RoundedCornerShape(8.dp),
        ) {
            Text(stringResource(R.string.open_app_settings), color = SCANNER_INK)
        }
    }
}

@Composable
internal fun CameraErrorView(message: String) {
    Text(
        text = message,
        color = SCANNER_MUTED,
        fontSize = 14.sp,
        textAlign = TextAlign.Center,
        modifier = Modifier.padding(24.dp),
    )
}

@Composable
internal fun ScannerTopBar(pillText: String, onCancel: () -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = pillText,
            color = SCANNER_INK,
            fontSize = 12.5.sp,
            fontWeight = FontWeight.Medium,
            modifier = Modifier.clip(RoundedCornerShape(999.dp)).background(SCANNER_PILL).padding(horizontal = 12.dp, vertical = 6.dp),
        )
        TextButton(onClick = onCancel, modifier = Modifier.clip(RoundedCornerShape(8.dp)).background(SCANNER_PILL)) {
            Text(stringResource(R.string.cancel), color = SCANNER_INK)
        }
    }
}

@Composable
private fun QrScannerFooter(onSimulateDemo: () -> Unit) {
    Column(
        modifier = Modifier.fillMaxWidth().background(SCANNER_PANEL).padding(horizontal = 20.dp, vertical = 16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(stringResource(R.string.qr_hint), color = SCANNER_MUTED, fontSize = 13.sp, textAlign = TextAlign.Center)
        Button(
            onClick = onSimulateDemo,
            modifier = Modifier.fillMaxWidth().height(44.dp),
            shape = RoundedCornerShape(8.dp),
            colors = ButtonDefaults.buttonColors(containerColor = SCANNER_CTA, contentColor = Color(0xFFF3F7FA)),
        ) {
            Text(stringResource(R.string.try_offline_demo))
        }
    }
}

@Composable
private fun CameraXQrPreview(
    onDecoded: (String) -> Unit,
    onCameraError: () -> Unit,
) {
    val lifecycleOwner = LocalLifecycleOwner.current
    val executor = remember { Executors.newSingleThreadExecutor() }
    val delivered = remember { AtomicBoolean(false) }
    val disposed = remember { AtomicBoolean(false) }
    var boundProvider by remember { mutableStateOf<ProcessCameraProvider?>(null) }

    DisposableEffect(Unit) {
        onDispose {
            disposed.set(true)
            runCatching { boundProvider?.unbindAll() }
            boundProvider = null
            executor.shutdownNow()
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
                    val analysis = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()
                        .also {
                            it.setAnalyzer(
                                executor,
                                ZxingQrAnalyzer { raw ->
                                    if (delivered.compareAndSet(false, true)) {
                                        ContextCompat.getMainExecutor(ctx).execute { onDecoded(raw) }
                                    }
                                },
                            )
                        }
                    runCatching {
                        provider.unbindAll()
                        provider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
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
internal fun ScannerCornerFrame(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val stroke = 3.dp.toPx()
        val len = 24.dp.toPx()
        val w = size.width
        val h = size.height
        fun corner(ax: Float, ay: Float, bx: Float, by: Float, cx: Float, cy: Float) {
            drawLine(SCANNER_STEEL, Offset(ax, ay), Offset(bx, by), stroke, StrokeCap.Round)
            drawLine(SCANNER_STEEL, Offset(ax, ay), Offset(cx, cy), stroke, StrokeCap.Round)
        }
        corner(0f, 0f, len, 0f, 0f, len)
        corner(w, 0f, w - len, 0f, w, len)
        corner(0f, h, len, h, 0f, h - len)
        corner(w, h, w - len, h, w, h - len)
    }
}

private class ZxingQrAnalyzer(private val onQrDecoded: (String) -> Unit) : ImageAnalysis.Analyzer {
    private val reader = MultiFormatReader().apply {
        setHints(mapOf(DecodeHintType.POSSIBLE_FORMATS to listOf(BarcodeFormat.QR_CODE)))
    }

    override fun analyze(image: ImageProxy) {
        try {
            val plane = image.planes.firstOrNull() ?: return
            val data = ByteArray(plane.buffer.remaining()).also { plane.buffer.get(it) }
            val source = PlanarYUVLuminanceSource(data, plane.rowStride, image.height, 0, 0, image.width, image.height, false)
            val result = reader.decodeWithState(BinaryBitmap(HybridBinarizer(source)))
            if (result.text.isNotBlank()) onQrDecoded(result.text)
        } catch (_: Exception) {
            // Frame had no readable QR code; ignore and continue scanning.
        } finally {
            reader.reset()
            image.close()
        }
    }
}
