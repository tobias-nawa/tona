// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.scanner

import android.Manifest
import android.content.pm.PackageManager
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
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.google.zxing.BarcodeFormat
import com.google.zxing.BinaryBitmap
import com.google.zxing.DecodeHintType
import com.google.zxing.MultiFormatReader
import com.google.zxing.PlanarYUVLuminanceSource
import com.google.zxing.common.HybridBinarizer
import dev.tona.mobile.R
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

private val SCANNER_BG = Color(0xFF0C0F15)
private val SCANNER_PANEL = Color(0xFF141820)
private val SCANNER_PILL = Color(0xFF1D222C)
private val SCANNER_INK = Color(0xFFE5E8EE)
private val SCANNER_MUTED = Color(0xFFC4CBD6)
private val SCANNER_STEEL = Color(0xFF68AEE0)
private val SCANNER_CTA = Color(0xFF1D557A)

@Composable
fun QrScannerScreen(
    onCodeScanned: (String) -> Unit,
    onSimulateDemo: () -> Unit,
    onCancel: () -> Unit,
) {
    val hasPermission = rememberCameraPermission()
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
            if (hasPermission) {
                CameraXQrPreview(onDecoded = onCodeScanned)
            } else {
                Text(
                    text = stringResource(R.string.camera_permission_needed),
                    color = SCANNER_MUTED,
                    fontSize = 14.sp,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(24.dp),
                )
            }
            ScannerCornerFrame(modifier = Modifier.size(224.dp))
        }
        QrScannerFooter(onSimulateDemo = onSimulateDemo)
    }
}

@Composable
internal fun rememberCameraPermission(): Boolean {
    val context = LocalContext.current
    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        hasPermission = it
    }
    LaunchedEffect(Unit) {
        if (!hasPermission) launcher.launch(Manifest.permission.CAMERA)
    }
    return hasPermission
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
private fun CameraXQrPreview(onDecoded: (String) -> Unit) {
    val lifecycleOwner = LocalLifecycleOwner.current
    val executor = remember { Executors.newSingleThreadExecutor() }
    val delivered = remember { AtomicBoolean(false) }
    DisposableEffect(Unit) { onDispose { executor.shutdownNow() } }

    AndroidView(
        modifier = Modifier.fillMaxSize(),
        factory = { ctx ->
            val previewView = PreviewView(ctx)
            val future = ProcessCameraProvider.getInstance(ctx)
            future.addListener(
                {
                    val provider = future.get()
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
                        provider.bindToLifecycle(lifecycleOwner, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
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
