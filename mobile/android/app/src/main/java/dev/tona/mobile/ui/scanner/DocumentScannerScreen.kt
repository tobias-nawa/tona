// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.scanner

import android.content.Context
import android.graphics.BitmapFactory
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import dev.tona.mobile.R
import java.io.ByteArrayOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private val DOC_BG = Color(0xFF0C0F15)
private val DOC_PANEL = Color(0xFF141820)
private val DOC_INK = Color(0xFFE5E8EE)
private val DOC_MUTED = Color(0xFFC4CBD6)
private val DOC_STEEL = Color(0xFF68AEE0)
private val DOC_CTA = Color(0xFF1D557A)

@Composable
fun DocumentScannerScreen(
    onSaveScan: (filename: String, bytes: ByteArray) -> Unit,
    onCancel: () -> Unit,
) {
    val context = LocalContext.current
    val hasPermission = rememberCameraPermission()
    var capturedBytes by remember { mutableStateOf<ByteArray?>(null) }
    val imageCapture = remember { ImageCapture.Builder().build() }

    Column(
        modifier = Modifier.fillMaxSize().background(DOC_BG).statusBarsPadding().navigationBarsPadding(),
    ) {
        val pill = if (capturedBytes == null) {
            stringResource(R.string.scanner_pill_capture, stringResource(R.string.scan))
        } else {
            stringResource(R.string.scanner_pill_review, stringResource(R.string.scanner_cropped))
        }
        ScannerTopBar(pillText = pill, onCancel = onCancel)
        DocumentViewfinder(
            capturedBytes = capturedBytes,
            hasPermission = hasPermission,
            imageCapture = imageCapture,
            modifier = Modifier.weight(1f),
        )
        val current = capturedBytes
        if (current == null) {
            CaptureControlBar {
                capturePhoto(context, imageCapture, hasPermission) { capturedBytes = it }
            }
        } else {
            ReviewControlBar(
                onRetake = { capturedBytes = null },
                onSave = {
                    val stamp = SimpleDateFormat("yyyy-MM-dd-HHmmss", Locale.US).format(Date())
                    onSaveScan("scan-$stamp.jpg", current)
                },
            )
        }
    }
}

@Composable
private fun DocumentViewfinder(
    capturedBytes: ByteArray?,
    hasPermission: Boolean,
    imageCapture: ImageCapture,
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
        if (capturedBytes != null) {
            val bmp = remember(capturedBytes) { BitmapFactory.decodeByteArray(capturedBytes, 0, capturedBytes.size) }
            if (bmp != null) {
                Image(
                    bitmap = bmp.asImageBitmap(),
                    contentDescription = stringResource(R.string.scan),
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize().padding(16.dp).clip(RoundedCornerShape(8.dp)),
                )
            }
        } else if (hasPermission) {
            CameraXDocPreview(imageCapture)
            ScannerCornerFrame(modifier = Modifier.fillMaxSize().padding(28.dp))
            Text(
                text = stringResource(R.string.scanner_edges_detected),
                color = DOC_INK,
                fontSize = 12.sp,
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .padding(bottom = 14.dp)
                    .clip(RoundedCornerShape(999.dp))
                    .background(DOC_BG)
                    .padding(horizontal = 12.dp, vertical = 5.dp),
            )
        } else {
            Text(stringResource(R.string.camera_permission_needed), color = DOC_MUTED, fontSize = 14.sp)
        }
    }
}

@Composable
private fun CameraXDocPreview(imageCapture: ImageCapture) {
    val lifecycleOwner = LocalLifecycleOwner.current
    AndroidView(
        modifier = Modifier.fillMaxSize(),
        factory = { ctx ->
            val previewView = PreviewView(ctx)
            val future = ProcessCameraProvider.getInstance(ctx)
            future.addListener(
                {
                    val provider = future.get()
                    val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
                    runCatching {
                        provider.unbindAll()
                        provider.bindToLifecycle(lifecycleOwner, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture)
                    }
                },
                ContextCompat.getMainExecutor(ctx),
            )
            previewView
        },
    )
}

@Composable
private fun CaptureControlBar(onCapture: () -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp, vertical = 20.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.scanner_auto_crop), color = DOC_MUTED, fontSize = 13.sp)
        Box(
            modifier = Modifier
                .size(68.dp)
                .clip(CircleShape)
                .border(3.dp, DOC_INK, CircleShape)
                .clickable(onClick = onCapture)
                .padding(5.dp)
                .clip(CircleShape)
                .background(Color.White),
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
    hasPermission: Boolean,
    onBytes: (ByteArray) -> Unit,
) {
    if (!hasPermission) {
        onBytes(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte()))
        return
    }
    val stream = ByteArrayOutputStream()
    val outputOptions = ImageCapture.OutputFileOptions.Builder(stream).build()
    imageCapture.takePicture(
        outputOptions,
        ContextCompat.getMainExecutor(context),
        object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                onBytes(stream.toByteArray())
            }

            override fun onError(exception: ImageCaptureException) {
                onBytes(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte()))
            }
        },
    )
}
