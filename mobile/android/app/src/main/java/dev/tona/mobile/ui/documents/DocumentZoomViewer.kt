// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.documents

import android.graphics.BitmapFactory
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectTransformGestures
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
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.ui.theme.TonaTheme
import kotlin.math.roundToInt

@Composable
fun DocumentZoomViewer(
    doc: DocumentItem,
    previewBytes: ByteArray?,
    onClose: () -> Unit,
) {
    val colors = TonaTheme.colors
    var scale by remember { mutableFloatStateOf(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }

    Column(
        modifier = Modifier.fillMaxSize().background(colors.shell).statusBarsPadding().navigationBarsPadding(),
    ) {
        ZoomToolbar(
            scale = scale,
            onClose = onClose,
            onZoomOut = { scale = (scale - 0.25f).coerceAtLeast(0.75f) },
            onZoomIn = { scale = (scale + 0.25f).coerceAtMost(3f) },
        )
        HorizontalDivider(color = colors.lineSubtle)
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .pointerInput(Unit) {
                    detectTransformGestures { _, pan, zoom, _ ->
                        scale = (scale * zoom).coerceIn(0.75f, 3.5f)
                        offset = if (scale > 1f) offset + pan else Offset.Zero
                    }
                }
                .padding(20.dp),
            contentAlignment = Alignment.TopCenter,
        ) {
            val bmp = remember(previewBytes) { previewBytes?.let { BitmapFactory.decodeByteArray(it, 0, it.size) } }
            Box(
                modifier = Modifier.graphicsLayer(scaleX = scale, scaleY = scale, translationX = offset.x, translationY = offset.y),
            ) {
                if (bmp != null) {
                    Image(
                        bitmap = bmp.asImageBitmap(),
                        contentDescription = doc.title,
                        contentScale = ContentScale.Fit,
                        modifier = Modifier.widthIn(max = 360.dp).clip(RoundedCornerShape(8.dp)),
                    )
                } else {
                    PaperDocumentSheet(doc)
                }
            }
        }
    }
}

@Composable
private fun ZoomToolbar(
    scale: Float,
    onClose: () -> Unit,
    onZoomOut: () -> Unit,
    onZoomIn: () -> Unit,
) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier.fillMaxWidth().height(52.dp).background(colors.sheet).padding(horizontal = 12.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        TextButton(onClick = onClose) {
            Text(stringResource(R.string.done), color = colors.accent, fontWeight = FontWeight.SemiBold)
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = onZoomOut, shape = RoundedCornerShape(8.dp)) { Text("-", color = colors.ink) }
            Text("${(scale * 100).roundToInt()}%", color = colors.inkSoft, fontFamily = FontFamily.Monospace, fontSize = 13.sp)
            OutlinedButton(onClick = onZoomIn, shape = RoundedCornerShape(8.dp)) { Text("+", color = colors.ink) }
        }
    }
}

@Composable
private fun PaperDocumentSheet(doc: DocumentItem) {
    Column(
        modifier = Modifier
            .widthIn(max = 340.dp)
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(Color.White)
            .border(1.dp, Color(0xFFD5DCE6), RoundedCornerShape(8.dp))
            .padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text(doc.title, color = Color(0xFF102A43), fontSize = 15.sp, fontWeight = FontWeight.Bold)
        Text("${doc.filename} · ${doc.date}", color = Color(0xFF505D6D), fontSize = 11.5.sp, fontFamily = FontFamily.Monospace)
        HorizontalDivider(color = Color(0xFFD5DCE6))
        Text(doc.summary, color = Color(0xFF1B2431), fontSize = 13.sp, lineHeight = 20.sp)
        doc.lineItems.forEach { item ->
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(item.label, color = Color(0xFF1B2431), fontSize = 12.5.sp)
                Text(item.amount, color = Color(0xFF0F1722), fontSize = 12.5.sp, fontFamily = FontFamily.Monospace, fontWeight = FontWeight.SemiBold)
            }
        }
        Spacer(Modifier.height(6.dp))
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(stringResource(R.string.doc_total), color = Color(0xFF0F1722), fontSize = 14.sp, fontWeight = FontWeight.Bold)
            Text(doc.amount, color = Color(0xFF0F1722), fontSize = 14.sp, fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold)
        }
    }
}
