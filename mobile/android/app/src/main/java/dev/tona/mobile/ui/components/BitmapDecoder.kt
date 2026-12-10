// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.components

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.compose.runtime.Composable
import androidx.compose.runtime.produceState
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Decodes JPEG/PNG payloads asynchronously on [Dispatchers.Default] using two-pass
 * `inJustDecodeBounds` + power-of-two `inSampleSize` so full-resolution camera or PDF images
 * are never decoded on the main thread or allocated at unbounded size.
 */
internal object BitmapDecoder {
    fun calculateInSampleSize(
        srcWidth: Int,
        srcHeight: Int,
        maxWidthPx: Int,
        maxHeightPx: Int,
    ): Int {
        if (srcWidth <= 0 || srcHeight <= 0 || maxWidthPx <= 0 || maxHeightPx <= 0) return 1
        var sample = 1
        while ((srcWidth / sample) > maxWidthPx || (srcHeight / sample) > maxHeightPx) {
            sample *= 2
        }
        return sample
    }

    suspend fun decodeSampled(
        bytes: ByteArray,
        maxWidthPx: Int,
        maxHeightPx: Int,
    ): Bitmap? = withContext(Dispatchers.Default) {
        if (bytes.isEmpty()) return@withContext null
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return@withContext null
        val opts = BitmapFactory.Options().apply {
            inSampleSize = calculateInSampleSize(bounds.outWidth, bounds.outHeight, maxWidthPx, maxHeightPx)
        }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)
    }
}

@Composable
internal fun rememberDecodedBitmap(
    bytes: ByteArray?,
    maxWidthPx: Int,
    maxHeightPx: Int,
): ImageBitmap? {
    val state = produceState<ImageBitmap?>(initialValue = null, bytes, maxWidthPx, maxHeightPx) {
        value = if (bytes == null || bytes.isEmpty()) {
            null
        } else {
            BitmapDecoder.decodeSampled(bytes, maxWidthPx, maxHeightPx)?.asImageBitmap()
        }
    }
    return state.value
}
