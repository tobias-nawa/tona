// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import dev.tona.mobile.ui.theme.TonaTheme
import dev.tona.mobile.ui.theme.TunaBrandPalette

private data class PixelRect(val x: Float, val y: Float)

// Exact 20x10 Ocean-Blue Tuna pixel grid matching tona-mobile-prototype.html & design-guide.md.
private val TUNA_TOP_PIXELS = listOf(
    PixelRect(58f, 18f), PixelRect(64f, 18f),
    PixelRect(10f, 24f), PixelRect(52f, 24f), PixelRect(58f, 24f),
    PixelRect(16f, 30f), PixelRect(22f, 30f), PixelRect(40f, 30f), PixelRect(52f, 30f),
    PixelRect(58f, 30f), PixelRect(64f, 30f), PixelRect(70f, 30f), PixelRect(76f, 30f),
    PixelRect(22f, 36f), PixelRect(28f, 36f), PixelRect(40f, 36f), PixelRect(46f, 36f),
    PixelRect(52f, 36f), PixelRect(58f, 36f), PixelRect(64f, 36f), PixelRect(70f, 36f),
    PixelRect(76f, 36f), PixelRect(82f, 36f), PixelRect(88f, 36f), PixelRect(94f, 36f),
    PixelRect(28f, 42f), PixelRect(34f, 42f), PixelRect(40f, 42f), PixelRect(46f, 42f),
    PixelRect(52f, 42f), PixelRect(58f, 42f), PixelRect(64f, 42f), PixelRect(70f, 42f),
    PixelRect(76f, 42f), PixelRect(82f, 42f), PixelRect(88f, 42f), PixelRect(94f, 42f),
    PixelRect(100f, 42f),
)

private val TUNA_MID_PIXELS = listOf(
    PixelRect(64f, 24f), PixelRect(82f, 30f), PixelRect(106f, 42f),
    PixelRect(28f, 48f), PixelRect(34f, 48f), PixelRect(40f, 48f), PixelRect(46f, 48f),
    PixelRect(52f, 48f), PixelRect(58f, 48f), PixelRect(64f, 48f), PixelRect(70f, 48f),
    PixelRect(76f, 48f), PixelRect(82f, 48f), PixelRect(88f, 48f), PixelRect(94f, 48f),
    PixelRect(100f, 48f), PixelRect(112f, 48f),
    PixelRect(22f, 54f), PixelRect(28f, 54f), PixelRect(118f, 54f),
    PixelRect(16f, 60f), PixelRect(22f, 60f),
    PixelRect(10f, 66f), PixelRect(58f, 66f), PixelRect(64f, 66f),
    PixelRect(64f, 72f),
)

private val TUNA_FIN_PIXELS = listOf(
    PixelRect(40f, 54f), PixelRect(46f, 54f), PixelRect(52f, 54f), PixelRect(58f, 54f),
    PixelRect(46f, 60f), PixelRect(52f, 60f), PixelRect(58f, 60f),
)

private val TUNA_BELLY_PIXELS = listOf(
    PixelRect(64f, 54f), PixelRect(70f, 54f), PixelRect(76f, 54f), PixelRect(82f, 54f),
    PixelRect(88f, 54f), PixelRect(94f, 54f), PixelRect(100f, 54f), PixelRect(106f, 54f),
    PixelRect(112f, 54f),
    PixelRect(64f, 60f), PixelRect(70f, 60f), PixelRect(76f, 60f), PixelRect(82f, 60f),
    PixelRect(88f, 60f), PixelRect(94f, 60f), PixelRect(100f, 60f), PixelRect(106f, 60f),
    PixelRect(76f, 66f), PixelRect(82f, 66f), PixelRect(88f, 66f), PixelRect(94f, 66f),
)

private val TUNA_EYE_PIXELS = listOf(PixelRect(106f, 48f))

@Composable
fun TonaMark(
    modifier: Modifier = Modifier,
    height: Dp = 20.dp,
) {
    val colors = TonaTheme.colors
    val aspect = 116f / 62f
    Canvas(modifier = modifier.size(width = height * aspect, height = height)) {
        val sx = size.width / 116f
        val sy = size.height / 62f
        val pxW = 5f * sx
        val pxH = 5f * sy
        val radius = CornerRadius(1.2f * sx, 1.2f * sy)

        fun drawGroup(pixels: List<PixelRect>, fill: Color) {
            for (p in pixels) {
                drawRoundRect(
                    color = fill,
                    topLeft = Offset((p.x - 8f) * sx, (p.y - 16f) * sy),
                    size = Size(pxW, pxH),
                    cornerRadius = radius,
                )
            }
        }

        drawGroup(TUNA_TOP_PIXELS, TunaBrandPalette.Top)
        drawGroup(TUNA_MID_PIXELS, TunaBrandPalette.Mid)
        drawGroup(TUNA_FIN_PIXELS, TunaBrandPalette.Fin)
        drawGroup(TUNA_BELLY_PIXELS, colors.tunaBelly)
        drawGroup(TUNA_EYE_PIXELS, TunaBrandPalette.Eye)
    }
}

@Composable
fun TonaAppIconTile(
    modifier: Modifier = Modifier,
    tileSize: Dp = 56.dp,
) {
    val colors = TonaTheme.colors
    val shape = RoundedCornerShape(13.dp)
    val bgBrush = if (colors.isDark) {
        Brush.verticalGradient(listOf(Color(0xFF1C3356), Color(0xFF0E1C33)))
    } else {
        Brush.verticalGradient(listOf(Color(0xFFF8FCFF), Color(0xFFE3EFF8)))
    }
    val borderColor = if (colors.isDark) Color(0xFF2B4975) else Color(0xFFCDE0ED)
    Box(
        modifier = modifier
            .size(tileSize)
            .clip(shape)
            .background(bgBrush)
            .border(1.dp, borderColor, shape)
            .padding(horizontal = 6.dp),
        contentAlignment = Alignment.Center,
    ) {
        TonaMark(height = tileSize * 0.42f)
    }
}
