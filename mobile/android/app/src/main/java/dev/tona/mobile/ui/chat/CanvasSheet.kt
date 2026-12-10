// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.chat

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.CalcHistoryEntry
import dev.tona.mobile.data.CanvasWidget
import dev.tona.mobile.data.FormulaEvaluator
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.theme.TonaColors
import dev.tona.mobile.ui.theme.TonaTheme
import kotlin.math.max
import kotlin.math.min

@Composable
fun CanvasPaneContent(
    widgets: List<CanvasWidget>,
    onUpdateCalculator: (widgetId: String, expression: String, recordHistory: Boolean) -> Unit,
    onClose: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    Column(modifier = modifier.fillMaxSize().testTag(TestTags.CANVAS_PANE).background(colors.shell)) {
        CanvasHeader(count = widgets.size, onClose = onClose)
        if (widgets.isEmpty()) {
            Box(
                modifier = Modifier.weight(1f).fillMaxWidth().padding(24.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = stringResource(R.string.canvas_empty),
                    color = colors.muted,
                    fontSize = 13.5.sp,
                    textAlign = TextAlign.Center,
                )
            }
        } else {
            LazyColumn(
                modifier = Modifier.weight(1f),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                items(widgets, key = { it.id }) { widget ->
                    when (widget) {
                        is CanvasWidget.Chart -> ChartWidgetCard(widget)
                        is CanvasWidget.KeyPoints -> KeyPointsWidgetCard(widget)
                        is CanvasWidget.Calculator -> CalculatorWidgetCard(widget, onUpdateCalculator)
                    }
                }
            }
        }
    }
}

@Composable
private fun CanvasHeader(count: Int, onClose: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.canvas_title), color = colors.ink, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
            val countLabel = if (count == 1) stringResource(R.string.widget_singular) else stringResource(R.string.widget_plural, count)
            Text(countLabel, color = colors.muted, fontSize = 12.5.sp)
        }
        IconButton(onClick = onClose, modifier = Modifier.testTag(TestTags.CANVAS_CLOSE_BUTTON)) {
            Icon(Icons.Outlined.Close, stringResource(R.string.close), tint = colors.inkSoft, modifier = Modifier.size(20.dp))
        }
    }
}

@Composable
private fun ChartWidgetCard(widget: CanvasWidget.Chart) {
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(colors.sheet).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(widget.title, color = colors.ink, fontSize = 14.5.sp, fontWeight = FontWeight.SemiBold)
            if (widget.meta.isNotBlank()) {
                Text(widget.meta, color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
            }
        }
        if (widget.points.isNotEmpty()) {
            Canvas(modifier = Modifier.fillMaxWidth().height(112.dp)) {
                drawChartSeries(widget, colors)
            }
            Row(modifier = Modifier.fillMaxWidth()) {
                widget.points.forEach { pt ->
                    Column(modifier = Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(pt.display, color = colors.inkSoft, fontSize = 11.sp, fontFamily = FontFamily.Monospace)
                        Text(pt.label, color = colors.muted, fontSize = 11.5.sp)
                    }
                }
            }
        }
    }
}

private fun DrawScope.drawChartSeries(widget: CanvasWidget.Chart, colors: TonaColors) {
    val padTop = 10.dp.toPx()
    val padBot = 8.dp.toPx()
    val innerH = (size.height - padTop - padBot).coerceAtLeast(1f)
    val maxV = max(widget.maxValue, widget.points.maxOf { it.value }).coerceAtLeast(1.0)
    drawLine(colors.line, Offset(0f, padTop), Offset(size.width, padTop), 1.dp.toPx())
    drawLine(colors.line, Offset(0f, padTop + innerH * 0.5f), Offset(size.width, padTop + innerH * 0.5f), 1.dp.toPx())
    drawLine(colors.lineStrong, Offset(0f, size.height - padBot), Offset(size.width, size.height - padBot), 1.dp.toPx())
    if (widget.isBar) {
        drawBars(widget, colors, padBot, innerH, maxV)
    } else {
        drawLinePlot(widget, colors, padBot, innerH, maxV)
    }
}

private fun DrawScope.drawBars(
    widget: CanvasWidget.Chart,
    colors: TonaColors,
    padBot: Float,
    innerH: Float,
    maxV: Double,
) {
    val slot = size.width / widget.points.size
    val bw = min(48.dp.toPx(), slot * 0.5f)
    widget.points.forEachIndexed { idx, pt ->
        val bh = max(6.dp.toPx(), ((pt.value / maxV) * innerH).toFloat())
        val x = idx * slot + (slot - bw) / 2f
        val y = size.height - padBot - bh
        val fill = if (idx == widget.points.lastIndex) colors.chart0 else colors.chart1
        drawRoundRect(fill, Offset(x, y), Size(bw, bh), CornerRadius(4.dp.toPx(), 4.dp.toPx()))
    }
}

private fun DrawScope.drawLinePlot(
    widget: CanvasWidget.Chart,
    colors: TonaColors,
    padBot: Float,
    innerH: Float,
    maxV: Double,
) {
    val sidePad = 14.dp.toPx()
    val step = (size.width - sidePad * 2) / max(1, widget.points.size - 1)
    val coords = widget.points.mapIndexed { idx, pt ->
        Offset(sidePad + idx * step, size.height - padBot - ((pt.value / maxV) * innerH).toFloat())
    }
    val linePath = Path().apply {
        coords.forEachIndexed { i, o -> if (i == 0) moveTo(o.x, o.y) else lineTo(o.x, o.y) }
    }
    val areaPath = Path().apply {
        addPath(linePath)
        lineTo(coords.last().x, size.height - padBot)
        lineTo(coords.first().x, size.height - padBot)
        close()
    }
    drawPath(areaPath, color = colors.chart0.copy(alpha = 0.12f))
    drawPath(linePath, colors.chart0, style = Stroke(2.2.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round))
    coords.forEach { o ->
        drawCircle(colors.sheet, radius = 4.dp.toPx(), center = o)
        drawCircle(colors.chart0, radius = 4.dp.toPx(), center = o, style = Stroke(2.dp.toPx()))
    }
}

@Composable
private fun KeyPointsWidgetCard(widget: CanvasWidget.KeyPoints) {
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(colors.sheet).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(widget.title, color = colors.ink, fontSize = 14.5.sp, fontWeight = FontWeight.SemiBold)
            if (widget.meta.isNotBlank()) {
                Text(widget.meta, color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
            }
        }
        widget.rows.forEachIndexed { idx, row ->
            Row(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(row.label, color = colors.muted, fontSize = 13.5.sp)
                Text(row.value, color = colors.ink, fontSize = 13.5.sp, fontWeight = FontWeight.Medium)
            }
            if (idx < widget.rows.lastIndex) HorizontalDivider(color = colors.lineSubtle)
        }
    }
}

@Composable
private fun CalculatorWidgetCard(
    widget: CanvasWidget.Calculator,
    onUpdate: (String, String, Boolean) -> Unit,
) {
    val colors = TonaTheme.colors
    val context = LocalContext.current
    val result = FormulaEvaluator.evaluate(widget.expression) ?: "-"

    Column(
        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(colors.sheet).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(widget.title, color = colors.ink, fontSize = 14.5.sp, fontWeight = FontWeight.SemiBold)
            TextButton(
                onClick = { copyToClipboard(context, result) },
                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
            ) {
                Text(stringResource(R.string.copy), color = colors.inkSoft, fontSize = 12.sp)
            }
        }
        CalculatorInputField(widget, onUpdate)
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("=", color = colors.neutralCue, fontFamily = FontFamily.Monospace, fontSize = 18.sp)
            Text(result, color = colors.ink, fontFamily = FontFamily.Monospace, fontSize = 20.sp, fontWeight = FontWeight.SemiBold)
        }
        if (widget.history.isNotEmpty()) {
            HorizontalDivider(color = colors.lineSubtle)
            CalculatorHistoryList(widget.history) { expr -> onUpdate(widget.id, expr, false) }
        }
        Spacer(Modifier.height(2.dp))
    }
}

@Composable
private fun CalculatorInputField(
    widget: CanvasWidget.Calculator,
    onUpdate: (String, String, Boolean) -> Unit,
) {
    val colors = TonaTheme.colors
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(42.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(colors.surface)
            .padding(horizontal = 12.dp),
        contentAlignment = Alignment.CenterStart,
    ) {
        if (widget.expression.isEmpty()) {
            Text(stringResource(R.string.calc_placeholder), color = colors.faint, fontFamily = FontFamily.Monospace, fontSize = 15.sp)
        }
        BasicTextField(
            value = widget.expression,
            onValueChange = { onUpdate(widget.id, it, false) },
            singleLine = true,
            textStyle = TextStyle(color = colors.ink, fontFamily = FontFamily.Monospace, fontSize = 15.sp),
            cursorBrush = SolidColor(colors.accent),
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
            keyboardActions = KeyboardActions(onDone = { onUpdate(widget.id, widget.expression, true) }),
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

@Composable
private fun CalculatorHistoryList(
    history: List<CalcHistoryEntry>,
    onPick: (String) -> Unit,
) {
    val colors = TonaTheme.colors
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        history.forEach { entry ->
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(4.dp))
                    .clickable { onPick(entry.expr) }
                    .padding(horizontal = 6.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(entry.expr, color = colors.muted, fontFamily = FontFamily.Monospace, fontSize = 12.5.sp)
                Text("= ${entry.result}", color = colors.inkSoft, fontFamily = FontFamily.Monospace, fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold)
            }
        }
    }
}

private fun copyToClipboard(context: Context, text: String) {
    val mgr = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
    mgr.setPrimaryClip(ClipData.newPlainText("tona", text))
}
