// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.R
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.put
import java.util.Locale

internal object TonaCanvasJsonMappers {
    fun parseWidget(obj: JsonObject, stringProvider: (Int) -> String = { "" }): CanvasWidget? {
        if (obj.isLocalScope() || obj.bool("local")) return null
        val id = obj.str("id").ifBlank { return null }
        val type = obj.str("type").lowercase(Locale.ROOT)
        val defaultTitle = resolveLocalizedString(R.string.default_widget_title, stringProvider, "Widget")
        val title = obj.str("title").ifBlank { defaultTitle }
        val content = obj["content"] as? JsonObject ?: JsonObject(emptyMap())
        if (content.isLocalScope() || content.bool("local")) return null
        val rev = obj.str("rev")
        return when (type) {
            "calculator", "calc" -> parseCalculatorWidget(id, title, content, rev)
            "chart" -> parseChartWidget(id, title, content)
            else -> parseKeyPointsWidget(id, title, content, stringProvider)
        }
    }

    fun encodeCalculatorUpdateBody(request: CalculatorUpdateRequest): String = buildJsonObject {
        put("title", request.title)
        put(
            "content",
            buildJsonObject {
                put("expression", request.expression)
                put("result", request.result)
                put(
                    "history",
                    buildJsonArray {
                        for (entry in request.history) {
                            add(
                                buildJsonObject {
                                    put("expression", entry.expr)
                                    put("result", entry.result)
                                    if (entry.note.isNotBlank()) put("note", entry.note)
                                },
                            )
                        }
                    },
                )
            },
        )
        put("rev", request.rev.toIntOrNull() ?: 0)
    }.toString()

    private fun parseCalculatorWidget(
        id: String,
        title: String,
        content: JsonObject,
        rev: String = "",
    ): CanvasWidget.Calculator {
        val history = (content["history"] as? JsonArray).orEmpty().mapNotNull { el ->
            val entry = el as? JsonObject ?: return@mapNotNull null
            val expr = entry.str("expression").ifBlank { entry.str("expr") }
            if (expr.isBlank()) return@mapNotNull null
            CalcHistoryEntry(expr = expr, result = entry.str("result"), note = entry.str("note"))
        }
        return CanvasWidget.Calculator(
            id = id,
            title = title,
            expression = content.str("expression").ifBlank { content.str("text") },
            history = history,
            rev = rev,
        )
    }

    private fun parseChartWidget(id: String, title: String, content: JsonObject): CanvasWidget.Chart {
        val chart = content["chart"] as? JsonObject ?: content
        val spec = chart["spec"] as? JsonObject ?: chart
        val kind = spec.str("kind")
            .ifBlank { spec.str("type") }
            .ifBlank { chart.str("kind") }
            .ifBlank { chart.str("type") }
            .lowercase(Locale.ROOT)
        val labels = extractChartLabels(chart, spec)
        val values = extractChartValues(chart, spec)
        val points = if (labels.isNotEmpty()) {
            labels.mapIndexed { idx, label ->
                val v = values.getOrElse(idx) { 0.0 }
                ChartPoint(label = label, value = v, display = formatNumber(v))
            }
        } else {
            values.mapIndexed { idx, v ->
                ChartPoint(label = "${idx + 1}", value = v, display = formatNumber(v))
            }
        }
        val maxVal = (points.maxOfOrNull { it.value } ?: 10.0) * 1.15
        val meta = spec.str("subtitle").ifBlank { spec.str("unit").ifBlank { spec.str("file") } }
        return CanvasWidget.Chart(
            id = id,
            title = title,
            meta = meta,
            isBar = kind != "line",
            points = points,
            maxValue = maxVal.coerceAtLeast(1.0),
        )
    }

    private fun extractChartLabels(chart: JsonObject, spec: JsonObject): List<String> {
        val arr = (chart["categories"] as? JsonArray)
            ?: (spec["categories"] as? JsonArray)
            ?: (chart["labels"] as? JsonArray)
            ?: (spec["labels"] as? JsonArray)
        return arr.orEmpty().map { it.primStr() }
    }

    private fun extractChartValues(chart: JsonObject, spec: JsonObject): List<Double> {
        val seriesArr = (chart["series"] as? JsonArray) ?: (spec["series"] as? JsonArray)
        if (seriesArr != null && seriesArr.isNotEmpty()) {
            return when (val first = seriesArr.first()) {
                is JsonObject -> (first["values"] as? JsonArray).orEmpty().map { it.primDouble() }
                is JsonArray -> first.map { it.primDouble() }
                is JsonPrimitive -> seriesArr.map { it.primDouble() }
            }
        }
        val flatValues = (chart["values"] as? JsonArray) ?: (spec["values"] as? JsonArray)
        return flatValues.orEmpty().map { it.primDouble() }
    }

    private fun parseKeyPointsWidget(
        id: String,
        title: String,
        content: JsonObject,
        stringProvider: (Int) -> String,
    ): CanvasWidget.KeyPoints {
        val pointsArr = content["points"] as? JsonArray
        val fromPoints = pointsArr.orEmpty().mapIndexedNotNull { idx, el -> parseKeyPointElement(idx, el, stringProvider) }
        val rows = fromPoints.ifEmpty {
            parseKeyPointsFromText(content.str("text").ifBlank { content.str("markdown") }, stringProvider)
        }
        return CanvasWidget.KeyPoints(id = id, title = title, meta = content.str("caption"), rows = rows)
    }

    private fun parseKeyPointElement(idx: Int, el: JsonElement, stringProvider: (Int) -> String): KeyPointRow? {
        if (el is JsonPrimitive) {
            val line = el.primStr().trim()
            return if (line.isEmpty()) null else splitKeyPointLine(idx, line, stringProvider)
        }
        val obj = el as? JsonObject ?: return null
        val explicitLabel = obj.str("label").trim()
        val explicitValue = obj.str("value").trim()
        if (explicitLabel.isNotEmpty() && explicitValue.isNotEmpty()) {
            return KeyPointRow(explicitLabel, explicitValue)
        }
        val text = obj.str("text").trim()
        if (text.isEmpty()) return null
        val timeSec = (obj["t"] as? JsonPrimitive)?.intOrNull
        if (timeSec != null) {
            return KeyPointRow(formatPointTimestamp(timeSec), text)
        }
        return splitKeyPointLine(idx, text, stringProvider)
    }

    private fun parseKeyPointsFromText(rawText: String, stringProvider: (Int) -> String): List<KeyPointRow> =
        rawText.lines()
            .map { it.trim().trimStart('-', '*').trim() }
            .filter { it.isNotEmpty() }
            .take(8)
            .mapIndexed { idx, line -> splitKeyPointLine(idx, line, stringProvider) }

    private fun splitKeyPointLine(idx: Int, line: String, stringProvider: (Int) -> String): KeyPointRow {
        val parts = line.split(':', limit = 2)
        return if (parts.size == 2 && parts[0].isNotBlank() && parts[1].isNotBlank()) {
            KeyPointRow(parts[0].trim(), parts[1].trim())
        } else {
            val label = formatLocalizedInt(R.string.key_point_item, idx + 1, stringProvider, "Item ${idx + 1}")
            KeyPointRow(label, line)
        }
    }

    private fun formatPointTimestamp(totalSeconds: Int): String {
        val clamped = totalSeconds.coerceAtLeast(0)
        val minutes = clamped / 60
        val seconds = clamped % 60
        return String.format(Locale.US, "%d:%02d", minutes, seconds)
    }

    private fun formatNumber(v: Double): String =
        if (v == v.toLong().toDouble()) v.toLong().toString() else String.format(Locale.US, "%.2f", v)
}
