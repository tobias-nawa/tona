// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.R
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.FractionalIndex
import dev.tona.mobile.sync.SyncWireMappers
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.ZoneId
import java.util.Locale

internal object TonaJsonMappers {
    val json = Json {
        ignoreUnknownKeys = true
        isLenient = true
    }

    fun parseObject(body: String): JsonObject =
        runCatching { json.parseToJsonElement(body).jsonObject }.getOrDefault(JsonObject(emptyMap()))

    fun parseModels(root: JsonObject): List<ModelOption> {
        val list = root["models"] as? JsonArray ?: return emptyList()
        return list.mapNotNull { el ->
            val obj = el as? JsonObject ?: return@mapNotNull null
            val id = obj.str("id").ifBlank { return@mapNotNull null }
            val name = obj.str("name").ifBlank { id }
            val state = obj.str("state")
            ModelOption(id = id, name = name, loaded = state == "loaded")
        }
    }

    fun parseChatList(root: JsonObject, stringProvider: (Int) -> String = { "" }): List<ChatThread> {
        val arr = root["chats"] as? JsonArray ?: return emptyList()
        return arr.mapNotNull { el ->
            val obj = el as? JsonObject ?: return@mapNotNull null
            if (obj.bool("deleted") || obj.isLocalScope() || isAllLocalChat(obj)) return@mapNotNull null
            parseChatObject(obj, stringProvider)
        }
    }

    internal fun parseChatObject(obj: JsonObject, stringProvider: (Int) -> String = { "" }): ChatThread? {
        val id = obj.str("id").ifBlank { return null }
        val rawUpdated = obj.str("updated_at").ifBlank { obj.str("updated") }
        val untitled = resolveLocalizedString(R.string.untitled_chat, stringProvider, "Untitled chat")
        return ChatThread(
            id = id,
            title = LocalScopeFilters.safeChatTitle(obj, obj.str("title")).ifBlank { untitled },
            group = classifyChatGroup(rawUpdated),
            updated = formatShortTime(rawUpdated),
            messages = emptyList(),
            widgets = emptyList(),
            messagesLoaded = false,
            updatedAt = rawUpdated,
        )
    }

    fun parseChatDetail(root: JsonObject, stringProvider: (Int) -> String = { "" }): ChatThread {
        val id = root.str("id")
        val untitled = resolveLocalizedString(R.string.untitled_chat, stringProvider, "Untitled chat")
        val title = LocalScopeFilters.safeChatTitle(root, root.str("title")).ifBlank { untitled }
        val rawUpdated = root.str("updated").ifBlank { root.str("updated_at") }
        // Mirrors Go filterChatForPairedDevice: a compact summary after local content may carry it.
        var seenLocal = false
        val msgs = (root["messages"] as? JsonArray).orEmpty().mapIndexedNotNull { idx, el ->
            val obj = el as? JsonObject ?: return@mapIndexedNotNull null
            if (obj.isLocalScope()) {
                seenLocal = true
                return@mapIndexedNotNull null
            }
            if (hasLocalAttachment(obj)) seenLocal = true
            val role = obj.str("role").ifBlank { "assistant" }
            if (seenLocal && role.equals("compact", ignoreCase = true)) return@mapIndexedNotNull null
            val content = obj.str("content")
            val cites = (obj["citations"] as? JsonArray).orEmpty().mapNotNull { cEl ->
                val c = cEl as? JsonObject ?: return@mapNotNull null
                if (c.isLocalScope()) return@mapNotNull null
                val ref = c.str("ref").ifBlank { c.str("id") }
                val label = c.str("title").ifBlank { c.str("label").ifBlank { ref } }
                val kind = c.str("kind").ifBlank { "document" }
                if (ref.isBlank()) null else MessageSource(docId = ref, label = label, kind = kind)
            }
            ChatMessage(
                id = "$id-$idx",
                role = role,
                text = content,
                paragraphs = if (role == "assistant") textToParagraphs(content) else emptyList(),
                sources = cites,
            )
        }
        return ChatThread(
            id = id,
            title = title,
            group = classifyChatGroup(rawUpdated),
            updated = formatShortTime(rawUpdated),
            messages = msgs,
            widgets = emptyList(),
            messagesLoaded = true,
            updatedAt = rawUpdated,
        )
    }

    fun parseCanvasWidgets(root: JsonObject, stringProvider: (Int) -> String = { "" }): List<CanvasWidget> {
        val arr = root["widgets"] as? JsonArray ?: return emptyList()
        return arr.mapNotNull { el -> parseWidget(el as? JsonObject ?: return@mapNotNull null, stringProvider) }
    }

    internal fun parseWidget(obj: JsonObject, stringProvider: (Int) -> String = { "" }): CanvasWidget? {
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

    fun parseTodos(root: JsonObject): List<TodoItem> {
        val arr = root["todos"] as? JsonArray ?: return emptyList()
        return arr.mapNotNull { el ->
            val obj = el as? JsonObject ?: return@mapNotNull null
            if (obj.isLocalScope()) return@mapNotNull null
            val id = obj.str("id").ifBlank { return@mapNotNull null }
            val steps = (obj["subtasks"] as? JsonArray).orEmpty().mapNotNull { st ->
                val so = st as? JsonObject ?: return@mapNotNull null
                TodoStep(text = so.str("title").ifBlank { so.str("text") }, done = so.bool("done"))
            }
            val bucket = obj.str("due_bucket").ifBlank { "today" }
            val due = if (bucket == "none") "" else obj.str("due_date").ifBlank { obj.str("due_label") }
            val deletedPrim = obj["deleted_at"] as? JsonPrimitive
            val deletedAt = SyncWireMappers.parseTimestampMs(deletedPrim?.contentOrNull, deletedPrim?.longOrNull)
            TodoItem(
                id = id,
                title = obj.str("title"),
                done = obj.bool("done") || obj.str("status") == "done",
                bucket = bucket,
                due = due,
                listName = obj.str("list_name").ifBlank { "General" },
                sourceType = obj.str("source_kind").ifBlank { null },
                sourceId = obj.str("source_ref").ifBlank { null },
                sourceLabel = obj.str("source_label").ifBlank { null },
                steps = steps,
                sortKey = obj.str("sort_key").takeIf(FractionalIndex::isValidKey) ?: "V",
                fieldClocks = SyncWireMappers.parseFieldClocks(obj["field_clocks"] as? JsonObject),
                deletedAt = deletedAt,
                syncRev = obj.long("sync_rev", 0L),
            )
        }
    }

    fun parseDocuments(root: JsonObject): List<DocumentItem> {
        val arr = root["documents"] as? JsonArray ?: return emptyList()
        return arr.mapNotNull { el ->
            val obj = el as? JsonObject ?: return@mapNotNull null
            if (obj.bool("deleted") || obj.isLocalScope()) return@mapNotNull null
            parseDocumentObject(obj)
        }
    }

    internal fun parseDocumentObject(obj: JsonObject): DocumentItem? {
        if (obj.bool("deleted") || obj.isLocalScope()) return null
        val id = obj.str("id").ifBlank { return null }
        val filename = obj.str("orig_name").ifBlank { obj.str("filename") }
        val currency = obj.str("currency")
        val amount = obj.str("amount")
        val pages = obj.int("page_count", obj.int("pages", 1))
        val formattedAmount = if (amount.isNotBlank() && currency.isNotBlank()) "$currency $amount" else amount
        return DocumentItem(
            id = id,
            title = obj.str("title").ifBlank { filename },
            filename = filename,
            folder = obj.str("folder").ifBlank { "Inbox" },
            date = obj.str("doc_date").ifBlank { obj.str("updated_at").ifBlank { obj.str("created_at") } },
            amount = formattedAmount.ifBlank { "$pages pp" },
            pages = pages,
            summary = obj.str("summary"),
            lineItems = parseDocumentLineItems(obj, currency),
        )
    }

    private fun parseDocumentLineItems(obj: JsonObject, docCurrency: String): List<DocumentLineItem> {
        val fromLines = parseLineItemArray(obj["line_items"] as? JsonArray, docCurrency)
        if (fromLines.isNotEmpty()) return fromLines
        return when (val fieldsEl = obj["fields"]) {
            is JsonArray -> parseFieldArray(fieldsEl)
            is JsonObject -> fieldsEl.map { (k, v) -> DocumentLineItem(label = k, amount = v.primStr()) }
            else -> emptyList()
        }
    }

    private fun parseLineItemArray(arr: JsonArray?, docCurrency: String): List<DocumentLineItem> =
        arr.orEmpty().mapNotNull { el ->
            val item = el as? JsonObject ?: return@mapNotNull null
            val label = item.str("service").ifBlank { item.str("label").ifBlank { item.str("name") } }
            if (label.isBlank()) return@mapNotNull null
            val display = item.str("display_amount").ifBlank {
                formatLineAmount(item["amount"] as? JsonPrimitive, item.str("currency").ifBlank { docCurrency })
            }
            DocumentLineItem(label = label, amount = display)
        }

    private fun formatLineAmount(amountPrim: JsonPrimitive?, currency: String): String {
        val numeric = amountPrim?.doubleOrNull
        if (numeric != null) {
            val formatted = String.format(Locale.US, "%.2f", numeric)
            return if (currency.isNotBlank()) "$currency $formatted" else formatted
        }
        val raw = amountPrim?.contentOrNull.orEmpty()
        return if (raw.isNotBlank() && currency.isNotBlank()) "$currency $raw" else raw
    }

    private fun parseFieldArray(arr: JsonArray): List<DocumentLineItem> =
        arr.mapNotNull { el ->
            val field = el as? JsonObject ?: return@mapNotNull null
            val label = field.str("key").ifBlank { field.str("name").ifBlank { field.str("label") } }
            if (label.isBlank()) return@mapNotNull null
            val value = field.str("value").ifBlank { field.str("raw_value") }
            val currency = field.str("currency")
            val display = if (value.isNotBlank() && currency.isNotBlank() && !value.contains(currency, ignoreCase = true)) {
                "$currency $value"
            } else {
                value
            }
            DocumentLineItem(label = label, amount = display)
        }

    fun parseNotesTree(root: JsonObject): List<NoteItem> {
        val tree = root["tree"] as? JsonArray ?: return emptyList()
        val out = mutableListOf<NoteItem>()
        collectNotes(tree, out)
        return out
    }

    private fun collectNotes(arr: JsonArray, out: MutableList<NoteItem>) {
        for (el in arr) {
            val obj = el as? JsonObject ?: continue
            if (obj.str("scope").equals("local", ignoreCase = true)) continue
            val path = obj.str("path")
            val name = obj.str("name").ifBlank { path.substringAfterLast('/') }
            if (path.isNotBlank() && !obj.bool("virtual")) {
                out.add(
                    NoteItem(
                        id = path,
                        path = path,
                        title = name,
                        updated = formatShortTime(obj.str("updated")),
                        versions = listOf(NoteVersion(id = "current", label = CachedNote.LABEL_CURRENT, body = "", loaded = false)),
                    ),
                )
            }
            val children = obj["children"] as? JsonArray
            if (children != null) collectNotes(children, out)
        }
    }

    fun parseSearchHits(root: JsonObject): List<SearchHitItem> {
        val arr = root["hits"] as? JsonArray ?: return emptyList()
        return arr.mapNotNull { el ->
            val obj = el as? JsonObject ?: return@mapNotNull null
            if (obj.isLocalScope()) return@mapNotNull null
            SearchHitItem(
                kind = obj.str("kind"),
                id = obj.str("src").ifBlank { obj.str("ref").ifBlank { obj.str("id") } },
                title = obj.str("title").ifBlank { obj.str("name") },
                subtitle = obj.str("snippet"),
            )
        }
    }

    fun textToParagraphs(text: String): List<List<MessageSegment>> =
        text.split("\n\n")
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .map { listOf(MessageSegment.Plain(it)) }

    internal fun classifyChatGroup(
        rawTimestamp: String,
        today: LocalDate = LocalDate.now(ZoneId.systemDefault()),
        zone: ZoneId = ZoneId.systemDefault(),
    ): String {
        val parsedDate = parseIsoDate(rawTimestamp, zone) ?: return "today"
        return if (parsedDate.isBefore(today)) "earlier" else "today"
    }

    private fun parseIsoDate(raw: String, zone: ZoneId): LocalDate? {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return null
        return runCatching { OffsetDateTime.parse(trimmed).atZoneSameInstant(zone).toLocalDate() }.getOrNull()
            ?: runCatching { LocalDateTime.parse(trimmed).toLocalDate() }.getOrNull()
            ?: runCatching { LocalDate.parse(trimmed.take(10)) }.getOrNull()
    }

    private fun formatShortTime(raw: String): String {
        if (raw.length >= 16 && raw[10] == 'T') return raw.substring(11, 16)
        return raw.ifBlank { CachedNote.LABEL_RECENT }
    }

    private fun formatNumber(v: Double): String =
        if (v == v.toLong().toDouble()) v.toLong().toString() else String.format(Locale.US, "%.2f", v)

    private fun JsonObject.str(key: String): String =
        (this[key] as? JsonPrimitive)?.contentOrNull.orEmpty()

    private fun hasLocalAttachment(msg: JsonObject): Boolean =
        (msg["attachments"] as? JsonArray).orEmpty().any { (it as? JsonObject)?.isLocalScope() == true }

    private fun JsonObject.isLocalScope(): Boolean =
        str("scope").equals("local", ignoreCase = true)

    private fun JsonObject.bool(key: String): Boolean =
        (this[key] as? JsonPrimitive)?.booleanOrNull ?: false

    private fun JsonObject.int(key: String, fallback: Int): Int =
        (this[key] as? JsonPrimitive)?.intOrNull ?: fallback

    private fun JsonObject.long(key: String, fallback: Long): Long =
        (this[key] as? JsonPrimitive)?.longOrNull ?: fallback

    private fun JsonElement.primStr(): String =
        (this as? JsonPrimitive)?.contentOrNull.orEmpty()

    private fun JsonElement.primDouble(): Double =
        (this as? JsonPrimitive)?.doubleOrNull ?: 0.0
}
