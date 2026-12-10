// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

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

    fun parseChatList(root: JsonObject): List<ChatThread> {
        val arr = root["chats"] as? JsonArray ?: return emptyList()
        return arr.mapNotNull { el ->
            val obj = el as? JsonObject ?: return@mapNotNull null
            if (obj.bool("deleted")) return@mapNotNull null
            parseChatObject(obj)
        }
    }

    internal fun parseChatObject(obj: JsonObject): ChatThread? {
        val id = obj.str("id").ifBlank { return null }
        return ChatThread(
            id = id,
            title = obj.str("title").ifBlank { "Untitled chat" },
            group = "today",
            updated = formatShortTime(obj.str("updated_at").ifBlank { obj.str("updated") }),
            messages = emptyList(),
            widgets = emptyList(),
        )
    }

    fun parseChatDetail(root: JsonObject): ChatThread {
        val id = root.str("id")
        val title = root.str("title").ifBlank { "Untitled chat" }
        val msgs = (root["messages"] as? JsonArray).orEmpty().mapIndexedNotNull { idx, el ->
            val obj = el as? JsonObject ?: return@mapIndexedNotNull null
            val role = obj.str("role").ifBlank { "assistant" }
            val content = obj.str("content")
            val cites = (obj["citations"] as? JsonArray).orEmpty().mapNotNull { cEl ->
                val c = cEl as? JsonObject ?: return@mapNotNull null
                val ref = c.str("ref").ifBlank { c.str("id") }
                val label = c.str("title").ifBlank { c.str("label").ifBlank { ref } }
                if (ref.isBlank()) null else MessageSource(docId = ref, label = label)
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
            group = "today",
            updated = formatShortTime(root.str("updated_at")),
            messages = msgs,
            widgets = emptyList(),
        )
    }

    fun parseCanvasWidgets(root: JsonObject): List<CanvasWidget> {
        val arr = root["widgets"] as? JsonArray ?: return emptyList()
        return arr.mapNotNull { el -> mapWidget(el as? JsonObject ?: return@mapNotNull null) }
    }

    private fun mapWidget(obj: JsonObject): CanvasWidget? {
        val id = obj.str("id").ifBlank { return null }
        val type = obj.str("type").lowercase()
        val title = obj.str("title").ifBlank { "Widget" }
        val content = obj["content"] as? JsonObject ?: JsonObject(emptyMap())
        return when (type) {
            "calculator", "calc" -> CanvasWidget.Calculator(
                id = id,
                title = title,
                expression = content.str("expression").ifBlank { content.str("text") },
                history = emptyList(),
            )
            "chart" -> parseChartWidget(id, title, content)
            else -> parseKeyPointsWidget(id, title, content)
        }
    }

    private fun parseChartWidget(id: String, title: String, content: JsonObject): CanvasWidget.Chart {
        val spec = content["spec"] as? JsonObject ?: content
        val kind = spec.str("type").lowercase()
        val labels = (spec["labels"] as? JsonArray).orEmpty().map { it.primStr() }
        val series = (spec["series"] as? JsonArray).orEmpty().firstOrNull() as? JsonObject
        val values = (series?.get("values") as? JsonArray).orEmpty().map { it.primDouble() }
        val points = labels.mapIndexed { idx, label ->
            val v = values.getOrElse(idx) { 0.0 }
            ChartPoint(label = label, value = v, display = formatNumber(v))
        }
        val maxVal = (points.maxOfOrNull { it.value } ?: 10.0) * 1.15
        return CanvasWidget.Chart(
            id = id,
            title = title,
            meta = spec.str("subtitle"),
            isBar = kind != "line",
            points = points,
            maxValue = maxVal.coerceAtLeast(1.0),
        )
    }

    private fun parseKeyPointsWidget(id: String, title: String, content: JsonObject): CanvasWidget.KeyPoints {
        val rawText = content.str("text").ifBlank { content.str("markdown") }
        val rows = rawText.lines().map { it.trim().trimStart('-', '*') }.filter { it.isNotEmpty() }.take(8)
            .mapIndexed { idx, line ->
                val parts = line.split(':', limit = 2)
                if (parts.size == 2) {
                    KeyPointRow(parts[0].trim(), parts[1].trim())
                } else {
                    KeyPointRow("Item ${idx + 1}", line)
                }
            }
        return CanvasWidget.KeyPoints(id = id, title = title, meta = "", rows = rows)
    }

    fun parseTodos(root: JsonObject): List<TodoItem> {
        val arr = root["todos"] as? JsonArray ?: return emptyList()
        return arr.mapNotNull { el ->
            val obj = el as? JsonObject ?: return@mapNotNull null
            val id = obj.str("id").ifBlank { return@mapNotNull null }
            val steps = (obj["subtasks"] as? JsonArray).orEmpty().mapNotNull { st ->
                val so = st as? JsonObject ?: return@mapNotNull null
                TodoStep(text = so.str("title").ifBlank { so.str("text") }, done = so.bool("done"))
            }
            TodoItem(
                id = id,
                title = obj.str("title"),
                done = obj.bool("done") || obj.str("status") == "done",
                bucket = obj.str("due_bucket").ifBlank { "today" },
                due = obj.str("due_date").ifBlank { "Today" },
                listName = obj.str("list_name").ifBlank { "General" },
                sourceType = obj.str("source_kind").ifBlank { null },
                sourceId = obj.str("source_ref").ifBlank { null },
                sourceLabel = obj.str("source_label").ifBlank { null },
                steps = steps,
            )
        }
    }

    fun parseDocuments(root: JsonObject): List<DocumentItem> {
        val arr = root["documents"] as? JsonArray ?: return emptyList()
        return arr.mapNotNull { el ->
            val obj = el as? JsonObject ?: return@mapNotNull null
            if (obj.bool("deleted")) return@mapNotNull null
            parseDocumentObject(obj)
        }
    }

    internal fun parseDocumentObject(obj: JsonObject): DocumentItem? {
        val id = obj.str("id").ifBlank { return null }
        val fields = (obj["fields"] as? JsonObject).orEmpty().map { (k, v) ->
            DocumentLineItem(label = k, amount = v.primStr())
        }
        val currency = obj.str("currency")
        val amount = obj.str("amount")
        val formattedAmount = if (amount.isNotBlank() && currency.isNotBlank()) "$currency $amount" else amount
        return DocumentItem(
            id = id,
            title = obj.str("title").ifBlank { obj.str("filename") },
            filename = obj.str("filename"),
            folder = obj.str("folder").ifBlank { "Inbox" },
            date = obj.str("doc_date").ifBlank { obj.str("deadline") },
            amount = formattedAmount.ifBlank { "${obj.int("pages", 1)} pp" },
            pages = obj.int("pages", 1),
            summary = obj.str("summary"),
            lineItems = fields,
        )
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
            val path = obj.str("path")
            val name = obj.str("name").ifBlank { path.substringAfterLast('/') }
            if (path.isNotBlank()) {
                out.add(
                    NoteItem(
                        id = path,
                        path = path,
                        title = name,
                        updated = formatShortTime(obj.str("updated")),
                        versions = listOf(NoteVersion(id = "latest", label = "Latest", body = "")),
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
            SearchHitItem(
                kind = obj.str("kind"),
                id = obj.str("ref").ifBlank { obj.str("id") },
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

    private fun formatShortTime(raw: String): String {
        if (raw.length >= 16 && raw[10] == 'T') return raw.substring(11, 16)
        return raw.ifBlank { "Recent" }
    }

    private fun formatNumber(v: Double): String =
        if (v == v.toLong().toDouble()) v.toLong().toString() else String.format("%.2f", v)

    private fun JsonObject.str(key: String): String =
        this[key]?.jsonPrimitive?.contentOrNull.orEmpty()

    private fun JsonObject.bool(key: String): Boolean =
        this[key]?.jsonPrimitive?.booleanOrNull ?: false

    private fun JsonObject.int(key: String, fallback: Int): Int =
        this[key]?.jsonPrimitive?.intOrNull ?: fallback

    private fun JsonElement.primStr(): String =
        runCatching { jsonPrimitive.contentOrNull.orEmpty() }.getOrDefault("")

    private fun JsonElement.primDouble(): Double =
        runCatching { jsonPrimitive.doubleOrNull ?: 0.0 }.getOrDefault(0.0)
}
