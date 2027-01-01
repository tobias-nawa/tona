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
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.longOrNull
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

    internal fun parseWidget(obj: JsonObject, stringProvider: (Int) -> String = { "" }): CanvasWidget? =
        TonaCanvasJsonMappers.parseWidget(obj, stringProvider)

    fun encodeCalculatorUpdateBody(request: CalculatorUpdateRequest): String =
        TonaCanvasJsonMappers.encodeCalculatorUpdateBody(request)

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

    private fun hasLocalAttachment(msg: JsonObject): Boolean =
        (msg["attachments"] as? JsonArray).orEmpty().any { (it as? JsonObject)?.isLocalScope() == true }
}

internal fun JsonObject.str(key: String): String =
    (this[key] as? JsonPrimitive)?.contentOrNull.orEmpty()

internal fun JsonObject.isLocalScope(): Boolean =
    str("scope").equals("local", ignoreCase = true)

internal fun JsonObject.bool(key: String): Boolean =
    (this[key] as? JsonPrimitive)?.booleanOrNull ?: false

internal fun JsonObject.int(key: String, fallback: Int): Int =
    (this[key] as? JsonPrimitive)?.intOrNull ?: fallback

internal fun JsonObject.long(key: String, fallback: Long): Long =
    (this[key] as? JsonPrimitive)?.longOrNull ?: fallback

internal fun JsonElement.primStr(): String =
    (this as? JsonPrimitive)?.contentOrNull.orEmpty()

internal fun JsonElement.primDouble(): Double =
    (this as? JsonPrimitive)?.doubleOrNull ?: 0.0
