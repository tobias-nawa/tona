// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.TonaJsonMappers
import java.time.Instant
import java.time.OffsetDateTime
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put

internal object SyncWireMappers {
    fun encodePushBody(clientId: String, ops: List<SyncOperation>): String = buildJsonObject {
        put("client_id", clientId)
        put("ops", buildJsonArray { ops.forEach { add(encodePushOp(it)) } })
    }.toString()

    internal fun encodePushOp(op: SyncOperation): JsonObject = buildJsonObject {
        put("op_id", op.opId)
        put("kind", op.kind)
        put("entity_id", op.entityId)
        put("client_ts", Instant.ofEpochMilli(op.timestampMs).toString())
        put("base_rev", op.baseRev)
        put("payload", op.payload)
    }

    internal fun encodedPushBodyByteSize(clientId: String, ops: List<SyncOperation>): Int =
        encodePushBody(clientId, ops).toByteArray(Charsets.UTF_8).size

    internal fun selectPushBatch(
        clientId: String,
        outbox: List<SyncOperation>,
        maxOps: Int,
        maxBytes: Int,
    ): List<SyncOperation> {
        if (outbox.isEmpty()) return emptyList()
        val limit = maxOps.coerceAtLeast(1)
        val envelopeBytes = encodePushBody(clientId, emptyList()).toByteArray(Charsets.UTF_8).size
        val selected = ArrayList<SyncOperation>(minOf(limit, outbox.size))
        var totalBytes = envelopeBytes
        for (op in outbox) {
            if (selected.size >= limit) break
            val opBytes = encodePushOp(op).toString().toByteArray(Charsets.UTF_8).size
            val separator = if (selected.isEmpty()) 0 else 1
            if (selected.isNotEmpty() && totalBytes + separator + opBytes > maxBytes) break
            selected.add(op)
            totalBytes += separator + opBytes
        }
        return selected
    }

    fun parsePushResponse(root: JsonObject): SyncPushResponse {
        val arr = (root["results"] as? JsonArray) ?: (root["applied"] as? JsonArray) ?: JsonArray(emptyList())
        val results = arr.mapNotNull { el ->
            val obj = el as? JsonObject ?: return@mapNotNull null
            val opId = obj.str("op_id").ifBlank { return@mapNotNull null }
            val status = obj.str("status").ifBlank { "applied" }
            SyncPushOpResult(
                opId = opId,
                status = status,
                rev = obj.long("note_rev", obj.long("rev", 0L)),
                conflictCopyPath = obj.str("conflict_path")
                    .ifBlank { obj.str("conflict_copy") }
                    .ifBlank { obj.str("conflict_copy_path") }
                    .ifBlank { null },
                error = obj.str("error").ifBlank { null },
            )
        }
        val cursor = root.long("server_cursor", root.long("cursor", 0L))
        return SyncPushResponse(results = results, serverCursor = cursor)
    }

    fun parseDeltaResponse(root: JsonObject): SyncDeltaResponse {
        val cursor = root.long("cursor", root.long("server_cursor", 0L))
        val epoch = root.str("epoch").ifBlank { root.str("workspace_epoch") }
        val reset = root.bool("reset")
        val todos = (root["todos"] as? JsonArray).orEmpty().mapNotNull { parseCachedTodo(it as? JsonObject) }
        val notes = (root["notes"] as? JsonArray).orEmpty().mapNotNull { parseCachedNote(it as? JsonObject) }
        val docs = (root["documents"] as? JsonArray).orEmpty().mapNotNull { parseCachedDocument(it as? JsonObject) }
        val chats = (root["chats"] as? JsonArray).orEmpty().mapNotNull { parseCachedChat(it as? JsonObject) }
        return SyncDeltaResponse(
            cursor = cursor,
            epoch = epoch,
            reset = reset,
            todos = todos,
            notes = notes,
            documents = docs,
            chats = chats,
        )
    }

    private fun parseCachedTodo(obj: JsonObject?): CachedTodo? {
        if (obj == null) return null
        val id = obj.str("id").ifBlank { return null }
        val clocks = (obj["field_clocks"] as? JsonObject).orEmpty().mapNotNull { (k, v) ->
            if (k == "due_bucket" || k == "due_label") return@mapNotNull null
            val ts = parseTimestampMs(v.jsonPrimitive.contentOrNull, v.jsonPrimitive.longOrNull) ?: return@mapNotNull null
            k to ts
        }.toMap()
        val steps = (obj["subtasks"] as? JsonArray).orEmpty().mapNotNull { st ->
            val so = st as? JsonObject ?: return@mapNotNull null
            CachedTodoStep(text = so.str("text").ifBlank { so.str("title") }, done = so.bool("done"))
        }
        val deletedEl = obj["deleted_at"]?.jsonPrimitive
        val deletedAt = parseTimestampMs(deletedEl?.contentOrNull, deletedEl?.longOrNull)
        return CachedTodo(
            id = id,
            title = obj.str("title"),
            done = obj.bool("done") || obj.str("status") == "done",
            bucket = obj.str("due_bucket").ifBlank { "today" },
            due = obj.str("due_date").ifBlank { obj.str("due") },
            listName = obj.str("list_name").ifBlank { "General" },
            sortKey = obj.str("sort_key").ifBlank { "V" },
            fieldClocks = clocks,
            deletedAt = deletedAt,
            syncRev = obj.long("sync_rev", obj.long("rev", 0L)),
            sourceType = obj.str("source_kind").ifBlank { null },
            sourceId = obj.str("source_ref").ifBlank { null },
            sourceLabel = obj.str("source_label").ifBlank { null },
            steps = steps,
        )
    }

    private fun parseCachedNote(obj: JsonObject?): CachedNote? {
        if (obj == null) return null
        val path = obj.str("path").ifBlank { return null }
        val deleted = obj.bool("deleted")
        val title = obj.str("title").ifBlank { obj.str("name").ifBlank { path.substringAfterLast('/') } }
        val content = obj.str("content").ifBlank { obj.str("text") }
        val syncRev = obj.long("sync_rev", obj.long("rev", 0L))
        val rawRev = obj.str("rev")
        val contentRev = obj.str("content_rev").ifBlank { if (rawRev.toLongOrNull() == null) rawRev else "" }
        val updatedAt = obj.long("updated_at_ms", obj.long("updated_at", 0L))
        return CachedNote(
            id = obj.str("id").ifBlank { path },
            path = path,
            title = title,
            content = content,
            syncRev = syncRev,
            contentRev = contentRev,
            updatedAt = updatedAt,
            updatedLabel = obj.str("updated").ifBlank { CachedNote.LABEL_RECENT },
            versions = if (content.isNotEmpty()) {
                listOf(CachedNoteVersion("current", CachedNote.LABEL_CURRENT, content))
            } else {
                emptyList()
            },
            deleted = deleted,
        )
    }

    private fun parseCachedDocument(obj: JsonObject?): CachedDocument? {
        if (obj == null) return null
        val id = obj.str("id").ifBlank { return null }
        if (obj.bool("deleted")) {
            return CachedDocument(id = id, title = "", filename = "", folder = "", date = "", amount = "", deleted = true)
        }
        return TonaJsonMappers.parseDocumentObject(obj)?.let { CachedDocument.fromDocumentItem(it) }
    }

    private fun parseCachedChat(obj: JsonObject?): CachedChat? {
        if (obj == null) return null
        val id = obj.str("id").ifBlank { return null }
        if (obj.bool("deleted")) {
            return CachedChat(id = id, title = "", deleted = true)
        }
        return TonaJsonMappers.parseChatObject(obj)?.let { CachedChat.fromChatThread(it) }
    }

    private fun JsonObject.str(key: String): String =
        this[key]?.jsonPrimitive?.contentOrNull.orEmpty()

    private fun JsonObject.bool(key: String): Boolean =
        this[key]?.jsonPrimitive?.booleanOrNull ?: false

    private fun JsonObject.long(key: String, fallback: Long): Long =
        this[key]?.jsonPrimitive?.longOrNull ?: fallback

    internal fun parseTimestampMs(raw: String?, numeric: Long?): Long? {
        if (numeric != null) return numeric
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty()) return null
        runCatching { OffsetDateTime.parse(trimmed).toInstant().toEpochMilli() }.getOrNull()?.let { return it }
        val zIdx = trimmed.indexOf('Z')
        val iso = if (zIdx > 0) trimmed.substring(0, zIdx + 1) else trimmed
        return runCatching { OffsetDateTime.parse(iso).toInstant().toEpochMilli() }
            .recoverCatching { Instant.parse(iso).toEpochMilli() }
            .getOrNull()
    }
}
