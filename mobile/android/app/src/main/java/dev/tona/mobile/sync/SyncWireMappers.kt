// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.LocalScopeFilters
import dev.tona.mobile.data.TonaJsonMappers
import java.time.Instant
import java.time.OffsetDateTime
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put

internal object SyncWireMappers {
    const val SYNC_PROTOCOL_VERSION = 1

    fun encodePushBody(clientId: String, ops: List<SyncOperation>): String = buildJsonObject {
        put("protocol_version", SYNC_PROTOCOL_VERSION)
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
        val seenNotePaths = HashSet<String>()
        var totalBytes = envelopeBytes
        for (op in outbox) {
            if (selected.size >= limit) break
            // Never push two note.save ops for the same note in one batch before rebasing base_rev.
            if (op.kind == SyncOpKind.NOTE_SAVE && !seenNotePaths.add(op.entityId)) break
            val opBytes = encodePushOp(op).toString().toByteArray(Charsets.UTF_8).size
            val separator = if (selected.isEmpty()) 0 else 1
            if (selected.isNotEmpty() && totalBytes + separator + opBytes > maxBytes) break
            selected.add(op)
            totalBytes += separator + opBytes
        }
        return selected
    }

    fun parsePushResponse(root: JsonObject): SyncPushResponse {
        val protocolVersion = root.int("protocol_version", SYNC_PROTOCOL_VERSION)
        val arr = (root["results"] as? JsonArray) ?: JsonArray(emptyList())
        val results = arr.mapNotNull { el ->
            val obj = el as? JsonObject ?: return@mapNotNull null
            val opId = obj.str("op_id").ifBlank { return@mapNotNull null }
            val status = obj.str("status").ifBlank { "applied" }
            SyncPushOpResult(
                opId = opId,
                status = status,
                rev = obj.long("note_rev", 0L),
                conflictCopyPath = obj.str("conflict_path").ifBlank { null },
                error = obj.str("error").ifBlank { null },
            )
        }
        val cursor = root.long("cursor", 0L)
        return SyncPushResponse(results = results, serverCursor = cursor, protocolVersion = protocolVersion)
    }

    fun parseDeltaResponse(root: JsonObject): SyncDeltaResponse {
        val protocolVersion = root.int("protocol_version", SYNC_PROTOCOL_VERSION)
        val cursor = root.long("cursor", 0L)
        val epoch = root.str("epoch")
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
            protocolVersion = protocolVersion,
        )
    }

    internal fun parseFieldClocks(obj: JsonObject?): Map<String, Long> =
        obj.orEmpty().mapNotNull { (k, v) ->
            if (k == "due_bucket" || k == "due_label") return@mapNotNull null
            val prim = v as? JsonPrimitive ?: return@mapNotNull null
            val ts = parseTimestampMs(prim.contentOrNull, prim.longOrNull) ?: return@mapNotNull null
            k to ts
        }.toMap()

    internal const val LOCAL_SCOPE_TOMBSTONE_MS = 4_102_444_800_000L

    private fun parseCachedTodo(obj: JsonObject?): CachedTodo? {
        if (obj == null) return null
        val id = obj.str("id").ifBlank { return null }
        val clocks = parseFieldClocks(obj["field_clocks"] as? JsonObject)
        if (obj.isLocalScope()) {
            val tomb = LOCAL_SCOPE_TOMBSTONE_MS
            return CachedTodo(
                id = id,
                title = "",
                done = false,
                bucket = "",
                due = "",
                listName = "",
                sortKey = "",
                fieldClocks = mapOf("deleted_at" to tomb),
                deletedAt = tomb,
                syncRev = obj.long("sync_rev", 0L),
                localScopeExcluded = true,
            )
        }
        val steps = (obj["subtasks"] as? JsonArray).orEmpty().mapNotNull { st ->
            val so = st as? JsonObject ?: return@mapNotNull null
            CachedTodoStep(text = so.str("text"), done = so.bool("done"))
        }
        val deletedEl = obj["deleted_at"] as? JsonPrimitive
        val deletedAt = parseTimestampMs(deletedEl?.contentOrNull, deletedEl?.longOrNull)
        return CachedTodo(
            id = id,
            title = obj.str("title"),
            done = obj.bool("done"),
            bucket = obj.str("due_bucket").ifBlank { "today" },
            due = obj.str("due_date"),
            listName = obj.str("list_name").ifBlank { "General" },
            sortKey = obj.str("sort_key").takeIf(FractionalIndex::isValidKey) ?: "V",
            fieldClocks = clocks,
            deletedAt = deletedAt,
            syncRev = obj.long("sync_rev", 0L),
            sourceType = obj.str("source_kind").ifBlank { null },
            sourceId = obj.str("source_ref").ifBlank { null },
            sourceLabel = obj.str("source_label").ifBlank { null },
            steps = steps,
        )
    }

    private fun parseCachedNote(obj: JsonObject?): CachedNote? {
        if (obj == null) return null
        val path = obj.str("path").ifBlank { return null }
        val localScope = obj.isLocalScope() || LocalScopeFilters.hasLocalNoteFrontmatter(obj.str("text"))
        if (localScope) {
            return CachedNote(
                id = path,
                path = path,
                title = "",
                content = "",
                syncRev = obj.long("rev", 0L),
                contentRev = "",
                updatedAt = 0L,
                updatedLabel = "",
                versions = emptyList(),
                deleted = true,
                bodyLoaded = false,
                localScopeExcluded = true,
            )
        }
        val deleted = obj.bool("deleted")
        val updatedEl = obj["updated_at"] as? JsonPrimitive
        val updatedAt = parseTimestampMs(updatedEl?.contentOrNull, updatedEl?.longOrNull) ?: 0L
        return CachedNote(
            id = path,
            path = path,
            title = path.substringAfterLast('/'),
            content = "",
            syncRev = obj.long("rev", 0L),
            contentRev = "",
            updatedAt = updatedAt,
            updatedLabel = CachedNote.LABEL_RECENT,
            versions = emptyList(),
            deleted = deleted,
        )
    }

    private fun parseCachedDocument(obj: JsonObject?): CachedDocument? {
        if (obj == null) return null
        val id = obj.str("id").ifBlank { return null }
        if (obj.bool("deleted") || obj.isLocalScope()) {
            return CachedDocument(id = id, title = "", filename = "", folder = "", date = "", amount = "", deleted = true)
        }
        val parsed = TonaJsonMappers.parseDocumentObject(obj) ?: return null
        val rawFolder = obj.str("folder")
        val hasAmount = obj.str("amount").isNotBlank()
        val hasPages = obj["page_count"] != null || obj["pages"] != null
        return CachedDocument.fromDocumentItem(parsed).copy(
            folder = rawFolder,
            amount = if (hasAmount || hasPages) parsed.amount else "",
            pages = if (hasPages) parsed.pages else 0,
        )
    }

    private fun parseCachedChat(obj: JsonObject?): CachedChat? {
        if (obj == null) return null
        val id = obj.str("id").ifBlank { return null }
        if (obj.bool("deleted") || obj.isLocalScope()) {
            return CachedChat(id = id, title = "", deleted = true)
        }
        return TonaJsonMappers.parseChatObject(obj)?.let { CachedChat.fromChatThread(it) }
    }

    private fun JsonObject.str(key: String): String =
        (this[key] as? JsonPrimitive)?.contentOrNull.orEmpty()

    private fun JsonObject.isLocalScope(): Boolean =
        str("scope").equals("local", ignoreCase = true)

    private fun JsonObject.bool(key: String): Boolean =
        (this[key] as? JsonPrimitive)?.booleanOrNull ?: false

    private fun JsonObject.int(key: String, fallback: Int): Int =
        (this[key] as? JsonPrimitive)?.intOrNull ?: fallback

    private fun JsonObject.long(key: String, fallback: Long): Long =
        (this[key] as? JsonPrimitive)?.longOrNull ?: fallback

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
