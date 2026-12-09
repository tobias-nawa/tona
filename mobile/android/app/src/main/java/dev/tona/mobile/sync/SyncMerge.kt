// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

internal object SyncMerge {
    fun mergeTodos(local: List<CachedTodo>, remote: List<CachedTodo>): List<CachedTodo> {
        if (remote.isEmpty()) return local
        val byId = local.associateBy { it.id }.toMutableMap()
        for (incoming in remote) {
            val current = byId[incoming.id]
            byId[incoming.id] = if (current == null) incoming else mergeTodoFields(current, incoming)
        }
        return byId.values.sortedBy { it.sortKey }
    }

    fun mergeTodoFields(local: CachedTodo, remote: CachedTodo): CachedTodo {
        val mergedClocks = local.fieldClocks.toMutableMap()
        fun remoteWins(field: String): Boolean {
            val rClock = remote.fieldClocks[field] ?: remote.syncRev
            val lClock = local.fieldClocks[field] ?: local.syncRev
            val win = rClock >= lClock
            mergedClocks[field] = maxOf(lClock, rClock)
            return win
        }
        val deletedAt = if (remoteWins("deleted_at")) remote.deletedAt else local.deletedAt
        return CachedTodo(
            id = local.id,
            title = if (remoteWins("title")) remote.title else local.title,
            done = if (remoteWins("done")) remote.done else local.done,
            bucket = if (remoteWins("bucket")) remote.bucket else local.bucket,
            due = if (remoteWins("due")) remote.due else local.due,
            listName = if (remoteWins("list_name")) remote.listName else local.listName,
            sortKey = if (remoteWins("sort_key")) remote.sortKey else local.sortKey,
            fieldClocks = mergedClocks,
            deletedAt = deletedAt,
            syncRev = maxOf(local.syncRev, remote.syncRev),
            sourceType = remote.sourceType ?: local.sourceType,
            sourceId = remote.sourceId ?: local.sourceId,
            sourceLabel = remote.sourceLabel ?: local.sourceLabel,
            steps = if (remoteWins("steps")) remote.steps else local.steps,
        )
    }

    fun mergeNotes(
        local: List<CachedNote>,
        remote: List<CachedNote>,
        pendingPaths: Set<String>,
    ): List<CachedNote> {
        if (remote.isEmpty()) return local
        val byPath = local.associateBy { it.path }.toMutableMap()
        for (incoming in remote) {
            val current = byPath[incoming.path]
            if (current != null && incoming.path in pendingPaths) {
                byPath[incoming.path] = current.copy(title = incoming.title.ifBlank { current.title })
            } else {
                byPath[incoming.path] = if (current != null && incoming.content.isEmpty() && current.content.isNotEmpty()) {
                    incoming.copy(content = current.content, versions = current.versions)
                } else {
                    incoming
                }
            }
        }
        return byPath.values.toList()
    }

    fun <T> mergeById(local: List<T>, remote: List<T>, idOf: (T) -> String): List<T> {
        if (remote.isEmpty()) return local
        val map = LinkedHashMap<String, T>()
        remote.forEach { map[idOf(it)] = it }
        local.forEach { if (idOf(it) !in map) map[idOf(it)] = it }
        return map.values.toList()
    }

    fun rebalanceAndComputeKey(
        active: List<CachedTodo>,
        targetId: String,
        prevId: String?,
        nextId: String?,
    ): String {
        val ordered = active.filterNot { it.id == targetId }.sortedBy { it.sortKey }
        val keys = FractionalIndex.initial(ordered.size)
        val rebalanced = ordered.mapIndexed { idx, item -> item.copy(sortKey = keys[idx]) }
        val prevKey = prevId?.let { pid -> rebalanced.firstOrNull { it.id == pid }?.sortKey }
        val nextKey = nextId?.let { nid -> rebalanced.firstOrNull { it.id == nid }?.sortKey }
        return FractionalIndex.between(prevKey, nextKey)
    }

    fun todoPayload(todo: CachedTodo): JsonObject = buildJsonObject {
        put("id", todo.id)
        put("title", todo.title)
        put("done", todo.done)
        put("due_bucket", todo.bucket)
        put("due_date", todo.due)
        put("list_name", todo.listName)
        put("sort_key", todo.sortKey)
        put(
            "subtasks",
            JsonArray(
                todo.steps.map { step ->
                    buildJsonObject {
                        put("title", step.text)
                        put("done", step.done)
                    }
                },
            ),
        )
        put(
            "field_clocks",
            JsonObject(todo.fieldClocks.mapValues { (_, v) -> JsonPrimitive(v) }),
        )
    }
}
