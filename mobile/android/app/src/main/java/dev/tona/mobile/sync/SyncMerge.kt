// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

internal object SyncMerge {
    fun mergeTodos(
        local: List<CachedTodo>,
        remote: List<CachedTodo>,
        pendingTodoIds: Set<String> = emptySet(),
    ): List<CachedTodo> {
        if (remote.isEmpty()) return local
        val byId = local.associateBy { it.id }.toMutableMap()
        for (incoming in remote) {
            val current = byId[incoming.id]
            byId[incoming.id] = if (current == null) {
                incoming
            } else {
                mergeTodoFields(current, incoming, hasPendingLocal = incoming.id in pendingTodoIds)
            }
        }
        return byId.values.sortedBy { it.sortKey }
    }

    fun mergeTodoFields(
        local: CachedTodo,
        remote: CachedTodo,
        hasPendingLocal: Boolean = false,
    ): CachedTodo {
        val mergedClocks = local.fieldClocks.toMutableMap()
        fun remoteWins(field: String): Boolean {
            val rClock = remote.fieldClocks[field]
            val lClock = local.fieldClocks[field]
            if (rClock != null && lClock != null) {
                val win = if (hasPendingLocal) rClock > lClock else rClock >= lClock
                mergedClocks[field] = maxOf(lClock, rClock)
                return win
            }
            if (rClock != null) {
                mergedClocks[field] = rClock
                return true
            }
            if (lClock != null) {
                mergedClocks[field] = lClock
                return !hasPendingLocal && remote.syncRev >= local.syncRev
            }
            return !hasPendingLocal && remote.syncRev >= local.syncRev
        }
        val deletedAt = if (remoteWins("deleted_at")) remote.deletedAt else local.deletedAt
        val dueRemoteWins = remoteWins("due_date")
        return CachedTodo(
            id = local.id,
            title = if (remoteWins("title")) remote.title else local.title,
            done = if (remoteWins("done")) remote.done else local.done,
            bucket = if (dueRemoteWins) remote.bucket else local.bucket,
            due = if (dueRemoteWins) remote.due else local.due,
            listName = if (remoteWins("list_name")) remote.listName else local.listName,
            sortKey = if (remoteWins("sort_key")) remote.sortKey else local.sortKey,
            fieldClocks = mergedClocks,
            deletedAt = deletedAt,
            syncRev = maxOf(local.syncRev, remote.syncRev),
            sourceType = remote.sourceType ?: local.sourceType,
            sourceId = remote.sourceId ?: local.sourceId,
            sourceLabel = remote.sourceLabel ?: local.sourceLabel,
            steps = if (remoteWins("subtasks")) remote.steps else local.steps,
        )
    }

    fun mergeNotes(
        local: List<CachedNote>,
        remote: List<CachedNote>,
        pendingPaths: Set<String>,
    ): List<CachedNote> {
        if (remote.isEmpty()) return local.filterNot { it.deleted }
        val byPath = local.filterNot { it.deleted }.associateBy { it.path }.toMutableMap()
        for (incoming in remote) {
            val current = byPath[incoming.path]
            val hasPending = incoming.path in pendingPaths || (current != null && current.id in pendingPaths)
            if (incoming.deleted) {
                if (!hasPending) {
                    byPath.remove(incoming.path)
                }
                continue
            }
            byPath[incoming.path] = mergeSingleNote(current, incoming, hasPending)
        }
        return byPath.values.toList()
    }

    private fun mergeSingleNote(current: CachedNote?, incoming: CachedNote, hasPending: Boolean): CachedNote {
        if (current == null) return incoming
        val mergedSyncRev = if (incoming.syncRev > 0L) incoming.syncRev else current.syncRev
        if (hasPending) {
            return current.copy(
                title = incoming.title.ifBlank { current.title },
                syncRev = mergedSyncRev,
            )
        }
        val mergedContentRev = when {
            incoming.contentRev.isNotBlank() -> incoming.contentRev
            incoming.syncRev > 0L && incoming.syncRev != current.syncRev -> ""
            else -> current.contentRev
        }
        return if (incoming.content.isEmpty() && current.content.isNotEmpty()) {
            incoming.copy(
                content = current.content,
                versions = current.versions,
                syncRev = mergedSyncRev,
                contentRev = mergedContentRev,
            )
        } else {
            incoming.copy(syncRev = mergedSyncRev, contentRev = mergedContentRev)
        }
    }

    fun <T> mergeById(
        local: List<T>,
        remote: List<T>,
        idOf: (T) -> String,
        isDeleted: (T) -> Boolean = { false },
    ): List<T> {
        if (remote.isEmpty()) return local.filterNot(isDeleted)
        val map = LinkedHashMap<String, T>()
        val deletedIds = HashSet<String>()
        for (item in remote) {
            val id = idOf(item)
            if (isDeleted(item)) {
                deletedIds.add(id)
                map.remove(id)
            } else {
                deletedIds.remove(id)
                map[id] = item
            }
        }
        for (item in local) {
            val id = idOf(item)
            if (id !in map && id !in deletedIds && !isDeleted(item)) {
                map[id] = item
            }
        }
        return map.values.toList()
    }

    fun normalizeDueBucket(raw: String): String = when (raw) {
        "", "today", "tomorrow", "week", "none" -> raw
        "upcoming" -> "week"
        "overdue" -> "today"
        else -> "none"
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
        put("due_bucket", normalizeDueBucket(todo.bucket))
        val isoDue = todo.due.trim().takeIf { Regex("""^\d{4}-\d{2}-\d{2}$""").matches(it) }.orEmpty()
        if (isoDue.isNotEmpty()) put("due_date", isoDue)
        put("list_name", todo.listName)
        put("sort_key", todo.sortKey)
        put(
            "subtasks",
            JsonArray(
                todo.steps.map { step ->
                    buildJsonObject {
                        put("text", step.text)
                        put("done", step.done)
                    }
                },
            ),
        )
    }
}
