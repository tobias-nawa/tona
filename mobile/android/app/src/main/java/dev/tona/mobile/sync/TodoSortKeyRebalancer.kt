// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.TodoItem

/**
 * Assigns distinct fractional sort keys for incoming todo batches and computes non-throwing
 * monotonic rebalances when duplicate or inverted sort keys prevent direct insertion.
 */
internal object TodoSortKeyRebalancer {
    data class RebalanceResult(
        val updatedTodos: List<CachedTodo>,
        val targetSortKey: String,
    )

    fun assignDistinctSortKeys(
        todos: List<TodoItem>,
        existingById: Map<String, CachedTodo> = emptyMap(),
    ): List<CachedTodo> {
        if (todos.isEmpty()) return emptyList()
        val resolved = todos.map { todo ->
            when {
                FractionalIndex.isValidKey(todo.sortKey) -> todo.sortKey
                existingById[todo.id]?.let { FractionalIndex.isValidKey(it.sortKey) } == true ->
                    existingById.getValue(todo.id).sortKey
                else -> null
            }
        }
        val seen = HashSet<String>(todos.size)
        val allDistinctValid = resolved.all { it != null && seen.add(it) }
        val fallbackKeys = if (allDistinctValid) emptyList() else FractionalIndex.initial(todos.size)
        return todos.mapIndexed { idx, todo ->
            val key = if (allDistinctValid) resolved[idx]!! else fallbackKeys[idx]
            CachedTodo.fromTodoItem(todo.copy(sortKey = key))
        }
    }

    fun rebalanceForReorder(
        active: List<CachedTodo>,
        targetId: String,
        prevId: String?,
        nextId: String?,
        now: Long,
    ): RebalanceResult {
        val base = SyncMerge.sortTodos(active.filterNot { it.id == targetId })
        val ordered = alignInvertedEqualBounds(base, prevId, nextId)
        val keys = FractionalIndex.initial(ordered.size)
        val rebalanced = ordered.mapIndexed { idx, item ->
            if (item.sortKey == keys[idx]) {
                item
            } else {
                item.copy(sortKey = keys[idx], fieldClocks = item.fieldClocks + ("sort_key" to now))
            }
        }
        val prevIdx = prevId?.let { pid -> rebalanced.indexOfFirst { it.id == pid }.takeIf { it >= 0 } }
        val nextIdx = nextId?.let { nid -> rebalanced.indexOfFirst { it.id == nid }.takeIf { it >= 0 } }
        val targetKey = computeSafeKey(rebalanced, prevIdx, nextIdx)
        val changed = rebalanced.filterIndexed { idx, item -> item.sortKey != ordered[idx].sortKey }
        return RebalanceResult(updatedTodos = changed, targetSortKey = targetKey)
    }

    private fun alignInvertedEqualBounds(
        base: List<CachedTodo>,
        prevId: String?,
        nextId: String?,
    ): List<CachedTodo> {
        if (prevId == null || nextId == null || prevId == nextId) return base
        val prevIdx = base.indexOfFirst { it.id == prevId }
        val nextIdx = base.indexOfFirst { it.id == nextId }
        if (prevIdx < 0 || nextIdx < 0 || prevIdx <= nextIdx) return base
        val equalOrInvalid = base[prevIdx].sortKey == base[nextIdx].sortKey ||
            !FractionalIndex.isValidKey(base[prevIdx].sortKey) ||
            !FractionalIndex.isValidKey(base[nextIdx].sortKey)
        if (!equalOrInvalid) return base
        val mutable = base.toMutableList()
        val prevItem = mutable.removeAt(prevIdx)
        mutable.add(nextIdx, prevItem)
        return mutable
    }

    private fun computeSafeKey(
        rebalanced: List<CachedTodo>,
        prevIdx: Int?,
        nextIdx: Int?,
    ): String {
        val rawLo = prevIdx?.let { rebalanced[it].sortKey }
        val hi = when {
            prevIdx != null && nextIdx != null && prevIdx < nextIdx -> rebalanced[nextIdx].sortKey
            prevIdx != null && nextIdx != null -> rebalanced.getOrNull(prevIdx + 1)?.sortKey
            nextIdx != null -> rebalanced[nextIdx].sortKey
            else -> null
        }
        val lo = if (rawLo == null && nextIdx != null && nextIdx > 0) {
            rebalanced[nextIdx - 1].sortKey
        } else {
            rawLo
        }
        return runCatching { FractionalIndex.between(lo, hi) }.getOrElse {
            FractionalIndex.between(rebalanced.lastOrNull()?.sortKey, null)
        }
    }
}
