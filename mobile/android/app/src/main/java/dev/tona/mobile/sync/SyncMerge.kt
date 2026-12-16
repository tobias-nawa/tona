// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import java.time.Instant
import java.time.OffsetDateTime
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

internal object SyncMerge {
    private data class ParsedTS(val instant: Instant, val suffix: String)

    /**
     * Compares two RFC3339Nano or HLC (`<RFC3339Nano>-<suffix>`) timestamps chronologically.
     * Returns -1 if `a < b`, 0 if `a == b`, +1 if `a > b`. Empty timestamps sort before non-empty ones.
     */
    fun compareTS(a: String, b: String): Int {
        val sa = a.trim()
        val sb = b.trim()
        if (sa == sb) return 0
        if (sa.isEmpty()) return -1
        if (sb.isEmpty()) return 1
        val pa = parseTS(sa)
        val pb = parseTS(sb)
        if (pa != null && pb != null) {
            val instantCmp = pa.instant.compareTo(pb.instant)
            if (instantCmp != 0) return if (instantCmp < 0) -1 else 1
            val suffixCmp = pa.suffix.compareTo(pb.suffix)
            return when {
                suffixCmp < 0 -> -1
                suffixCmp > 0 -> 1
                else -> 0
            }
        }
        val lexCmp = sa.compareTo(sb)
        return when {
            lexCmp < 0 -> -1
            lexCmp > 0 -> 1
            else -> 0
        }
    }

    private fun parseTS(raw: String): ParsedTS? {
        runCatching { OffsetDateTime.parse(raw).toInstant() }.getOrNull()?.let {
            return ParsedTS(it, "")
        }
        val zIdx = raw.indexOf('Z')
        if (zIdx > 0 && zIdx + 1 < raw.length && raw[zIdx + 1] == '-') {
            val iso = raw.substring(0, zIdx + 1)
            val suffix = raw.substring(zIdx + 2)
            runCatching { OffsetDateTime.parse(iso).toInstant() }.getOrNull()?.let {
                return ParsedTS(it, suffix)
            }
        }
        return null
    }

    fun compareSortKeys(a: String, b: String): Int = when {
        a.isEmpty() && b.isEmpty() -> 0
        a.isEmpty() -> 1
        b.isEmpty() -> -1
        else -> a.compareTo(b)
    }

    fun sortTodos(items: List<CachedTodo>): List<CachedTodo> = items.sortedWith { lhs, rhs ->
        val keyCmp = compareSortKeys(lhs.sortKey, rhs.sortKey)
        if (keyCmp != 0) keyCmp else lhs.id.compareTo(rhs.id)
    }

    fun mergeTodos(
        local: List<CachedTodo>,
        remote: List<CachedTodo>,
        pendingTodoIds: Set<String> = emptySet(),
    ): List<CachedTodo> {
        val activeOrPending = local.filter { it.deletedAt == null || it.id in pendingTodoIds }
        if (remote.isEmpty()) return sortTodos(activeOrPending)
        val byId = activeOrPending.associateBy { it.id }.toMutableMap()
        for (incoming in remote) {
            if (incoming.isLocalScopeExcluded()) {
                byId.remove(incoming.id)
                continue
            }
            val current = byId[incoming.id]
            val merged = if (current == null) {
                incoming
            } else {
                mergeTodoFields(current, incoming, hasPendingLocal = incoming.id in pendingTodoIds)
            }
            if (merged.deletedAt != null && incoming.id !in pendingTodoIds) {
                byId.remove(incoming.id)
            } else {
                byId[incoming.id] = merged
            }
        }
        return sortTodos(byId.values.toList())
    }

    fun mergeTodoFields(
        local: CachedTodo,
        remote: CachedTodo,
        hasPendingLocal: Boolean = false,
    ): CachedTodo {
        if (remote.isLocalScopeExcluded()) {
            val tomb = remote.deletedAt ?: SyncWireMappers.LOCAL_SCOPE_TOMBSTONE_MS
            return CachedTodo(
                id = local.id,
                title = "",
                done = false,
                bucket = "",
                due = "",
                listName = "",
                sortKey = "",
                fieldClocks = mapOf("deleted_at" to tomb),
                deletedAt = tomb,
                syncRev = maxOf(local.syncRev, remote.syncRev),
                localScopeExcluded = true,
            )
        }
        val localClocks = cleanClocks(local.fieldClocks)
        val remoteClocks = cleanClocks(remote.fieldClocks)
        val mergedClocks = localClocks.toMutableMap()
        fun remoteWins(field: String): Boolean {
            val rClock = remoteClocks[field]
            val lClock = localClocks[field]
            if (rClock != null && lClock != null) {
                val win = if (hasPendingLocal) rClock > lClock else rClock >= lClock
                mergedClocks[field] = if (win) rClock else lClock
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

    private fun cleanClocks(clocks: Map<String, Long>): Map<String, Long> =
        clocks.filterKeys { it != "due_bucket" && it != "due_label" }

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
            if (incoming.localScopeExcluded) {
                byPath.remove(incoming.path)
                continue
            }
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
        if (hasPending) return mergePendingNote(current, incoming)
        if (incoming.syncRev > 0L && current.syncRev > 0L && incoming.syncRev < current.syncRev) return current
        val mergedSyncRev = if (incoming.syncRev > 0L) incoming.syncRev else current.syncRev
        if (!incoming.bodyLoaded && incoming.content.isEmpty()) {
            if (incoming.syncRev > current.syncRev) {
                // Invalidate stale cached body so opening the note fetches fresh content and sync_rev.
                return incoming.copy(
                    content = "",
                    contentRev = "",
                    versions = emptyList(),
                    syncRev = incoming.syncRev,
                    bodyLoaded = false,
                )
            }
            val preservedRev = incoming.contentRev.ifBlank { current.contentRev }
            return if (current.bodyLoaded || current.content.isNotEmpty()) {
                incoming.copy(
                    content = current.content,
                    versions = current.versions,
                    syncRev = mergedSyncRev,
                    contentRev = preservedRev,
                    bodyLoaded = true,
                )
            } else {
                incoming.copy(syncRev = mergedSyncRev, contentRev = preservedRev, bodyLoaded = false)
            }
        }
        val mergedContentRev = when {
            incoming.contentRev.isNotBlank() -> incoming.contentRev
            incoming.syncRev > 0L && incoming.syncRev != current.syncRev -> ""
            else -> current.contentRev
        }
        return incoming.copy(syncRev = mergedSyncRev, contentRev = mergedContentRev, bodyLoaded = true)
    }

    private fun mergePendingNote(current: CachedNote, incoming: CachedNote): CachedNote {
        val historical = incoming.versions.filterNot { it.id == "current" }
        val mergedVersions = if (historical.isNotEmpty()) {
            val existingById = current.versions.associateBy { it.id }
            val mergedHistory = historical.map { v ->
                val prev = existingById[v.id]
                if (prev != null && prev.loaded && !v.loaded) prev else v
            }
            val currentVer = current.versions.lastOrNull { it.id == "current" }
                ?: CachedNoteVersion("current", CachedNote.LABEL_CURRENT, current.content, loaded = true)
            mergedHistory + currentVer.copy(body = current.content, loaded = true)
        } else {
            current.versions
        }
        return current.copy(
            title = incoming.title.ifBlank { current.title },
            versions = mergedVersions,
        )
    }

    fun isChatTimestampUpdated(existingUpdatedAt: String, incomingUpdatedAt: String): Boolean {
        if (incomingUpdatedAt.isBlank()) return false
        if (existingUpdatedAt.isBlank()) return true
        return compareTS(incomingUpdatedAt, existingUpdatedAt) != 0
    }

    fun mergeChats(
        local: List<CachedChat>,
        remote: List<CachedChat>,
        invalidateTimestamped: Boolean = false,
    ): List<CachedChat> {
        if (remote.isEmpty()) return local.filterNot { it.deleted }
        val localById = local.filterNot { it.deleted }.associateBy { it.id }
        val map = LinkedHashMap<String, CachedChat>()
        val deletedIds = HashSet<String>()
        for (incoming in remote) {
            if (incoming.deleted) {
                deletedIds.add(incoming.id)
                map.remove(incoming.id)
                continue
            }
            deletedIds.remove(incoming.id)
            val existing = map[incoming.id] ?: localById[incoming.id]
            map[incoming.id] = mergeSingleChat(existing, incoming, invalidateTimestamped)
        }
        for (item in local) {
            if (item.id !in map && item.id !in deletedIds && !item.deleted) {
                map[item.id] = item
            }
        }
        return map.values.toList()
    }

    private fun mergeSingleChat(
        existing: CachedChat?,
        incoming: CachedChat,
        invalidateTimestamped: Boolean,
    ): CachedChat {
        if (existing == null) return incoming
        if (incoming.messagesLoaded) {
            return existing.copy(
                title = incoming.title.ifBlank { existing.title },
                group = incoming.group.ifBlank { existing.group },
                updated = incoming.updated.ifBlank { existing.updated },
                updatedAt = incoming.updatedAt.ifBlank { existing.updatedAt },
                messages = incoming.messages,
                deleted = false,
                messagesLoaded = true,
                detailInvalidated = false,
            )
        }
        val shouldInvalidate = (invalidateTimestamped && incoming.updatedAt.isNotBlank()) ||
            isChatTimestampUpdated(existing.updatedAt, incoming.updatedAt)
        return existing.copy(
            title = incoming.title.ifBlank { existing.title },
            group = incoming.group.ifBlank { existing.group },
            updated = incoming.updated.ifBlank { existing.updated },
            updatedAt = incoming.updatedAt.ifBlank { existing.updatedAt },
            messages = if (shouldInvalidate) emptyList() else existing.messages,
            deleted = false,
            messagesLoaded = if (shouldInvalidate) false else existing.messagesLoaded,
            detailInvalidated = if (shouldInvalidate) true else existing.detailInvalidated,
        )
    }

    fun upsertChat(local: List<CachedChat>, incoming: CachedChat): List<CachedChat> {
        val active = local.filterNot { it.deleted }
        val hydrated = incoming.copy(deleted = false, messagesLoaded = true, detailInvalidated = false)
        val existing = active.firstOrNull { it.id == incoming.id } ?: return listOf(hydrated) + active
        val merged = existing.copy(
            title = incoming.title.ifBlank { existing.title },
            group = incoming.group.ifBlank { existing.group },
            updated = incoming.updated.ifBlank { existing.updated },
            updatedAt = incoming.updatedAt.ifBlank { existing.updatedAt },
            messages = incoming.messages,
            deleted = false,
            messagesLoaded = true,
            detailInvalidated = false,
        )
        return active.map { if (it.id == incoming.id) merged else it }
    }

    fun mergeDocuments(
        local: List<CachedDocument>,
        remote: List<CachedDocument>,
        sparse: Boolean = false,
    ): List<CachedDocument> {
        if (remote.isEmpty()) return local.filterNot { it.deleted }
        val localById = local.filterNot { it.deleted }.associateBy { it.id }
        val map = LinkedHashMap<String, CachedDocument>()
        val deletedIds = HashSet<String>()
        for (incoming in remote) {
            if (incoming.deleted) {
                deletedIds.add(incoming.id)
                map.remove(incoming.id)
                continue
            }
            deletedIds.remove(incoming.id)
            val existing = map[incoming.id] ?: localById[incoming.id]
            map[incoming.id] = if (existing == null) {
                normalizeNewDocument(incoming)
            } else {
                mergeSingleDocument(existing, incoming, sparse)
            }
        }
        for (item in local) {
            if (item.id !in map && item.id !in deletedIds && !item.deleted) {
                map[item.id] = item
            }
        }
        return map.values.toList()
    }

    fun upsertDocument(local: List<CachedDocument>, incoming: CachedDocument): List<CachedDocument> {
        val active = local.filterNot { it.deleted }
        val existing = active.firstOrNull { it.id == incoming.id } ?: return listOf(normalizeNewDocument(incoming)) + active
        val merged = mergeSingleDocument(existing, incoming, sparse = false)
        return active.map { if (it.id == incoming.id) merged else it }
    }

    fun normalizeNewDocument(doc: CachedDocument): CachedDocument {
        val resolvedPages = if (doc.pages > 0) doc.pages else 1
        return doc.copy(
            folder = doc.folder.ifBlank { "Inbox" },
            pages = resolvedPages,
            amount = doc.amount.ifBlank { "$resolvedPages pp" },
        )
    }

    private fun mergeSingleDocument(
        existing: CachedDocument,
        incoming: CachedDocument,
        sparse: Boolean,
    ): CachedDocument = existing.copy(
        title = incoming.title.ifBlank { existing.title },
        filename = incoming.filename.ifBlank { existing.filename },
        folder = incoming.folder.ifBlank { existing.folder },
        date = if (sparse) existing.date.ifBlank { incoming.date } else incoming.date.ifBlank { existing.date },
        amount = incoming.amount.ifBlank { existing.amount },
        pages = if (incoming.pages > 0) incoming.pages else existing.pages,
        summary = incoming.summary.ifBlank { existing.summary },
        lineItems = incoming.lineItems.ifEmpty { existing.lineItems },
        deleted = false,
    )

    fun normalizeDueBucket(raw: String): String = when (raw) {
        "", "today", "tomorrow", "week", "none" -> raw
        "upcoming" -> "week"
        "overdue" -> "today"
        else -> "none"
    }

    private val ISO_DATE_REGEX = Regex("""^\d{4}-\d{2}-\d{2}$""")

    fun todoPayload(todo: CachedTodo): JsonObject = buildJsonObject {
        put("id", todo.id)
        put("title", todo.title)
        put("done", todo.done)
        val bucket = normalizeDueBucket(todo.bucket)
        put("due_bucket", bucket)
        if (bucket == "none") {
            put("due_date", "")
        } else {
            val isoDue = todo.due.trim().takeIf { ISO_DATE_REGEX.matches(it) }.orEmpty()
            if (isoDue.isNotEmpty()) put("due_date", isoDue)
        }
        put("list_name", todo.listName)
        put("sort_key", todo.sortKey)
        put("subtasks", encodeSubtasks(todo.steps))
    }

    fun todoPatchPayload(existing: CachedTodo?, updated: CachedTodo): JsonObject {
        if (existing == null) return todoPayload(updated)
        return buildJsonObject {
            if (existing.title != updated.title) put("title", updated.title)
            if (existing.done != updated.done) put("done", updated.done)
            val existingBucket = normalizeDueBucket(existing.bucket)
            val updatedBucket = normalizeDueBucket(updated.bucket)
            if (existing.due != updated.due || existingBucket != updatedBucket) {
                put("due_bucket", updatedBucket)
                if (updatedBucket == "none") {
                    put("due_date", "")
                } else {
                    val isoDue = updated.due.trim().takeIf { ISO_DATE_REGEX.matches(it) }.orEmpty()
                    if (isoDue.isNotEmpty()) put("due_date", isoDue)
                }
            }
            if (existing.listName != updated.listName) put("list_name", updated.listName)
            if (existing.steps.map { it.text to it.done } != updated.steps.map { it.text to it.done }) {
                put("subtasks", encodeSubtasks(updated.steps))
            }
        }
    }

    fun dropLocalScopeOutboxOps(
        outbox: List<SyncOperation>,
        deltaTodos: List<CachedTodo>,
        deltaNotes: List<CachedNote>,
        existingNotes: List<CachedNote>,
    ): List<SyncOperation> {
        val excludedTodoIds = deltaTodos.filter { it.isLocalScopeExcluded() }.map { it.id }.toSet()
        val excludedNoteKeys = HashSet<String>()
        for (n in deltaNotes) {
            if (n.localScopeExcluded) {
                excludedNoteKeys.add(n.path)
                excludedNoteKeys.add(n.id)
            }
        }
        if (excludedNoteKeys.isNotEmpty()) {
            for (existing in existingNotes) {
                if (existing.path in excludedNoteKeys || existing.id in excludedNoteKeys) {
                    excludedNoteKeys.add(existing.path)
                    excludedNoteKeys.add(existing.id)
                }
            }
        }
        if (excludedTodoIds.isEmpty() && excludedNoteKeys.isEmpty()) return outbox
        return outbox.filterNot { op ->
            (op.kind.startsWith("todo.") && op.entityId in excludedTodoIds) ||
                (op.kind == SyncOpKind.NOTE_SAVE && op.entityId in excludedNoteKeys)
        }
    }

    /**
     * Drops a cached note. Unless the note left through the local scope, a note with a queued
     * save stays, so the user's text reaches the server (conflict copy or recreate).
     */
    fun evictNoteAndOutbox(cur: WorkspaceSnapshot, pathOrId: String, localScopeExcluded: Boolean = false): WorkspaceSnapshot {
        val keys = SyncQuarantineScrubber.collectEvictedNoteKeys(cur.notes, setOf(pathOrId))
        fun forNote(kind: String, entityId: String) = kind == SyncOpKind.NOTE_SAVE &&
            (entityId in keys || SyncQuarantineScrubber.normalizeNoteKey(entityId) in keys)
        if (!localScopeExcluded && cur.outbox.any { forNote(it.kind, it.entityId) }) return cur
        return cur.copy(
            notes = cur.notes.filterNot { n -> n.path in keys || n.id in keys },
            outbox = cur.outbox.filterNot { forNote(it.kind, it.entityId) },
            quarantinedOps = cur.quarantinedOps.filterNot { forNote(it.kind, it.entityId) },
            drafts = if (localScopeExcluded) SyncDrafts.dropLocalScoped(cur.drafts, keys, emptySet()) else cur.drafts,
            conflictNotices = SyncQuarantineScrubber.filterEvictedConflicts(cur.conflictNotices, keys),
        )
    }

    private fun encodeSubtasks(steps: List<CachedTodoStep>): JsonArray = JsonArray(
        steps.map { step ->
            buildJsonObject {
                put("text", step.text)
                put("done", step.done)
            }
        },
    )
}
