// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoStep
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.put

/**
 * Pure snapshot transformation helpers for [SyncEngine] mutations and remote merges.
 */
internal object SyncMutations {
    fun seedSnapshot(
        cur: WorkspaceSnapshot,
        todos: List<TodoItem>,
        notes: List<NoteItem>,
        documents: List<DocumentItem>,
        chats: List<ChatThread>,
        now: Long,
    ): WorkspaceSnapshot {
        val cachedTodos = TodoSortKeyRebalancer.assignDistinctSortKeys(todos)
        return cur.copy(
            todos = cachedTodos,
            notes = notes.map { CachedNote.fromNoteItem(it, now) },
            documents = documents.map { CachedDocument.fromDocumentItem(it) },
            chats = chats.map { CachedChat.fromChatThread(it) },
        )
    }

    fun mergeRemoteSnapshot(
        cur: WorkspaceSnapshot,
        todos: List<TodoItem>,
        notes: List<NoteItem>,
        documents: List<DocumentItem>,
        chats: List<ChatThread>,
        now: Long,
    ): WorkspaceSnapshot {
        val existingById = cur.todos.associateBy { it.id }
        val remoteTodos = TodoSortKeyRebalancer.assignDistinctSortKeys(todos, existingById)
        val pendingTodoIds = cur.outbox.filter { it.kind.startsWith("todo.") }.map { it.entityId }.toSet()
        val pendingNotePaths = cur.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
        return cur.copy(
            todos = SyncMerge.mergeTodos(cur.todos, remoteTodos, pendingTodoIds),
            notes = SyncMerge.mergeNotes(cur.notes, notes.map { CachedNote.fromNoteItem(it, now) }, pendingNotePaths),
            documents = SyncMerge.mergeDocuments(
                cur.documents,
                documents.map { CachedDocument.fromDocumentItem(it) },
                sparse = false,
            ),
            chats = SyncMerge.mergeChats(cur.chats, chats.map { CachedChat.fromChatThread(it) }),
        )
    }

    fun upsertTodo(
        cur: WorkspaceSnapshot,
        title: String,
        bucket: String,
        due: String,
        listName: String,
        now: Long,
    ): Pair<WorkspaceSnapshot, TodoItem> {
        val id = UuidV7.generate(now)
        val normalizedBucket = SyncMerge.normalizeDueBucket(bucket)
        val firstKey = cur.todos
            .asSequence()
            .filter { it.deletedAt == null && FractionalIndex.isValidKey(it.sortKey) && it.sortKey.any { ch -> ch != '0' } }
            .map { it.sortKey }
            .minOrNull()
        val sortKey = runCatching { FractionalIndex.between(null, firstKey) }
            .getOrElse { FractionalIndex.between(null, null) }
        val clocks = mapOf(
            "title" to now,
            "done" to now,
            "due_date" to now,
            "list_name" to now,
            "sort_key" to now,
            "subtasks" to now,
        )
        val todo = CachedTodo(
            id = id,
            title = title,
            done = false,
            bucket = normalizedBucket,
            due = due,
            listName = listName,
            sortKey = sortKey,
            fieldClocks = clocks,
        )
        val op = SyncOperation(
            opId = UuidV7.generate(now),
            kind = SyncOpKind.TODO_UPSERT,
            entityId = id,
            timestampMs = now,
            payload = SyncMerge.todoPayload(todo),
        )
        val next = cur.copy(todos = listOf(todo) + cur.todos.filterNot { it.id == id }, outbox = cur.outbox + op)
        return next to todo.toTodoItem(pendingSync = true)
    }

    fun patchTodoFields(cur: WorkspaceSnapshot, id: String, patch: TodoFieldPatch, now: Long): Pair<WorkspaceSnapshot, TodoItem?> {
        val existing = cur.todos.firstOrNull { it.id == id && it.deletedAt == null } ?: return cur to null
        val hasDue = patch.due != null || patch.bucket != null
        val nextBucket = if (hasDue) SyncMerge.normalizeDueBucket(patch.bucket ?: existing.bucket) else existing.bucket
        val nextDue = if (hasDue) (if (nextBucket == "none") "" else (patch.due ?: existing.due)) else existing.due
        val mergedItem = existing.toTodoItem().copy(
            title = patch.title ?: existing.title,
            done = patch.done ?: existing.done,
            bucket = nextBucket,
            due = nextDue,
            listName = patch.listName ?: existing.listName,
            steps = resolvePatchedSteps(existing.steps, patch),
        )
        return patchTodo(cur, mergedItem, now)
    }

    private fun resolvePatchedSteps(existing: List<CachedTodoStep>, patch: TodoFieldPatch): List<TodoStep> {
        val base = (patch.steps ?: existing.map { TodoStep(it.text, it.done) }).toMutableList()
        val toggleIdx = patch.toggleStepIndex
        if (toggleIdx != null && toggleIdx in base.indices) base[toggleIdx] = base[toggleIdx].copy(done = !base[toggleIdx].done)
        val appendText = patch.appendStepText?.trim()
        if (!appendText.isNullOrEmpty()) base.add(TodoStep(appendText, false))
        return base
    }

    fun patchTodo(cur: WorkspaceSnapshot, item: TodoItem, now: Long): Pair<WorkspaceSnapshot, TodoItem> {
        val existing = cur.todos.firstOrNull { it.id == item.id && it.deletedAt == null }
            ?: return cur to item
        val normalizedBucket = SyncMerge.normalizeDueBucket(item.bucket)
        val existingNormalizedBucket = SyncMerge.normalizeDueBucket(existing.bucket)
        val clocks = existing.fieldClocks.toMutableMap()
        val resolvedDue = if (normalizedBucket == "none") "" else item.due
        val dueChanged = existing.due != resolvedDue || existingNormalizedBucket != normalizedBucket
        if (existing.title != item.title) clocks["title"] = now
        if (existing.done != item.done) clocks["done"] = now
        if (dueChanged) clocks["due_date"] = now
        if (existing.listName != item.listName) clocks["list_name"] = now
        if (existing.steps.map { it.text to it.done } != item.steps.map { it.text to it.done }) clocks["subtasks"] = now
        val effectiveBucket = if (dueChanged) normalizedBucket else existing.bucket
        val cached = CachedTodo.fromTodoItem(item.copy(bucket = effectiveBucket, due = resolvedDue)).copy(
            sortKey = existing.sortKey,
            fieldClocks = clocks,
        )
        val payload = SyncMerge.todoPatchPayload(existing, cached)
        if (payload.isEmpty()) {
            val isPending = cur.outbox.any { it.entityId == existing.id && it.kind.startsWith("todo.") }
            return cur to existing.toTodoItem(pendingSync = isPending)
        }
        val op = SyncOperation(UuidV7.generate(now), SyncOpKind.TODO_PATCH, item.id, now, payload = payload)
        val next = cur.copy(todos = cur.todos.map { if (it.id == item.id) cached else it }, outbox = cur.outbox + op)
        return next to cached.toTodoItem(pendingSync = true)
    }

    fun saveNote(
        cur: WorkspaceSnapshot,
        req: NoteSaveRequest,
        now: Long,
        inFlightOpIds: Set<String> = emptySet(),
    ): WorkspaceSnapshot {
        val note = req.note
        val body = req.body
        val existing = cur.notes.firstOrNull { it.id == note.id || it.path == note.path }
        val pendingOp = cur.outbox.firstOrNull {
            it.kind == SyncOpKind.NOTE_SAVE && it.entityId == note.path && it.opId !in inFlightOpIds
        } ?: cur.outbox.firstOrNull { it.kind == SyncOpKind.NOTE_SAVE && it.entityId == note.path }
        val resolvedSyncRev = when {
            pendingOp != null -> pendingOp.baseRev
            req.baseSyncRev != null -> req.baseSyncRev
            note.syncRev > 0L -> note.syncRev
            else -> existing?.syncRev ?: 0L
        }
        val resolvedContentRev = when {
            pendingOp != null -> (pendingOp.payload["content_rev"] as? JsonPrimitive)?.contentOrNull.orEmpty()
            req.baseContentRev != null -> req.baseContentRev
            else -> note.rev.ifBlank { existing?.contentRev.orEmpty() }
        }
        val op = SyncOperation(
            opId = UuidV7.generate(now),
            kind = SyncOpKind.NOTE_SAVE,
            entityId = note.path,
            timestampMs = now,
            baseRev = resolvedSyncRev,
            payload = buildJsonObject {
                put("path", note.path)
                put("text", body)
                if (resolvedContentRev.isNotBlank()) put("content_rev", resolvedContentRev)
            },
        )
        val nextNotes = cur.notes.map { cached ->
            if (cached.id != note.id && cached.path != note.path) {
                cached
            } else {
                val versions = if (cached.versions.isEmpty()) {
                    listOf(CachedNoteVersion("current", CachedNote.LABEL_CURRENT, body, loaded = true))
                } else {
                    val targetIdx = cached.versions.indexOfLast { it.id == "current" }.takeIf { it >= 0 } ?: cached.versions.lastIndex
                    cached.versions.mapIndexed { idx, v -> if (idx == targetIdx) v.copy(body = body, loaded = true) else v }
                }
                cached.copy(
                    content = body,
                    syncRev = resolvedSyncRev,
                    contentRev = resolvedContentRev,
                    updatedAt = now,
                    updatedLabel = CachedNote.LABEL_JUST_NOW,
                    versions = versions,
                    deleted = false,
                    bodyLoaded = true,
                )
            }
        }
        val finalNotes = if (nextNotes.any { it.id == note.id || it.path == note.path }) {
            nextNotes
        } else {
            listOf(
                CachedNote(
                    id = note.id,
                    path = note.path,
                    title = note.title,
                    content = body,
                    syncRev = resolvedSyncRev,
                    contentRev = resolvedContentRev,
                    updatedAt = now,
                    updatedLabel = CachedNote.LABEL_JUST_NOW,
                    versions = listOf(CachedNoteVersion("current", CachedNote.LABEL_CURRENT, body, loaded = true)),
                    bodyLoaded = true,
                ),
            ) + nextNotes
        }
        return cur.copy(notes = finalNotes, outbox = coalesceNoteSaveOp(cur.outbox, op, inFlightOpIds))
    }

    /**
     * Coalesces repeated offline saves for the same note into one queued outbox entry while leaving
     * any in-flight push untouched so a concurrent edit is appended and later rebased on server rev.
     */
    private fun coalesceNoteSaveOp(
        outbox: List<SyncOperation>,
        op: SyncOperation,
        inFlightOpIds: Set<String> = emptySet(),
    ): List<SyncOperation> {
        val firstIdx = outbox.indexOfFirst {
            it.kind == SyncOpKind.NOTE_SAVE && it.entityId == op.entityId && it.opId !in inFlightOpIds
        }
        if (firstIdx < 0) return outbox + op
        return outbox.mapIndexedNotNull { idx, existingOp ->
            when {
                idx == firstIdx -> op
                existingOp.kind == SyncOpKind.NOTE_SAVE &&
                    existingOp.entityId == op.entityId &&
                    existingOp.opId !in inFlightOpIds -> null
                else -> existingOp
            }
        }
    }

    internal data class PushBatchOutcome(
        val snapshot: WorkspaceSnapshot,
        val settledIds: Set<String>,
        val conflicts: List<String>,
        val rejectedNotices: List<String>,
    )

    private class PushBatchAccumulator(
        val pendingNotePaths: Set<String>,
        val now: Long,
    ) {
        val acceptedNoteRevs = LinkedHashMap<String, Long>()
        val conflictedNotePaths = LinkedHashSet<String>()
        val newlyQuarantined = mutableListOf<QuarantinedSyncOp>()
    }

    fun applyPushBatch(
        cur: WorkspaceSnapshot,
        batch: List<SyncOperation>,
        resp: SyncPushResponse,
        now: Long,
    ): PushBatchOutcome {
        val opById = batch.associateBy { it.opId }
        val settledIds = resp.results.filter { it.status in SETTLED_STATUSES }.map { it.opId }.toSet()
        val remainingOutbox = cur.outbox.filterNot { it.opId in settledIds }
        val pendingNotePaths = remainingOutbox
            .filter { it.kind == SyncOpKind.NOTE_SAVE }
            .map { it.entityId }
            .toSet()
        val conflicts = resp.results.mapNotNull { it.conflictCopyPath?.takeIf { p -> p.isNotBlank() } }
        val acc = PushBatchAccumulator(pendingNotePaths, now)
        for (res in resp.results) {
            val op = opById[res.opId] ?: continue
            recordPushResult(op, res, acc)
        }
        val rebasedOutbox = rebasePendingNoteSaves(remainingOutbox, acc.acceptedNoteRevs)
        val updatedNotes = applyNotePushOutcomes(cur.notes, acc.acceptedNoteRevs, acc.conflictedNotePaths)
        val quarantined = (cur.quarantinedOps + acc.newlyQuarantined).takeLast(MAX_QUARANTINED_OPS)
        val notices = acc.newlyQuarantined.map { q ->
            val reason = q.error.ifBlank { "rejected" }
            "${q.kind} (${q.entityId}): $reason"
        }
        val next = cur.copy(
            notes = updatedNotes,
            outbox = rebasedOutbox,
            quarantinedOps = quarantined,
        )
        return PushBatchOutcome(next, settledIds, conflicts, notices)
    }

    private fun rebasePendingNoteSaves(
        outbox: List<SyncOperation>,
        acceptedNoteRevs: Map<String, Long>,
    ): List<SyncOperation> {
        if (acceptedNoteRevs.isEmpty()) return outbox
        return outbox.map { op ->
            val newRev = if (op.kind == SyncOpKind.NOTE_SAVE) acceptedNoteRevs[op.entityId] else null
            if (newRev == null) {
                op
            } else {
                val payload = buildJsonObject { op.payload.forEach { (k, v) -> if (k != "content_rev") put(k, v) } }
                op.copy(baseRev = newRev, payload = payload)
            }
        }
    }

    private fun recordPushResult(
        op: SyncOperation,
        res: SyncPushOpResult,
        acc: PushBatchAccumulator,
    ) {
        val isConflictCopy = res.status == STATUS_CONFLICT_COPY ||
            (res.status in ACCEPTED_STATUSES && !res.conflictCopyPath.isNullOrBlank())
        if (op.kind == SyncOpKind.NOTE_SAVE && isConflictCopy) {
            if (op.entityId !in acc.pendingNotePaths) {
                acc.acceptedNoteRevs.remove(op.entityId)
                acc.conflictedNotePaths.add(op.entityId)
            }
            return
        }
        if (op.kind == SyncOpKind.NOTE_SAVE && res.status in ACCEPTED_STATUSES) {
            acc.conflictedNotePaths.remove(op.entityId)
            if (res.rev > 0L) acc.acceptedNoteRevs[op.entityId] = res.rev
            return
        }
        if (res.status == STATUS_REJECTED) {
            acc.newlyQuarantined.add(
                QuarantinedSyncOp(op.opId, op.kind, op.entityId, res.error.orEmpty(), acc.now),
            )
        }
    }

    private fun applyNotePushOutcomes(
        notes: List<CachedNote>,
        acceptedNoteRevs: Map<String, Long>,
        conflictedNotePaths: Set<String>,
    ): List<CachedNote> {
        if (acceptedNoteRevs.isEmpty() && conflictedNotePaths.isEmpty()) return notes
        return notes.map { n ->
            if (n.path in conflictedNotePaths || n.id in conflictedNotePaths) {
                // Rejected client draft was preserved as a conflict copy; invalidate local text and
                // rev so opening or pulling the note fetches the server's authoritative revision.
                n.copy(content = "", syncRev = 0L, contentRev = "", versions = emptyList(), bodyLoaded = false)
            } else {
                val newRev = acceptedNoteRevs[n.path] ?: acceptedNoteRevs[n.id]
                if (newRev != null && newRev != n.syncRev) n.copy(syncRev = newRev, contentRev = "") else n
            }
        }
    }

    fun quarantineOp(cur: WorkspaceSnapshot, op: SyncOperation, reason: String, now: Long): Pair<WorkspaceSnapshot, String> {
        val cleanReason = reason.ifBlank { "rejected" }
        val entry = QuarantinedSyncOp(op.opId, op.kind, op.entityId, cleanReason, now)
        val next = cur.copy(
            outbox = cur.outbox.filterNot { it.opId == op.opId },
            quarantinedOps = (cur.quarantinedOps + entry).takeLast(MAX_QUARANTINED_OPS),
        )
        return next to "${op.kind} (${op.entityId}): $cleanReason"
    }

    fun quarantineUpload(cur: WorkspaceSnapshot, upload: PendingUpload, reason: String, now: Long): Pair<WorkspaceSnapshot, String> {
        val cleanReason = reason.ifBlank { "rejected" }
        val entry = QuarantinedSyncOp(upload.id, UPLOAD_KIND, upload.filename, cleanReason, now)
        val next = cur.copy(
            pendingUploads = cur.pendingUploads.filterNot { it.id == upload.id },
            quarantinedOps = (cur.quarantinedOps + entry).takeLast(MAX_QUARANTINED_OPS),
        )
        return next to "$UPLOAD_KIND (${upload.filename}): $cleanReason"
    }

    fun applyDelta(cur: WorkspaceSnapshot, delta: SyncDeltaResponse): WorkspaceSnapshot {
        val outbox = SyncMerge.dropLocalScopeOutboxOps(cur.outbox, delta.todos, delta.notes, cur.notes)
        val pendingTodoIds = outbox.filter { it.kind.startsWith("todo.") }.map { it.entityId }.toSet()
        val pendingNotePaths = outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
        if (delta.reset) {
            val pendingTodos = cur.todos.filter { it.id in pendingTodoIds }
            val pendingNotes = cur.notes.filter { it.path in pendingNotePaths || it.id in pendingNotePaths }
            return cur.copy(
                syncCursor = delta.cursor,
                syncEpoch = delta.epoch,
                todos = SyncMerge.mergeTodos(pendingTodos, delta.todos, pendingTodoIds),
                notes = SyncMerge.mergeNotes(pendingNotes, delta.notes, pendingNotePaths),
                documents = delta.documents.filterNot { it.deleted }.map { SyncMerge.normalizeNewDocument(it) },
                chats = delta.chats.filterNot { it.deleted },
                outbox = outbox,
            )
        }
        return cur.copy(
            syncCursor = maxOf(cur.syncCursor, delta.cursor),
            syncEpoch = delta.epoch.ifBlank { cur.syncEpoch },
            todos = SyncMerge.mergeTodos(cur.todos, delta.todos, pendingTodoIds),
            notes = SyncMerge.mergeNotes(cur.notes, delta.notes, pendingNotePaths),
            documents = SyncMerge.mergeDocuments(cur.documents, delta.documents, sparse = true),
            chats = SyncMerge.mergeChats(cur.chats, delta.chats),
            outbox = outbox,
        )
    }

    fun toggleTodo(cur: WorkspaceSnapshot, id: String, now: Long): Pair<WorkspaceSnapshot, TodoItem?> {
        val current = cur.todos.firstOrNull { it.id == id && it.deletedAt == null } ?: return cur to null
        val updated = current.copy(done = !current.done, fieldClocks = current.fieldClocks + ("done" to now))
        val op = SyncOperation(
            opId = UuidV7.generate(now),
            kind = SyncOpKind.TODO_PATCH,
            entityId = id,
            timestampMs = now,
            payload = buildJsonObject { put("done", updated.done); put("field_clock", now) },
        )
        return cur.copy(todos = cur.todos.map { if (it.id == id) updated else it }, outbox = cur.outbox + op) to
            updated.toTodoItem(pendingSync = true)
    }

    fun deleteTodo(cur: WorkspaceSnapshot, id: String, now: Long): Pair<WorkspaceSnapshot, Unit> {
        val existing = cur.todos.firstOrNull { it.id == id && it.deletedAt == null } ?: return cur to Unit
        val tombstoned = existing.copy(deletedAt = now, fieldClocks = existing.fieldClocks + ("deleted_at" to now))
        val op = SyncOperation(
            opId = UuidV7.generate(now),
            kind = SyncOpKind.TODO_DELETE,
            entityId = id,
            timestampMs = now,
            payload = buildJsonObject { put("deleted_at", now) },
        )
        return cur.copy(todos = cur.todos.map { if (it.id == id) tombstoned else it }, outbox = cur.outbox + op) to Unit
    }

    fun reorderTodo(
        cur: WorkspaceSnapshot,
        id: String,
        prevId: String?,
        nextId: String?,
        now: Long,
    ): Pair<WorkspaceSnapshot, String?> {
        val active = SyncMerge.sortTodos(cur.todos.filter { it.deletedAt == null })
        val target = active.firstOrNull { it.id == id } ?: return cur to null
        val prevKey = prevId?.let { pid -> active.firstOrNull { it.id == pid }?.sortKey }
        val nextKey = nextId?.let { nid -> active.firstOrNull { it.id == nid }?.sortKey }
        val directKey = runCatching { FractionalIndex.between(prevKey, nextKey) }.getOrNull()
        val updatedById = LinkedHashMap<String, CachedTodo>()
        val newSortKey = if (directKey != null) {
            directKey
        } else {
            val plan = TodoSortKeyRebalancer.rebalanceForReorder(active, id, prevId, nextId, now)
            plan.updatedTodos.forEach { updatedById[it.id] = it }
            plan.targetSortKey
        }
        updatedById[id] = target.copy(sortKey = newSortKey, fieldClocks = target.fieldClocks + ("sort_key" to now))
        val ops = updatedById.values.map { item ->
            SyncOperation(
                opId = UuidV7.generate(now),
                kind = SyncOpKind.TODO_REORDER,
                entityId = item.id,
                timestampMs = now,
                payload = buildJsonObject {
                    put("sort_key", item.sortKey)
                    put("field_clock", now)
                },
            )
        }
        val nextList = SyncMerge.sortTodos(cur.todos.map { updatedById[it.id] ?: it })
        return cur.copy(todos = nextList, outbox = cur.outbox + ops) to newSortKey
    }

    private const val STATUS_CONFLICT_COPY = "conflict_copy"
    private const val STATUS_REJECTED = "rejected"
    private const val UPLOAD_KIND = "document.upload"
    private val ACCEPTED_STATUSES = setOf("applied", "duplicate", "ok")
    private val SETTLED_STATUSES = setOf("applied", "duplicate", "ok", STATUS_CONFLICT_COPY, STATUS_REJECTED)
    private const val MAX_QUARANTINED_OPS = 50
}
