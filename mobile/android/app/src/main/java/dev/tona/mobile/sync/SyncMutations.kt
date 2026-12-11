// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.TodoItem
import kotlinx.serialization.json.buildJsonObject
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
        val keys = FractionalIndex.initial(todos.size)
        val cachedTodos = todos.mapIndexed { idx, t ->
            val key = if (FractionalIndex.isValidKey(t.sortKey)) t.sortKey else keys[idx]
            CachedTodo.fromTodoItem(t.copy(sortKey = key))
        }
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
        val keys = FractionalIndex.initial(todos.size)
        val remoteTodos = todos.mapIndexed { idx, t ->
            val validKey = when {
                FractionalIndex.isValidKey(t.sortKey) -> t.sortKey
                existingById[t.id] != null -> existingById.getValue(t.id).sortKey
                else -> keys[idx]
            }
            CachedTodo.fromTodoItem(t.copy(sortKey = validKey))
        }
        val pendingTodoIds = cur.outbox.filter { it.kind.startsWith("todo.") }.map { it.entityId }.toSet()
        val pendingNotePaths = cur.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
        return cur.copy(
            todos = SyncMerge.mergeTodos(cur.todos, remoteTodos, pendingTodoIds),
            notes = SyncMerge.mergeNotes(cur.notes, notes.map { CachedNote.fromNoteItem(it, now) }, pendingNotePaths),
            documents = SyncMerge.mergeById(cur.documents, documents.map { CachedDocument.fromDocumentItem(it) }, { it.id }, { it.deleted }),
            chats = SyncMerge.mergeById(cur.chats, chats.map { CachedChat.fromChatThread(it) }, { it.id }, { it.deleted }),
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
        val firstKey = cur.todos.filter { it.deletedAt == null }.minOfOrNull { it.sortKey }
        val sortKey = FractionalIndex.between(null, firstKey)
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

    fun patchTodo(cur: WorkspaceSnapshot, item: TodoItem, now: Long): Pair<WorkspaceSnapshot, TodoItem> {
        val existing = cur.todos.firstOrNull { it.id == item.id }
        val normalizedBucket = SyncMerge.normalizeDueBucket(item.bucket)
        val existingNormalizedBucket = existing?.let { SyncMerge.normalizeDueBucket(it.bucket) }
        val clocks = (existing?.fieldClocks ?: item.fieldClocks).toMutableMap()
        val titleChanged = existing == null || existing.title != item.title
        val doneChanged = existing == null || existing.done != item.done
        val resolvedDue = if (normalizedBucket == "none") "" else item.due
        val dueChanged = existing == null || existing.due != resolvedDue || existingNormalizedBucket != normalizedBucket
        val listChanged = existing == null || existing.listName != item.listName
        val stepsChanged = existing == null || existing.steps.map { it.text to it.done } != item.steps.map { it.text to it.done }
        if (titleChanged) clocks["title"] = now
        if (doneChanged) clocks["done"] = now
        if (dueChanged) clocks["due_date"] = now
        if (listChanged) clocks["list_name"] = now
        if (stepsChanged) clocks["subtasks"] = now
        val effectiveBucket = if (existing == null || dueChanged) normalizedBucket else existing.bucket
        val cached = CachedTodo.fromTodoItem(item.copy(bucket = effectiveBucket, due = resolvedDue)).copy(
            sortKey = existing?.sortKey ?: item.sortKey,
            fieldClocks = clocks,
        )
        val payload = SyncMerge.todoPatchPayload(existing, cached)
        if (existing != null && payload.isEmpty()) {
            val isPending = cur.outbox.any { it.entityId == existing.id && it.kind.startsWith("todo.") }
            return cur to existing.toTodoItem(pendingSync = isPending)
        }
        val op = SyncOperation(
            opId = UuidV7.generate(now),
            kind = SyncOpKind.TODO_PATCH,
            entityId = item.id,
            timestampMs = now,
            payload = payload,
        )
        val next = cur.copy(
            todos = cur.todos.map { if (it.id == item.id) cached else it },
            outbox = cur.outbox + op,
        )
        return next to cached.toTodoItem(pendingSync = true)
    }

    fun saveNote(
        cur: WorkspaceSnapshot,
        note: NoteItem,
        body: String,
        versionIndex: Int,
        now: Long,
    ): WorkspaceSnapshot {
        val existing = cur.notes.firstOrNull { it.id == note.id || it.path == note.path }
        val resolvedSyncRev = if (note.syncRev > 0L) note.syncRev else (existing?.syncRev ?: 0L)
        val resolvedContentRev = note.rev.ifBlank { existing?.contentRev.orEmpty() }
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
                    listOf(CachedNoteVersion("current", CachedNote.LABEL_CURRENT, body))
                } else {
                    cached.versions.mapIndexed { idx, v -> if (idx == versionIndex) v.copy(body = body) else v }
                }
                cached.copy(
                    content = body,
                    syncRev = resolvedSyncRev,
                    contentRev = resolvedContentRev,
                    updatedAt = now,
                    updatedLabel = CachedNote.LABEL_JUST_NOW,
                    versions = versions,
                    deleted = false,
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
                    versions = listOf(CachedNoteVersion("current", CachedNote.LABEL_CURRENT, body)),
                ),
            ) + nextNotes
        }
        return cur.copy(notes = finalNotes, outbox = cur.outbox + op)
    }

    internal data class PushBatchOutcome(
        val snapshot: WorkspaceSnapshot,
        val settledIds: Set<String>,
        val conflicts: List<String>,
        val rejectedNotices: List<String>,
    )

    fun applyPushBatch(
        cur: WorkspaceSnapshot,
        batch: List<SyncOperation>,
        resp: SyncPushResponse,
        now: Long,
    ): PushBatchOutcome {
        val opById = batch.associateBy { it.opId }
        val settledIds = resp.results.filter { it.status in SETTLED_STATUSES }.map { it.opId }.toSet()
        val conflicts = resp.results.mapNotNull { it.conflictCopyPath?.takeIf { p -> p.isNotBlank() } }
        val acceptedNoteRevs = LinkedHashMap<String, Long>()
        val newlyQuarantined = mutableListOf<QuarantinedSyncOp>()
        for (res in resp.results) {
            val op = opById[res.opId] ?: continue
            if (op.kind == SyncOpKind.NOTE_SAVE && res.status in ACCEPTED_STATUSES && res.rev > 0L) {
                acceptedNoteRevs[op.entityId] = res.rev
            } else if (res.status == STATUS_REJECTED) {
                newlyQuarantined.add(
                    QuarantinedSyncOp(
                        opId = op.opId,
                        kind = op.kind,
                        entityId = op.entityId,
                        error = res.error.orEmpty(),
                        quarantinedAtMs = now,
                    ),
                )
            }
        }
        val updatedNotes = if (acceptedNoteRevs.isEmpty()) {
            cur.notes
        } else {
            cur.notes.map { n ->
                val newRev = acceptedNoteRevs[n.path] ?: acceptedNoteRevs[n.id]
                if (newRev != null) n.copy(syncRev = newRev) else n
            }
        }
        val quarantined = (cur.quarantinedOps + newlyQuarantined).takeLast(MAX_QUARANTINED_OPS)
        val notices = newlyQuarantined.map { q ->
            val reason = q.error.ifBlank { "rejected" }
            "${q.kind} (${q.entityId}): $reason"
        }
        val next = cur.copy(
            notes = updatedNotes,
            outbox = cur.outbox.filterNot { it.opId in settledIds },
            quarantinedOps = quarantined,
        )
        return PushBatchOutcome(next, settledIds, conflicts, notices)
    }

    fun quarantineOp(
        cur: WorkspaceSnapshot,
        op: SyncOperation,
        reason: String,
        now: Long,
    ): Pair<WorkspaceSnapshot, String> {
        val cleanReason = reason.ifBlank { "rejected" }
        val entry = QuarantinedSyncOp(
            opId = op.opId,
            kind = op.kind,
            entityId = op.entityId,
            error = cleanReason,
            quarantinedAtMs = now,
        )
        val next = cur.copy(
            outbox = cur.outbox.filterNot { it.opId == op.opId },
            quarantinedOps = (cur.quarantinedOps + entry).takeLast(MAX_QUARANTINED_OPS),
        )
        return next to "${op.kind} (${op.entityId}): $cleanReason"
    }

    fun quarantineUpload(
        cur: WorkspaceSnapshot,
        upload: PendingUpload,
        reason: String,
        now: Long,
    ): Pair<WorkspaceSnapshot, String> {
        val cleanReason = reason.ifBlank { "rejected" }
        val entry = QuarantinedSyncOp(
            opId = upload.id,
            kind = UPLOAD_KIND,
            entityId = upload.filename,
            error = cleanReason,
            quarantinedAtMs = now,
        )
        val next = cur.copy(
            pendingUploads = cur.pendingUploads.filterNot { it.id == upload.id },
            quarantinedOps = (cur.quarantinedOps + entry).takeLast(MAX_QUARANTINED_OPS),
        )
        return next to "$UPLOAD_KIND (${upload.filename}): $cleanReason"
    }

    fun applyDelta(cur: WorkspaceSnapshot, delta: SyncDeltaResponse): WorkspaceSnapshot {
        val pendingTodoIds = cur.outbox.filter { it.kind.startsWith("todo.") }.map { it.entityId }.toSet()
        val pendingNotePaths = cur.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
        if (delta.reset) {
            val pendingTodos = cur.todos.filter { it.id in pendingTodoIds }
            val pendingNotes = cur.notes.filter { it.path in pendingNotePaths || it.id in pendingNotePaths }
            return cur.copy(
                syncCursor = delta.cursor,
                syncEpoch = delta.epoch,
                todos = SyncMerge.mergeTodos(pendingTodos, delta.todos, pendingTodoIds),
                notes = SyncMerge.mergeNotes(pendingNotes, delta.notes, pendingNotePaths),
                documents = delta.documents.filterNot { it.deleted },
                chats = delta.chats.filterNot { it.deleted },
            )
        }
        return cur.copy(
            syncCursor = maxOf(cur.syncCursor, delta.cursor),
            syncEpoch = delta.epoch.ifBlank { cur.syncEpoch },
            todos = SyncMerge.mergeTodos(cur.todos, delta.todos, pendingTodoIds),
            notes = SyncMerge.mergeNotes(cur.notes, delta.notes, pendingNotePaths),
            documents = SyncMerge.mergeById(cur.documents, delta.documents, { it.id }, { it.deleted }),
            chats = SyncMerge.mergeById(cur.chats, delta.chats, { it.id }, { it.deleted }),
        )
    }

    private const val STATUS_REJECTED = "rejected"
    private const val UPLOAD_KIND = "document.upload"
    private val ACCEPTED_STATUSES = setOf("applied", "duplicate", "ok")
    private val SETTLED_STATUSES = setOf("applied", "duplicate", "ok", "conflict_copy", STATUS_REJECTED)
    private const val MAX_QUARANTINED_OPS = 50
}
