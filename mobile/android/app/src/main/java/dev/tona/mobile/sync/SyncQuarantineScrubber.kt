// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

/**
 * Scrubs quarantined operations, note conflict notices, and rejected status notices when entities
 * are deleted, reclassified to local scope, or dropped during a reset snapshot or REST refresh.
 */
internal object SyncQuarantineScrubber {
    fun normalizeNoteKey(pathOrId: String): String = pathOrId.substringBefore('#').trim('/')

    fun formatRejectedNotice(op: QuarantinedSyncOp): String {
        val reason = op.error.ifBlank { "rejected" }
        return "${op.kind} (${op.entityId}): $reason"
    }

    fun pruneRejectedNotices(
        notices: List<String>,
        previous: List<QuarantinedSyncOp>,
        next: List<QuarantinedSyncOp>,
        protectedOpIds: Set<String> = emptySet(),
    ): List<String> {
        if (notices.isEmpty() || previous.isEmpty()) return notices
        val survivingIds = next.mapTo(HashSet()) { it.opId }
        val removed = previous
            .asSequence()
            .filter { it.opId !in survivingIds && it.opId !in protectedOpIds }
            .mapTo(HashSet()) { formatRejectedNotice(it) }
        if (removed.isEmpty()) return notices
        return notices.filterNot { it in removed }
    }

    fun collectEvictedNoteKeys(notes: List<CachedNote>, evictedPaths: Set<String>): Set<String> {
        if (evictedPaths.isEmpty()) return emptySet()
        val normEvicted = evictedPaths.mapTo(HashSet()) { normalizeNoteKey(it) }
        return buildSet {
            addAll(evictedPaths)
            addAll(normEvicted)
            notes.filter {
                it.path in evictedPaths || it.id in evictedPaths ||
                    normalizeNoteKey(it.path) in normEvicted || normalizeNoteKey(it.id) in normEvicted
            }.forEach {
                add(it.path)
                add(it.id)
                add(normalizeNoteKey(it.path))
                add(normalizeNoteKey(it.id))
            }
        }
    }

    fun collectSurvivingNoteKeys(notes: List<CachedNote>): Set<String> = buildSet {
        notes.filter { !it.deleted && !it.localScopeExcluded }.forEach {
            add(it.id)
            add(it.path)
            add(normalizeNoteKey(it.id))
            add(normalizeNoteKey(it.path))
        }
    }

    fun filterEvictedConflicts(
        notices: List<NoteConflictNotice>,
        evictedNoteKeys: Set<String>,
    ): List<NoteConflictNotice> {
        if (notices.isEmpty() || evictedNoteKeys.isEmpty()) return notices
        return notices.filterNot { notice ->
            notice.originalPath in evictedNoteKeys ||
                notice.conflictPath in evictedNoteKeys ||
                normalizeNoteKey(notice.originalPath) in evictedNoteKeys ||
                normalizeNoteKey(notice.conflictPath) in evictedNoteKeys
        }
    }

    fun scrubQuarantinedForDelta(
        cur: WorkspaceSnapshot,
        delta: SyncDeltaResponse,
        next: WorkspaceSnapshot,
    ): List<QuarantinedSyncOp> {
        if (cur.quarantinedOps.isEmpty()) return emptyList()
        val deletedTodoIds = delta.todos.filter { it.isLocalScopeExcluded() || it.deletedAt != null }.mapTo(HashSet()) { it.id }
        val deletedNotePaths = delta.notes.filter { it.localScopeExcluded || it.deleted }.mapTo(HashSet()) { it.path }
        val deletedNoteKeys = collectEvictedNoteKeys(cur.notes, deletedNotePaths)
        val deletedDocKeys = collectEvictedDocKeys(cur.documents, delta.documents.filter { it.deleted }.mapTo(HashSet()) { it.id })
        val deletedChatIds = delta.chats.filter { it.deleted }.mapTo(HashSet()) { it.id }
        if (!delta.reset) {
            return cur.quarantinedOps.filterNot { q ->
                matchesEvictedKeys(q, deletedTodoIds, deletedNoteKeys, deletedDocKeys, deletedChatIds)
            }
        }
        val surviving = buildSurvivingResetSets(next)
        val epochChanged = cur.syncEpoch.isNotBlank() && delta.epoch.isNotBlank() && cur.syncEpoch != delta.epoch
        val keepPendingUpsert = cur.needsResetPull && !epochChanged
        return cur.quarantinedOps.filter { q ->
            !matchesEvictedKeys(q, deletedTodoIds, deletedNoteKeys, deletedDocKeys, deletedChatIds) &&
                keepQuarantinedAfterReset(q, surviving, keepPendingUpsert)
        }
    }

    fun scrubConflictNoticesForDelta(
        cur: WorkspaceSnapshot,
        delta: SyncDeltaResponse,
        next: WorkspaceSnapshot,
    ): List<NoteConflictNotice> {
        if (cur.conflictNotices.isEmpty()) return emptyList()
        val deletedNotePaths = delta.notes.filter { it.localScopeExcluded || it.deleted }.mapTo(HashSet()) { it.path }
        val deletedNoteKeys = collectEvictedNoteKeys(cur.notes, deletedNotePaths)
        val withoutDeleted = filterEvictedConflicts(cur.conflictNotices, deletedNoteKeys)
        if (!delta.reset) return withoutDeleted
        val survivingNoteKeys = collectSurvivingNoteKeys(next.notes)
        return withoutDeleted.filter { notice ->
            notice.originalPath in survivingNoteKeys || normalizeNoteKey(notice.originalPath) in survivingNoteKeys
        }
    }

    fun scrubQuarantinedForRefresh(
        cur: WorkspaceSnapshot,
        next: WorkspaceSnapshot,
        refreshNotes: Boolean,
        refreshTodos: Boolean,
        refreshDocs: Boolean,
        refreshChats: Boolean,
    ): List<QuarantinedSyncOp> {
        if (cur.quarantinedOps.isEmpty()) return emptyList()
        val survivingNoteKeys = if (refreshNotes) collectSurvivingNoteKeys(next.notes) else null
        val survivingTodoIds = if (refreshTodos) collectSurvivingTodoIds(next) else null
        val evictedDocKeys = if (refreshDocs) {
            val nextIds = next.documents.mapTo(HashSet()) { it.id }
            collectEvictedDocKeys(cur.documents, cur.documents.filterNot { it.id in nextIds }.mapTo(HashSet()) { it.id })
        } else {
            emptySet()
        }
        val survivingChatIds = if (refreshChats) next.chats.mapTo(HashSet()) { it.id } else null
        return cur.quarantinedOps.filter { q ->
            keepQuarantinedAfterRefresh(q, survivingNoteKeys, survivingTodoIds, evictedDocKeys, survivingChatIds, refreshDocs)
        }
    }

    fun scrubConflictNoticesForRefresh(
        cur: WorkspaceSnapshot,
        next: WorkspaceSnapshot,
        refreshNotes: Boolean,
    ): List<NoteConflictNotice> {
        if (!refreshNotes || cur.conflictNotices.isEmpty()) return cur.conflictNotices
        val survivingNoteKeys = collectSurvivingNoteKeys(next.notes)
        return cur.conflictNotices.filter { notice ->
            notice.originalPath in survivingNoteKeys || normalizeNoteKey(notice.originalPath) in survivingNoteKeys
        }
    }

    private data class SurvivingResetSets(
        val todoIds: Set<String>,
        val noteKeys: Set<String>,
        val docKeys: Set<String>,
        val chatIds: Set<String>,
    )

    private fun buildSurvivingResetSets(next: WorkspaceSnapshot): SurvivingResetSets = SurvivingResetSets(
        todoIds = collectSurvivingTodoIds(next),
        noteKeys = collectSurvivingNoteKeys(next.notes),
        docKeys = buildSet {
            next.documents.filterNot { it.deleted }.forEach {
                add(it.id)
                if (it.filename.isNotBlank()) add(it.filename)
            }
        },
        chatIds = next.chats.filterNot { it.deleted }.mapTo(HashSet()) { it.id },
    )

    private fun collectSurvivingTodoIds(next: WorkspaceSnapshot): Set<String> = buildSet {
        next.todos.filter { it.deletedAt == null && !it.isLocalScopeExcluded() }.forEach { add(it.id) }
        next.outbox.filter { it.kind.startsWith("todo.") }.forEach { add(it.entityId) }
    }

    private fun keepQuarantinedAfterRefresh(
        q: QuarantinedSyncOp,
        survivingNoteKeys: Set<String>?,
        survivingTodoIds: Set<String>?,
        evictedDocKeys: Set<String>,
        survivingChatIds: Set<String>?,
        refreshDocs: Boolean,
    ): Boolean = when {
        q.kind == SyncOpKind.NOTE_SAVE && survivingNoteKeys != null ->
            q.entityId in survivingNoteKeys || normalizeNoteKey(q.entityId) in survivingNoteKeys
        q.kind.startsWith("todo.") && survivingTodoIds != null ->
            q.entityId in survivingTodoIds || q.kind == SyncOpKind.TODO_UPSERT
        q.kind.startsWith("document.") && refreshDocs -> q.entityId !in evictedDocKeys
        q.kind.startsWith("chat.") && survivingChatIds != null -> q.entityId in survivingChatIds
        else -> true
    }

    private fun collectEvictedDocKeys(docs: List<CachedDocument>, evictedIds: Set<String>): Set<String> {
        if (evictedIds.isEmpty()) return emptySet()
        return buildSet {
            addAll(evictedIds)
            docs.filter { it.id in evictedIds }.forEach {
                if (it.filename.isNotBlank()) add(it.filename)
            }
        }
    }

    private fun matchesEvictedKeys(
        q: QuarantinedSyncOp,
        todoIds: Set<String>,
        noteKeys: Set<String>,
        docKeys: Set<String>,
        chatIds: Set<String>,
    ): Boolean = (q.kind.startsWith("todo.") && q.entityId in todoIds) ||
        (q.kind == SyncOpKind.NOTE_SAVE && (q.entityId in noteKeys || normalizeNoteKey(q.entityId) in noteKeys)) ||
        (q.kind.startsWith("document.") && q.entityId in docKeys) ||
        (q.kind.startsWith("chat.") && q.entityId in chatIds)

    private fun keepQuarantinedAfterReset(
        q: QuarantinedSyncOp,
        surviving: SurvivingResetSets,
        keepPendingUpsert: Boolean,
    ): Boolean = when {
        q.kind == SyncOpKind.NOTE_SAVE ->
            q.entityId in surviving.noteKeys || normalizeNoteKey(q.entityId) in surviving.noteKeys
        q.kind.startsWith("todo.") ->
            q.entityId in surviving.todoIds || (q.kind == SyncOpKind.TODO_UPSERT && keepPendingUpsert)
        q.kind.startsWith("document.") -> q.entityId in surviving.docKeys
        q.kind.startsWith("chat.") -> q.entityId in surviving.chatIds
        else -> keepPendingUpsert
    }
}
