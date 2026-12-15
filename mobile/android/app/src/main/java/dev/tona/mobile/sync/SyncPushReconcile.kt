// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull

/**
 * Push-batch settlement and quarantine reconciliation helpers extracted from [SyncMutations]
 * so rejected or quarantined operations invalidate or evict stale cached entities and trigger
 * an authoritative reset pull when needed.
 */
internal object SyncPushReconcile {
    private class PushBatchAccumulator(
        val pendingNotePaths: Set<String>,
        val now: Long,
    ) {
        val acceptedNoteRevs = LinkedHashMap<String, Long>()
        val conflictedNotePaths = LinkedHashSet<String>()
        val evictedNotePaths = LinkedHashSet<String>()
        val evictedTodoIds = LinkedHashSet<String>()
        val newlyQuarantined = mutableListOf<QuarantinedSyncOp>()
        var requiresResetPull = false
    }

    fun applyPushBatch(
        cur: WorkspaceSnapshot,
        batch: List<SyncOperation>,
        resp: SyncPushResponse,
        now: Long,
    ): SyncMutations.PushBatchOutcome {
        val opById = batch.associateBy { it.opId }
        val settledIds = resp.results.filter { it.status in SETTLED_STATUSES }.map { it.opId }.toSet()
        val remainingOutbox = cur.outbox.filterNot { it.opId in settledIds }
        val pendingNotePaths = remainingOutbox
            .filter { it.kind == SyncOpKind.NOTE_SAVE }
            .map { it.entityId }
            .toSet()
        val conflicts = resp.results.mapNotNull { it.conflictCopyPath?.takeIf { p -> p.isNotBlank() } }
        val newConflictNotices = resp.results.mapNotNull { res ->
            val conflictPath = res.conflictCopyPath?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
            val op = opById[res.opId] ?: return@mapNotNull null
            NoteConflictNotice(originalPath = op.entityId, conflictPath = conflictPath)
        }
        val acc = PushBatchAccumulator(pendingNotePaths, now)
        for (res in resp.results) {
            val op = opById[res.opId] ?: continue
            recordPushResult(op, res, acc)
        }
        val evictedNoteKeys = SyncQuarantineScrubber.collectEvictedNoteKeys(cur.notes, acc.evictedNotePaths)
        val filteredOutbox = filterEvictedOutbox(remainingOutbox, evictedNoteKeys, acc.evictedTodoIds)
        val rebasedOutbox = rebasePendingNoteSaves(filteredOutbox, acc.acceptedNoteRevs)
        val updatedTodos = if (acc.evictedTodoIds.isEmpty()) cur.todos else cur.todos.filterNot { it.id in acc.evictedTodoIds }
        val updatedNotes = applyNotePushOutcomes(
            cur.notes,
            acc.acceptedNoteRevs,
            acc.conflictedNotePaths,
            evictedNoteKeys,
        )
        val baseQuarantined = filterEvictedQuarantined(cur.quarantinedOps, evictedNoteKeys, acc.evictedTodoIds)
        val quarantined = (baseQuarantined + acc.newlyQuarantined).takeLast(MAX_QUARANTINED_OPS)
        val mergedConflicts = (SyncQuarantineScrubber.filterEvictedConflicts(cur.conflictNotices, evictedNoteKeys) + newConflictNotices)
            .distinctBy { it.conflictPath }
            .takeLast(MAX_QUARANTINED_OPS)
        val notices = acc.newlyQuarantined.map { SyncQuarantineScrubber.formatRejectedNotice(it) }
        val next = cur.copy(
            todos = updatedTodos,
            notes = updatedNotes,
            outbox = rebasedOutbox,
            quarantinedOps = quarantined,
            conflictNotices = mergedConflicts,
            needsResetPull = cur.needsResetPull || acc.requiresResetPull,
        )
        // Anything the server did not settle (retry, or a status this client does not know) stays queued
        // under the same op_id; the engine backs off before the next attempt.
        val retryIds = resp.results.filter { it.status !in SETTLED_STATUSES && it.opId in opById }.map { it.opId }.toSet()
        return SyncMutations.PushBatchOutcome(next, settledIds, conflicts, notices, acc.requiresResetPull, retryIds)
    }

    fun quarantineOp(
        cur: WorkspaceSnapshot,
        op: SyncOperation,
        reason: String,
        now: Long,
    ): Pair<WorkspaceSnapshot, String?> {
        val cleanReason = reason.ifBlank { "rejected" }
        val remainingOutbox = cur.outbox.filterNot { it.opId == op.opId }
        val (nextNotes, nextOutbox) = reconcileQuarantinedEntity(cur.notes, remainingOutbox, op, cleanReason)
        if (isLocalScopeRejection(cleanReason)) {
            val evictedNoteKeys = if (op.kind == SyncOpKind.NOTE_SAVE) {
                SyncQuarantineScrubber.collectEvictedNoteKeys(cur.notes, setOf(op.entityId))
            } else {
                emptySet()
            }
            val evictedTodoIds = if (op.kind.startsWith("todo.")) setOf(op.entityId) else emptySet()
            val nextTodos = if (evictedTodoIds.isEmpty()) cur.todos else cur.todos.filterNot { it.id in evictedTodoIds }
            val cleanedOutbox = filterEvictedOutbox(nextOutbox, evictedNoteKeys, evictedTodoIds)
            val cleanedQuarantined = filterEvictedQuarantined(cur.quarantinedOps, evictedNoteKeys, evictedTodoIds)
                .filterNot { it.kind == op.kind && it.entityId == op.entityId }
            val cleanedConflicts = SyncQuarantineScrubber.filterEvictedConflicts(cur.conflictNotices, evictedNoteKeys)
            val next = cur.copy(
                todos = nextTodos,
                notes = nextNotes,
                outbox = cleanedOutbox,
                quarantinedOps = cleanedQuarantined,
                conflictNotices = cleanedConflicts,
                needsResetPull = true,
            )
            return next to null
        }
        val entry = QuarantinedSyncOp(op.opId, op.kind, op.entityId, cleanReason, now)
        val next = cur.copy(
            notes = nextNotes,
            outbox = nextOutbox,
            quarantinedOps = (cur.quarantinedOps + entry).takeLast(MAX_QUARANTINED_OPS),
            needsResetPull = true,
        )
        return next to "${op.kind} (${op.entityId}): $cleanReason"
    }

    fun quarantineUpload(
        cur: WorkspaceSnapshot,
        upload: PendingUpload,
        reason: String,
        now: Long,
    ): Pair<WorkspaceSnapshot, String?> {
        val cleanReason = reason.ifBlank { "rejected" }
        val remainingUploads = cur.pendingUploads.filterNot { it.id == upload.id }
        if (isLocalScopeRejection(cleanReason)) {
            val cleanedQuarantined = cur.quarantinedOps.filterNot {
                it.kind == UPLOAD_KIND && (it.entityId == upload.filename || it.entityId == upload.id)
            }
            val next = cur.copy(pendingUploads = remainingUploads, quarantinedOps = cleanedQuarantined)
            return next to null
        }
        val entry = QuarantinedSyncOp(upload.id, UPLOAD_KIND, upload.filename, cleanReason, now)
        val next = cur.copy(
            pendingUploads = remainingUploads,
            quarantinedOps = (cur.quarantinedOps + entry).takeLast(MAX_QUARANTINED_OPS),
        )
        return next to "$UPLOAD_KIND (${upload.filename}): $cleanReason"
    }

    private fun reconcileQuarantinedEntity(
        notes: List<CachedNote>,
        remainingOutbox: List<SyncOperation>,
        op: SyncOperation,
        reason: String,
    ): Pair<List<CachedNote>, List<SyncOperation>> {
        if (op.kind != SyncOpKind.NOTE_SAVE) return notes to remainingOutbox
        if (isLocalScopeRejection(reason)) {
            val keys = SyncQuarantineScrubber.collectEvictedNoteKeys(notes, setOf(op.entityId))
            val filteredNotes = notes.filterNot { it.path in keys || it.id in keys }
            val filteredOutbox = remainingOutbox.filterNot { it.kind == SyncOpKind.NOTE_SAVE && it.entityId in keys }
            return filteredNotes to filteredOutbox
        }
        val hasRemaining = remainingOutbox.any { it.kind == SyncOpKind.NOTE_SAVE && it.entityId == op.entityId }
        if (hasRemaining) return notes to remainingOutbox
        val invalidated = notes.map { n ->
            if (n.path == op.entityId || n.id == op.entityId) invalidateCachedNote(n) else n
        }
        return invalidated to remainingOutbox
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
            if (!isLocalScopeRejection(res.error)) {
                acc.newlyQuarantined.add(
                    QuarantinedSyncOp(op.opId, op.kind, op.entityId, res.error.orEmpty(), acc.now, draftTextOf(op)),
                )
            }
            recordRejectedOp(op, res.error, acc)
        }
    }

    private fun recordRejectedOp(
        op: SyncOperation,
        error: String?,
        acc: PushBatchAccumulator,
    ) {
        if (op.kind == SyncOpKind.NOTE_SAVE) {
            if (isLocalScopeRejection(error)) {
                acc.acceptedNoteRevs.remove(op.entityId)
                acc.conflictedNotePaths.remove(op.entityId)
                acc.evictedNotePaths.add(op.entityId)
            } else {
                // Keep the cached text: it is the user's edit, and blanking it would lose it.
                acc.acceptedNoteRevs.remove(op.entityId)
            }
        } else if (op.kind.startsWith("todo.")) {
            acc.requiresResetPull = true
            if (isLocalScopeRejection(error)) {
                acc.evictedTodoIds.add(op.entityId)
            }
        }
    }

    private fun filterEvictedOutbox(
        outbox: List<SyncOperation>,
        evictedNoteKeys: Set<String>,
        evictedTodoIds: Set<String>,
    ): List<SyncOperation> {
        if (evictedNoteKeys.isEmpty() && evictedTodoIds.isEmpty()) return outbox
        return outbox.filterNot { op ->
            (op.kind == SyncOpKind.NOTE_SAVE && op.entityId in evictedNoteKeys) ||
                (op.kind.startsWith("todo.") && op.entityId in evictedTodoIds)
        }
    }

    private fun filterEvictedQuarantined(
        quarantined: List<QuarantinedSyncOp>,
        evictedNoteKeys: Set<String>,
        evictedTodoIds: Set<String>,
    ): List<QuarantinedSyncOp> {
        if (quarantined.isEmpty() || (evictedNoteKeys.isEmpty() && evictedTodoIds.isEmpty())) return quarantined
        return quarantined.filterNot { q ->
            (q.kind == SyncOpKind.NOTE_SAVE && q.entityId in evictedNoteKeys) ||
                (q.kind.startsWith("todo.") && q.entityId in evictedTodoIds)
        }
    }

    fun evictDocumentAndQuarantine(cur: WorkspaceSnapshot, docId: String): WorkspaceSnapshot {
        val docKeys = buildSet {
            add(docId)
            cur.documents.filter { it.id == docId }.forEach {
                if (it.filename.isNotBlank()) add(it.filename)
            }
        }
        return cur.copy(
            documents = cur.documents.filterNot { it.id == docId },
            quarantinedOps = cur.quarantinedOps.filterNot { it.kind.startsWith("document.") && it.entityId in docKeys },
        )
    }

    fun evictChatAndQuarantine(cur: WorkspaceSnapshot, chatId: String): WorkspaceSnapshot = cur.copy(
        chats = cur.chats.filterNot { it.id == chatId },
        quarantinedOps = cur.quarantinedOps.filterNot { it.kind.startsWith("chat.") && it.entityId == chatId },
    )

    fun scrubQuarantinedForDelta(
        cur: WorkspaceSnapshot,
        delta: SyncDeltaResponse,
        next: WorkspaceSnapshot,
    ): List<QuarantinedSyncOp> = SyncQuarantineScrubber.scrubQuarantinedForDelta(cur, delta, next)

    fun scrubQuarantinedForRefresh(
        cur: WorkspaceSnapshot,
        next: WorkspaceSnapshot,
        refreshNotes: Boolean,
        refreshTodos: Boolean,
        refreshDocs: Boolean,
        refreshChats: Boolean,
    ): List<QuarantinedSyncOp> = SyncQuarantineScrubber.scrubQuarantinedForRefresh(
        cur,
        next,
        refreshNotes,
        refreshTodos,
        refreshDocs,
        refreshChats,
    )

    fun nextEvictedNoteKeys(
        prior: Set<String>,
        previousNotes: List<CachedNote>,
        nextNotes: List<CachedNote>,
    ): Set<String> {
        val nextKeys = buildSet { nextNotes.forEach { add(it.id); add(it.path) } }
        val updated = LinkedHashSet(prior)
        updated.removeAll(nextKeys)
        for (note in previousNotes) {
            if (note.id !in nextKeys && note.path !in nextKeys) {
                updated.add(note.id)
                updated.add(note.path)
            }
        }
        return updated
    }

    private fun applyNotePushOutcomes(
        notes: List<CachedNote>,
        acceptedNoteRevs: Map<String, Long>,
        conflictedNotePaths: Set<String>,
        evictedNoteKeys: Set<String>,
    ): List<CachedNote> {
        if (acceptedNoteRevs.isEmpty() && conflictedNotePaths.isEmpty() && evictedNoteKeys.isEmpty()) return notes
        return notes.mapNotNull { n ->
            if (n.path in evictedNoteKeys || n.id in evictedNoteKeys) {
                null
            } else if (n.path in conflictedNotePaths || n.id in conflictedNotePaths) {
                invalidateCachedNote(n)
            } else {
                val newRev = acceptedNoteRevs[n.path] ?: acceptedNoteRevs[n.id]
                if (newRev != null && newRev != n.syncRev) n.copy(syncRev = newRev, contentRev = "") else n
            }
        }
    }

    private fun invalidateCachedNote(note: CachedNote): CachedNote =
        note.copy(content = "", syncRev = 0L, contentRev = "", versions = emptyList(), bodyLoaded = false)

    private fun draftTextOf(op: SyncOperation): String =
        if (op.kind == SyncOpKind.NOTE_SAVE) (op.payload["text"] as? JsonPrimitive)?.contentOrNull.orEmpty() else ""

    private fun isLocalScopeRejection(error: String?): Boolean =
        error?.contains("local", ignoreCase = true) == true

    private const val STATUS_CONFLICT_COPY = "conflict_copy"
    private const val STATUS_REJECTED = "rejected"
    private const val UPLOAD_KIND = "document.upload"
    private val ACCEPTED_STATUSES = setOf("applied", "duplicate", "ok")
    private val SETTLED_STATUSES = setOf("applied", "duplicate", "ok", STATUS_CONFLICT_COPY, STATUS_REJECTED)
    private const val MAX_QUARANTINED_OPS = 50
}
