// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import kotlinx.serialization.json.buildJsonObject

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
        val acc = PushBatchAccumulator(pendingNotePaths, now)
        for (res in resp.results) {
            val op = opById[res.opId] ?: continue
            recordPushResult(op, res, acc)
        }
        val evictedNoteKeys = collectEvictedNoteKeys(cur.notes, acc.evictedNotePaths)
        val filteredOutbox = if (evictedNoteKeys.isEmpty()) {
            remainingOutbox
        } else {
            remainingOutbox.filterNot { it.kind == SyncOpKind.NOTE_SAVE && it.entityId in evictedNoteKeys }
        }
        val rebasedOutbox = rebasePendingNoteSaves(filteredOutbox, acc.acceptedNoteRevs)
        val updatedNotes = applyNotePushOutcomes(
            cur.notes,
            acc.acceptedNoteRevs,
            acc.conflictedNotePaths,
            evictedNoteKeys,
        )
        val quarantined = (cur.quarantinedOps + acc.newlyQuarantined).takeLast(MAX_QUARANTINED_OPS)
        val notices = acc.newlyQuarantined.map { q ->
            val reason = q.error.ifBlank { "rejected" }
            "${q.kind} (${q.entityId}): $reason"
        }
        val next = cur.copy(
            notes = updatedNotes,
            outbox = rebasedOutbox,
            quarantinedOps = quarantined,
            needsResetPull = cur.needsResetPull || acc.requiresResetPull,
        )
        return SyncMutations.PushBatchOutcome(next, settledIds, conflicts, notices, acc.requiresResetPull)
    }

    fun quarantineOp(
        cur: WorkspaceSnapshot,
        op: SyncOperation,
        reason: String,
        now: Long,
    ): Pair<WorkspaceSnapshot, String> {
        val cleanReason = reason.ifBlank { "rejected" }
        val entry = QuarantinedSyncOp(op.opId, op.kind, op.entityId, cleanReason, now)
        val remainingOutbox = cur.outbox.filterNot { it.opId == op.opId }
        val (nextNotes, nextOutbox) = reconcileQuarantinedEntity(cur.notes, remainingOutbox, op, cleanReason)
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
    ): Pair<WorkspaceSnapshot, String> {
        val cleanReason = reason.ifBlank { "rejected" }
        val entry = QuarantinedSyncOp(upload.id, UPLOAD_KIND, upload.filename, cleanReason, now)
        val next = cur.copy(
            pendingUploads = cur.pendingUploads.filterNot { it.id == upload.id },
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
            val keys = collectEvictedNoteKeys(notes, setOf(op.entityId))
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
            acc.newlyQuarantined.add(
                QuarantinedSyncOp(op.opId, op.kind, op.entityId, res.error.orEmpty(), acc.now),
            )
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
            } else if (op.entityId !in acc.pendingNotePaths) {
                acc.acceptedNoteRevs.remove(op.entityId)
                acc.conflictedNotePaths.add(op.entityId)
            }
        } else if (op.kind.startsWith("todo.")) {
            acc.requiresResetPull = true
        }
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

    private fun collectEvictedNoteKeys(notes: List<CachedNote>, evictedPaths: Set<String>): Set<String> {
        if (evictedPaths.isEmpty()) return emptySet()
        return buildSet {
            addAll(evictedPaths)
            notes.filter { it.path in evictedPaths || it.id in evictedPaths }.forEach {
                add(it.path)
                add(it.id)
            }
        }
    }

    private fun invalidateCachedNote(note: CachedNote): CachedNote =
        note.copy(content = "", syncRev = 0L, contentRev = "", versions = emptyList(), bodyLoaded = false)

    private fun isLocalScopeRejection(error: String?): Boolean =
        error?.contains("local", ignoreCase = true) == true

    private const val STATUS_CONFLICT_COPY = "conflict_copy"
    private const val STATUS_REJECTED = "rejected"
    private const val UPLOAD_KIND = "document.upload"
    private val ACCEPTED_STATUSES = setOf("applied", "duplicate", "ok")
    private val SETTLED_STATUSES = setOf("applied", "duplicate", "ok", STATUS_CONFLICT_COPY, STATUS_REJECTED)
    private const val MAX_QUARANTINED_OPS = 50
}
