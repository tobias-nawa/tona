// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.R
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaApiException
import dev.tona.mobile.data.isIdempotencyConflict
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicLong

class SyncEngine(
    private val store: OfflineWorkspaceStore,
    private val connectivity: ConnectivityObserver,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val stringProvider: (Int) -> String = { "" },
) {
    private val syncMutex = Mutex()
    private val stateMutex = Mutex()

    @Volatile private var loaded = false
    @Volatile private var syncing = false
    @Volatile private var transport: SyncTransport? = null

    private val transportGeneration = AtomicLong(0L)
    private val completedPullGeneration = AtomicLong(0L)
    private val syncMutationGeneration = AtomicLong(0L)
    private var inFlightOpIds: Set<String> = emptySet()
    private val pushBackoff = PushBackoff()
    @Volatile private var cycleNoticeOpIds: Set<String> = emptySet()
    @Volatile private var evictedNoteKeys: Set<String> = emptySet()

    private val _snapshot = MutableStateFlow(WorkspaceSnapshot())
    val snapshot: StateFlow<WorkspaceSnapshot> = _snapshot.asStateFlow()

    private val _status = MutableStateFlow(buildSyncStatus(_snapshot.value, connectivity.isOnline.value, syncing = false))
    val status: StateFlow<SyncStatus> = _status.asStateFlow()

    suspend fun ensureLoaded(): WorkspaceSnapshot = stateMutex.withLock { ensureLoadedLocked() }

    fun currentTransportGeneration(): Long = transportGeneration.get()
    fun currentPullGeneration(): Long = completedPullGeneration.get()
    fun currentSyncMutationGeneration(): Long = syncMutationGeneration.get()
    internal fun evictedNoteKeys(): Set<String> = evictedNoteKeys

    fun attachTransport(syncTransport: SyncTransport?) {
        transport = syncTransport
        transportGeneration.incrementAndGet()
        refreshStatus()
    }

    fun setOfflineOverride(offline: Boolean?) {
        connectivity.setOfflineOverride(offline)
        refreshStatus()
    }

    fun isOnline(): Boolean = connectivity.isOnline.value
    fun hasTransport(): Boolean = transport != null

    fun dismissConflictNotices() = _status.update { it.copy(conflictCopies = emptyList()) }
    suspend fun clearConflictNotices() = mutateSnapshot { cur -> cur.copy(conflictNotices = emptyList()) to Unit }
    fun dismissRejectedNotices() = _status.update { it.copy(rejectedNotices = emptyList()) }
    suspend fun flushPendingWrites() = withContext(ioDispatcher) { store.flushPending() }

    suspend fun clearLocalWorkspace() = stateMutex.withLock {
        transportGeneration.incrementAndGet()
        syncMutationGeneration.incrementAndGet()
        inFlightOpIds = emptySet()
        pushBackoff.reset()
        cycleNoticeOpIds = emptySet()
        evictedNoteKeys = emptySet()
        withContext(ioDispatcher) { store.clear() }
        loaded = true
        val empty = WorkspaceSnapshot()
        _snapshot.value = empty
        _status.value = buildSyncStatus(empty, connectivity.isOnline.value, syncing, pullGeneration = completedPullGeneration.get())
    }

    suspend fun seedWorkspace(todos: List<TodoItem>, notes: List<NoteItem>, documents: List<DocumentItem>, chats: List<ChatThread>) =
        stateMutex.withLock {
            evictedNoteKeys = emptySet()
            applyMutationLocked(durable = false, trackNoteEvictions = false) { cur ->
                SyncMutations.seedSnapshot(cur, todos, notes, documents, chats, clockMs()) to Unit
            }
        }

    /** Merges a full remote snapshot into the local cache without clobbering outbox, clocks, or tombstones. */
    suspend fun mergeRemoteRefresh(
        todos: List<TodoItem>? = null, notes: List<NoteItem>? = null,
        documents: List<DocumentItem>? = null, chats: List<ChatThread>? = null,
        expectedGeneration: Long? = null, expectedSyncGeneration: Long? = null,
    ): Boolean = mutateIfGeneration(expectedGeneration, expectedSyncGeneration, durable = true, bumpSyncMutation = true) { cur ->
        SyncMutations.mergeRemoteSnapshot(cur, todos, notes, documents, chats, clockMs())
    }

    suspend fun updateCachedNote(
        note: NoteItem, expectedGeneration: Long? = null, expectedSyncGeneration: Long? = null,
    ): Boolean = mutateIfGeneration(expectedGeneration, expectedSyncGeneration) { cur ->
        val pendingPaths = cur.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
        val updated = SyncMerge.mergeNotes(cur.notes, listOf(CachedNote.fromNoteItem(note, clockMs())), pendingPaths)
        cur.copy(notes = updated)
    }

    suspend fun updateCachedDocument(
        doc: DocumentItem, expectedGeneration: Long? = null, expectedSyncGeneration: Long? = null,
    ): Boolean = mutateIfGeneration(expectedGeneration, expectedSyncGeneration) {
        it.copy(documents = SyncMerge.upsertDocument(it.documents, CachedDocument.fromDocumentItem(doc)))
    }

    suspend fun upsertCachedChat(
        chat: ChatThread, expectedGeneration: Long? = null, expectedSyncGeneration: Long? = null,
    ): Boolean = mutateIfGeneration(expectedGeneration, expectedSyncGeneration) {
        it.copy(chats = SyncMerge.upsertChat(it.chats, CachedChat.fromChatThread(chat)))
    }

    suspend fun evictCachedDocument(docId: String, expectedGeneration: Long? = null): Boolean =
        mutateIfGeneration(expectedGeneration, durable = true, bumpSyncMutation = true) { SyncPushReconcile.evictDocumentAndQuarantine(it, docId) }

    suspend fun evictCachedNote(
        pathOrId: String, expectedGeneration: Long? = null, localScopeExcluded: Boolean = false,
    ): Boolean = mutateIfGeneration(expectedGeneration, durable = true, bumpSyncMutation = true) {
        SyncMerge.evictNoteAndOutbox(it, pathOrId, localScopeExcluded)
    }

    fun hasPendingNoteSave(vararg keys: String): Boolean =
        _snapshot.value.outbox.any { it.kind == SyncOpKind.NOTE_SAVE && it.entityId in keys }

    suspend fun saveDraft(draft: DraftEntry) = mutateSnapshot { cur -> SyncDrafts.add(cur, draft) to Unit }
    suspend fun discardDraft(id: String) = mutateSnapshot { cur -> SyncDrafts.discard(cur, id) to Unit }

    suspend fun evictCachedChat(chatId: String, expectedGeneration: Long? = null): Boolean =
        mutateIfGeneration(expectedGeneration, durable = true, bumpSyncMutation = true) { SyncPushReconcile.evictChatAndQuarantine(it, chatId) }

    suspend fun upsertTodo(title: String, bucket: String, due: String, listName: String): TodoItem =
        mutateSnapshot { cur -> SyncMutations.upsertTodo(cur, title, bucket, due, listName, clockMs()) }
    suspend fun toggleTodo(id: String): TodoItem? = mutateSnapshot { cur -> SyncMutations.toggleTodo(cur, id, clockMs()) }
    suspend fun patchTodo(item: TodoItem): TodoItem = mutateSnapshot { cur -> SyncMutations.patchTodo(cur, item, clockMs()) }
    suspend fun patchTodoFields(id: String, patch: TodoFieldPatch): TodoItem? =
        mutateSnapshot { cur -> SyncMutations.patchTodoFields(cur, id, patch, clockMs()) }
    suspend fun deleteTodo(id: String) = mutateSnapshot { cur -> SyncMutations.deleteTodo(cur, id, clockMs()) }
    suspend fun reorderTodo(id: String, prevId: String?, nextId: String?): String? =
        mutateSnapshot { cur -> SyncMutations.reorderTodo(cur, id, prevId, nextId, clockMs()) }

    suspend fun saveNote(
        note: NoteItem, body: String, versionIndex: Int, baseSyncRev: Long? = null, baseContentRev: String? = null,
    ) = mutateSnapshot { cur ->
        SyncMutations.saveNote(cur, NoteSaveRequest(note, body, versionIndex, baseSyncRev, baseContentRev), clockMs(), inFlightOpIds) to Unit
    }

    suspend fun queueUpload(
        filename: String, mimeType: String, bytes: ByteArray, suggestedFolder: String = "Inbox", expectedGeneration: Long? = null,
        idempotencyKey: String? = null,
    ): PendingUpload? = queueUploadWithWriter(filename, mimeType, suggestedFolder, expectedGeneration, idempotencyKey) { id ->
        bytes.size.toLong() to store.saveUploadBlob(id, bytes)
    }

    suspend fun queueUploadFile(
        filename: String, mimeType: String, sourceFile: File, suggestedFolder: String = "Inbox", expectedGeneration: Long? = null,
        idempotencyKey: String? = null,
    ): PendingUpload? = queueUploadWithWriter(filename, mimeType, suggestedFolder, expectedGeneration, idempotencyKey) { id ->
        sourceFile.length() to store.saveUploadBlobFromFile(id, sourceFile)
    }

    private suspend fun queueUploadWithWriter(
        filename: String, mimeType: String, suggestedFolder: String, expectedGeneration: Long?,
        idempotencyKey: String?,
        writeBlob: (String) -> Pair<Long, String>,
    ): PendingUpload? {
        if (expectedGeneration != null && expectedGeneration != transportGeneration.get()) return null
        val now = clockMs()
        // An attempt that already ran direct keeps its key, so the server dedupes the queued retry.
        val id = idempotencyKey ?: UuidV7.generate(now)
        val (sizeBytes, rel) = withContext(ioDispatcher) { writeBlob(id) }
        val upload = PendingUpload(id, filename, mimeType, rel, sizeBytes, suggestedFolder, now)
        val committed = try {
            mutateIfGeneration(expectedGeneration, durable = true) { cur ->
                cur.copy(pendingUploads = listOf(upload) + cur.pendingUploads)
            }
        } catch (err: CancellationException) {
            withContext(NonCancellable + ioDispatcher) { store.deleteUploadBlob(rel) }
            throw err
        }
        if (!committed) {
            withContext(NonCancellable + ioDispatcher) { store.deleteUploadBlob(rel) }
            return null
        }
        return upload
    }

    suspend fun flushDemoOutbox(): SyncStatus {
        if (!connectivity.isOnline.value) return refreshStatus()
        val now = clockMs()
        val removed = mutateSnapshot { cur ->
            cur.copy(outbox = emptyList(), pendingUploads = emptyList(), lastSyncEpochMs = now) to cur.pendingUploads
        }
        if (removed.isNotEmpty()) {
            withContext(NonCancellable + ioDispatcher) { removed.forEach { store.deleteUploadBlob(it.relativeFile) } }
        }
        return _status.value
    }

    suspend fun syncNow(): SyncStatus = syncMutex.withLock {
        ensureLoaded()
        val gen = transportGeneration.get()
        val activeTransport = transport
        if (!connectivity.isOnline.value || activeTransport == null || gen != transportGeneration.get()) return refreshStatus()
        syncing = true
        cycleNoticeOpIds = emptySet()
        _status.update { it.copy(phase = SyncPhase.Syncing) }
        return try {
            pushOutbox(activeTransport, gen)
            val uploadFailure = flushPendingUploads(activeTransport, gen)
            pullDelta(activeTransport, gen)
            if (uploadFailure != null && isCurrentGeneration(gen)) throw uploadFailure
            val now = clockMs()
            mutateForSync(gen, durable = true) { cur -> cur.copy(lastSyncEpochMs = now) to Unit }
            syncing = false
            val curStatus = _status.value
            val snap = _snapshot.value
            val activeConflicts = if (isCurrentGeneration(gen)) snap.conflictNotices.map { it.conflictPath } else emptyList()
            val next = buildSyncStatus(snap, connectivity.isOnline.value, false, activeConflicts, curStatus.rejectedNotices, completedPullGeneration.get())
            _status.value = next
            next
        } catch (err: CancellationException) {
            syncing = false
            refreshStatus()
            throw err
        } catch (err: Exception) {
            syncing = false
            if (!isCurrentGeneration(gen)) return refreshStatus()
            val online = connectivity.isOnline.value
            val snap = _snapshot.value
            val phase = if (!online) SyncPhase.Offline(snap.outbox.size + snap.pendingUploads.size) else SyncPhase.Error(err.message.orEmpty())
            val curStatus = _status.value
            val next = buildSyncStatus(snap, online, false, snap.conflictNotices.map { it.conflictPath }, curStatus.rejectedNotices, completedPullGeneration.get())
                .copy(phase = phase)
            _status.value = next
            next
        } finally {
            cycleNoticeOpIds = emptySet()
            syncing = false
        }
    }

    fun visibleTodos(): List<TodoItem> = SyncDrafts.visibleTodos(_snapshot.value)

    fun visibleNotes(): List<NoteItem> = SyncDrafts.visibleNotes(_snapshot.value)

    fun visibleDocuments(): List<DocumentItem> = _snapshot.value.documents.filterNot { it.deleted }.map { it.toDocumentItem() }

    fun visibleChats(): List<ChatThread> = _snapshot.value.chats.filterNot { it.deleted }.map { it.toChatThread() }

    private suspend fun pushOutbox(activeTransport: SyncTransport, gen: Long) {
        var batchCap = MAX_PUSH_BATCH_SIZE
        while (isCurrentGeneration(gen) && !pushBackoff.blocked(clockMs())) {
            val (clientId, batch) = selectPushBatchLocked(gen, batchCap) ?: break
            if (batch.size == 1 &&
                SyncWireMappers.encodedPushBodyByteSize(clientId, batch) > MAX_SERVER_PUSH_BODY_BYTES
            ) {
                val reason = runCatching { stringProvider(R.string.sync_op_too_large) }.getOrNull().orEmpty().ifBlank { "4 MiB" }
                quarantineOutboxOp(batch.single(), reason, gen)
                batchCap = MAX_PUSH_BATCH_SIZE
                continue
            }
            val outcome = try {
                val resp = try {
                    activeTransport.pushSync(clientId, batch)
                } catch (err: TonaApiException) {
                    if (err.code != HTTP_PAYLOAD_TOO_LARGE) throw err
                    if (batch.size > 1) {
                        batchCap = (batch.size / 2).coerceAtLeast(1)
                    } else {
                        val fallback = runCatching { stringProvider(R.string.sync_payload_too_large) }.getOrNull().orEmpty().ifBlank { "HTTP 413" }
                        quarantineOutboxOp(batch.single(), err.message.orEmpty().ifBlank { fallback }, gen)
                        batchCap = MAX_PUSH_BATCH_SIZE
                    }
                    continue
                }
                val now = clockMs()
                mutateForSync(gen, durable = true) { cur ->
                    val applied = SyncMutations.applyPushBatch(cur, batch, resp, now)
                    if (applied.snapshot.notes != cur.notes || applied.snapshot.todos != cur.todos) {
                        syncMutationGeneration.incrementAndGet()
                    }
                    applied.snapshot to applied
                } ?: break
            } finally {
                withContext(NonCancellable) { stateMutex.withLock { inFlightOpIds = emptySet() } }
            }
            if (outcome.conflicts.isNotEmpty() || outcome.rejectedNotices.isNotEmpty()) {
                cycleNoticeOpIds = cycleNoticeOpIds + batch.map { it.opId }
                _status.update {
                    it.copy(
                        conflictCopies = _snapshot.value.conflictNotices.map { n -> n.conflictPath },
                        rejectedNotices = (it.rejectedNotices + outcome.rejectedNotices).distinct(),
                    )
                }
            }
            if (outcome.retryOpIds.isNotEmpty()) pushBackoff.onRetry(clockMs()) else pushBackoff.reset()
            if (outcome.settledIds.isEmpty() || outcome.retryOpIds.isNotEmpty()) break
        }
    }

    private suspend fun selectPushBatchLocked(gen: Long, batchCap: Int): Pair<String, List<SyncOperation>>? =
        stateMutex.withLock {
            if (!isCurrentGeneration(gen)) return@withLock null
            val snap = _snapshot.value
            if (snap.outbox.isEmpty()) return@withLock null
            val chosen = SyncWireMappers.selectPushBatch(snap.clientId, snap.outbox, batchCap, MAX_PUSH_BATCH_BYTES)
            val oversized = chosen.size == 1 &&
                SyncWireMappers.encodedPushBodyByteSize(snap.clientId, chosen) > MAX_SERVER_PUSH_BODY_BYTES
            inFlightOpIds = if (oversized) emptySet() else chosen.map { it.opId }.toSet()
            if (!oversized) applyMutationLocked(durable = true) { cur -> SyncMutations.markSentAttempted(cur, inFlightOpIds) to Unit }
            snap.clientId to chosen
        }

    private suspend fun flushPendingUploads(activeTransport: SyncTransport, gen: Long): Exception? {
        val queue = _snapshot.value.pendingUploads
        var firstTransient: Exception? = null
        for (item in queue) {
            if (!isCurrentGeneration(gen)) return null
            val file = withContext(ioDispatcher) { store.resolveUploadFileForRead(item.relativeFile) }
            if (file == null) {
                mutateForSync(gen) { cur ->
                    cur.copy(pendingUploads = cur.pendingUploads.filterNot { it.id == item.id }) to Unit
                } ?: return null
                withContext(NonCancellable + ioDispatcher) { store.deleteUploadBlob(item.relativeFile) }
                continue
            }
            try {
                val uploaded = activeTransport.uploadDocumentFileKeyed(item.filename, file, item.id)
                val committed = mutateForSync(gen) { cur ->
                    val nextDocs = uploaded?.let {
                        val cached = CachedDocument.fromDocumentItem(it)
                        listOf(cached) + cur.documents.filterNot { d -> d.id == cached.id }
                    } ?: cur.documents
                    cur.copy(pendingUploads = cur.pendingUploads.filterNot { it.id == item.id }, documents = nextDocs) to Unit
                } ?: return null
                if (committed == Unit) withContext(NonCancellable + ioDispatcher) { store.deleteUploadBlob(item.relativeFile) }
            } catch (err: CancellationException) {
                throw err
            } catch (err: TonaApiException) {
                if (!isCurrentGeneration(gen)) return null
                if (err.code in PERMANENT_UPLOAD_ERROR_CODES || err.isIdempotencyConflict) {
                    quarantineUpload(item, err.message.orEmpty().ifBlank { "HTTP ${err.code}" }, gen)
                } else if (firstTransient == null) {
                    firstTransient = err
                }
            } catch (err: Exception) {
                if (!isCurrentGeneration(gen)) return null
                if (firstTransient == null) firstTransient = err
            }
        }
        return firstTransient
    }

    private suspend fun quarantineOutboxOp(op: SyncOperation, reason: String, gen: Long) {
        val notice = mutateForSync(gen, durable = true, bumpSyncMutation = true) { cur ->
            SyncMutations.quarantineOp(cur, op, reason, clockMs())
        } ?: return
        cycleNoticeOpIds = cycleNoticeOpIds + op.opId
        _status.update { it.copy(rejectedNotices = (it.rejectedNotices + notice).distinct()) }
    }

    private suspend fun quarantineUpload(upload: PendingUpload, reason: String, gen: Long) {
        val result = mutateForSync(gen, durable = true) { cur ->
            val (next, notice) = SyncMutations.quarantineUpload(cur, upload, reason, clockMs())
            next to (true to notice)
        } ?: return
        withContext(ioDispatcher) { store.deleteUploadBlob(upload.relativeFile) }
        result.second?.let { notice ->
            cycleNoticeOpIds = cycleNoticeOpIds + upload.id
            _status.update { it.copy(rejectedNotices = (it.rejectedNotices + notice).distinct()) }
        }
    }

    private suspend fun pullDelta(activeTransport: SyncTransport, gen: Long) {
        if (!isCurrentGeneration(gen)) return
        val snap = _snapshot.value
        val isInitialPull = snap.syncCursor == 0L
        var delta = try {
            if (snap.needsResetPull) activeTransport.pullSync(0L, "").copy(reset = true)
            else activeTransport.pullSync(snap.syncCursor, snap.syncEpoch)
        } catch (err: TonaApiException) {
            if (err.code == HTTP_GONE && isCurrentGeneration(gen)) activeTransport.pullSync(0L, "").copy(reset = true) else throw err
        }
        if (!isCurrentGeneration(gen)) return
        if (!delta.reset && snap.syncEpoch.isNotBlank() && delta.epoch.isNotBlank() && delta.epoch != snap.syncEpoch) {
            delta = activeTransport.pullSync(0L, "").copy(reset = true)
        }
        if (isInitialPull && !delta.reset) delta = delta.copy(reset = true)
        val needsDurablePersist = delta.reset ||
            delta.todos.any { it.isLocalScopeExcluded() || it.deletedAt != null } ||
            delta.notes.any { it.localScopeExcluded || it.deleted } ||
            delta.documents.any { it.deleted } ||
            delta.chats.any { it.deleted || it.updatedAt.isNotBlank() }
        val applied = mutateForSync(gen, durable = needsDurablePersist, bumpSyncMutation = true) { cur ->
            SyncMutations.applyDelta(cur, delta) to true
        }
        if (applied == true && isCurrentGeneration(gen)) {
            completedPullGeneration.incrementAndGet()
            refreshStatus()
        }
    }

    private fun isCurrentGeneration(gen: Long): Boolean = gen == transportGeneration.get() && transport != null

    private suspend fun <T> mutateForSync(
        gen: Long, durable: Boolean = true, bumpSyncMutation: Boolean = false,
        transform: (WorkspaceSnapshot) -> Pair<WorkspaceSnapshot, T>,
    ): T? = stateMutex.withLock {
        if (!isCurrentGeneration(gen)) {
            null
        } else {
            if (bumpSyncMutation) syncMutationGeneration.incrementAndGet()
            applyMutationLocked(durable, transform = transform)
        }
    }

    private suspend fun ensureLoadedLocked(): WorkspaceSnapshot {
        if (!loaded) {
            val disk = withContext(ioDispatcher) { store.load() }
            _snapshot.value = disk
            loaded = true
            refreshStatusLocked(disk)
        }
        return _snapshot.value
    }

    private suspend fun mutateIfGeneration(
        expectedGeneration: Long?, expectedSyncGeneration: Long? = null,
        durable: Boolean = false, bumpSyncMutation: Boolean = false,
        transform: (WorkspaceSnapshot) -> WorkspaceSnapshot,
    ): Boolean = stateMutex.withLock {
        if (expectedGeneration != null && expectedGeneration != transportGeneration.get()) return@withLock false
        if (expectedSyncGeneration != null && expectedSyncGeneration != syncMutationGeneration.get()) return@withLock false
        if (bumpSyncMutation) syncMutationGeneration.incrementAndGet()
        applyMutationLocked(durable = durable) { cur -> transform(cur) to Unit }
        true
    }

    private suspend fun <T> mutateSnapshot(durable: Boolean = true, transform: (WorkspaceSnapshot) -> Pair<WorkspaceSnapshot, T>): T =
        stateMutex.withLock { applyMutationLocked(durable, transform = transform) }

    private suspend fun <T> applyMutationLocked(durable: Boolean, trackNoteEvictions: Boolean = true, transform: (WorkspaceSnapshot) -> Pair<WorkspaceSnapshot, T>): T {
        val current = ensureLoadedLocked()
        val (next, result) = transform(current)
        if (next !== current) {
            if (trackNoteEvictions) {
                evictedNoteKeys = SyncPushReconcile.nextEvictedNoteKeys(evictedNoteKeys, current.notes, next.notes)
            }
            _snapshot.value = next
            refreshStatusLocked(next, current.quarantinedOps)
            val mustPersistImmediately = durable || next.outbox != current.outbox ||
                next.pendingUploads != current.pendingUploads || next.quarantinedOps != current.quarantinedOps ||
                next.conflictNotices != current.conflictNotices
            withContext(ioDispatcher) { if (mustPersistImmediately) store.save(next) else store.scheduleSave(next) }
        }
        return result
    }

    fun refreshStatus(): SyncStatus {
        val cur = _status.value
        val snap = _snapshot.value
        val next = buildSyncStatus(snap, connectivity.isOnline.value, syncing, snap.conflictNotices.map { it.conflictPath }, cur.rejectedNotices, completedPullGeneration.get())
        _status.value = next
        return next
    }

    private fun refreshStatusLocked(snap: WorkspaceSnapshot, prevQuarantined: List<QuarantinedSyncOp> = snap.quarantinedOps) {
        val cur = _status.value
        val rejected = SyncQuarantineScrubber.pruneRejectedNotices(cur.rejectedNotices, prevQuarantined, snap.quarantinedOps, cycleNoticeOpIds)
        _status.value = buildSyncStatus(snap, connectivity.isOnline.value, syncing, snap.conflictNotices.map { it.conflictPath }, rejected, completedPullGeneration.get())
    }

    companion object {
        internal const val MAX_PUSH_BATCH_SIZE = 100
        internal const val MAX_PUSH_BATCH_BYTES = 3 * 1024 * 1024
        internal const val MAX_SERVER_PUSH_BODY_BYTES = 4 * 1024 * 1024
        private const val HTTP_GONE = 410
        private const val HTTP_PAYLOAD_TOO_LARGE = 413
        private val PERMANENT_UPLOAD_ERROR_CODES = setOf(400, 413, 415, 422)
    }
}
