// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaApiException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File

interface SyncTransport {
    suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse

    suspend fun pullSync(since: Long, epoch: String = ""): SyncDeltaResponse

    suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem
}

class SyncEngine(
    private val store: OfflineWorkspaceStore,
    private val connectivity: ConnectivityObserver,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
    private val syncMutex = Mutex()
    private val stateMutex = Mutex()

    @Volatile
    private var loaded = false

    @Volatile
    private var syncing = false

    @Volatile
    private var transport: SyncTransport? = null

    private val _snapshot = MutableStateFlow(WorkspaceSnapshot())
    val snapshot: StateFlow<WorkspaceSnapshot> = _snapshot.asStateFlow()

    private val _status = MutableStateFlow(buildStatus(_snapshot.value, connectivity.isOnline.value))
    val status: StateFlow<SyncStatus> = _status.asStateFlow()

    suspend fun ensureLoaded(): WorkspaceSnapshot = stateMutex.withLock { ensureLoadedLocked() }

    fun attachTransport(syncTransport: SyncTransport?) {
        transport = syncTransport
        refreshStatus()
    }

    fun setOfflineOverride(offline: Boolean?) {
        connectivity.setOfflineOverride(offline)
        refreshStatus()
    }

    fun isOnline(): Boolean = connectivity.isOnline.value

    fun dismissConflictNotices() {
        _status.update { it.copy(conflictCopies = emptyList()) }
    }

    fun dismissRejectedNotices() {
        _status.update { it.copy(rejectedNotices = emptyList()) }
    }

    suspend fun flushPendingWrites() = withContext(ioDispatcher) { store.flushPending() }

    suspend fun clearLocalWorkspace() = stateMutex.withLock {
        withContext(ioDispatcher) { store.clear() }
        loaded = true
        val empty = WorkspaceSnapshot()
        _snapshot.value = empty
        _status.value = buildStatus(empty, connectivity.isOnline.value)
    }

    suspend fun seedWorkspace(
        todos: List<TodoItem>,
        notes: List<NoteItem>,
        documents: List<DocumentItem>,
        chats: List<ChatThread>,
    ) = mutateSnapshot(durable = false) { cur ->
        SyncMutations.seedSnapshot(cur, todos, notes, documents, chats, clockMs()) to Unit
    }

    /**
     * Merges a full remote snapshot into the local cache without clobbering in-flight
     * outbox mutations, local field clocks, or tombstones.
     */
    suspend fun mergeRemoteRefresh(
        todos: List<TodoItem>,
        notes: List<NoteItem>,
        documents: List<DocumentItem>,
        chats: List<ChatThread>,
    ) = mutateSnapshot(durable = false) { cur ->
        SyncMutations.mergeRemoteSnapshot(cur, todos, notes, documents, chats, clockMs()) to Unit
    }

    suspend fun updateCachedNote(note: NoteItem) = mutateSnapshot(durable = false) { cur ->
        val pendingPaths = cur.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
        val updated = SyncMerge.mergeNotes(cur.notes, listOf(CachedNote.fromNoteItem(note, clockMs())), pendingPaths)
        cur.copy(notes = updated) to Unit
    }

    suspend fun updateCachedDocument(doc: DocumentItem) = mutateSnapshot(durable = false) { cur ->
        val updated = SyncMerge.upsertDocument(cur.documents, CachedDocument.fromDocumentItem(doc))
        cur.copy(documents = updated) to Unit
    }

    suspend fun upsertCachedChat(chat: ChatThread) = mutateSnapshot(durable = false) { cur ->
        val updated = SyncMerge.upsertChat(cur.chats, CachedChat.fromChatThread(chat))
        cur.copy(chats = updated) to Unit
    }

    suspend fun upsertTodo(title: String, bucket: String, due: String, listName: String): TodoItem =
        mutateSnapshot { cur -> SyncMutations.upsertTodo(cur, title, bucket, due, listName, clockMs()) }

    suspend fun toggleTodo(id: String): TodoItem? = mutateSnapshot { cur ->
        val current = cur.todos.firstOrNull { it.id == id && it.deletedAt == null } ?: return@mutateSnapshot cur to null
        val now = clockMs()
        val updated = current.copy(done = !current.done, fieldClocks = current.fieldClocks + ("done" to now))
        val op = SyncOperation(
            opId = UuidV7.generate(now),
            kind = SyncOpKind.TODO_PATCH,
            entityId = id,
            timestampMs = now,
            payload = buildJsonObject {
                put("done", updated.done)
                put("field_clock", now)
            },
        )
        cur.copy(todos = cur.todos.map { if (it.id == id) updated else it }, outbox = cur.outbox + op) to
            updated.toTodoItem(pendingSync = true)
    }

    suspend fun patchTodo(item: TodoItem): TodoItem =
        mutateSnapshot { cur -> SyncMutations.patchTodo(cur, item, clockMs()) }

    suspend fun deleteTodo(id: String) = mutateSnapshot { cur ->
        val existing = cur.todos.firstOrNull { it.id == id } ?: return@mutateSnapshot cur to Unit
        val now = clockMs()
        val tombstoned = existing.copy(
            deletedAt = now,
            fieldClocks = existing.fieldClocks + ("deleted_at" to now),
        )
        val op = SyncOperation(
            opId = UuidV7.generate(now),
            kind = SyncOpKind.TODO_DELETE,
            entityId = id,
            timestampMs = now,
            payload = buildJsonObject { put("deleted_at", now) },
        )
        cur.copy(todos = cur.todos.map { if (it.id == id) tombstoned else it }, outbox = cur.outbox + op) to Unit
    }

    suspend fun reorderTodo(id: String, prevId: String?, nextId: String?): String? = mutateSnapshot { cur ->
        val active = cur.todos.filter { it.deletedAt == null }
        val target = active.firstOrNull { it.id == id } ?: return@mutateSnapshot cur to null
        val prevKey = prevId?.let { pid -> active.firstOrNull { it.id == pid }?.sortKey }
        val nextKey = nextId?.let { nid -> active.firstOrNull { it.id == nid }?.sortKey }
        val newSortKey = runCatching { FractionalIndex.between(prevKey, nextKey) }.getOrElse {
            SyncMerge.rebalanceAndComputeKey(active, id, prevId, nextId)
        }
        val now = clockMs()
        val updated = target.copy(sortKey = newSortKey, fieldClocks = target.fieldClocks + ("sort_key" to now))
        val op = SyncOperation(
            opId = UuidV7.generate(now),
            kind = SyncOpKind.TODO_REORDER,
            entityId = id,
            timestampMs = now,
            payload = buildJsonObject {
                put("sort_key", newSortKey)
                put("field_clock", now)
            },
        )
        val nextList = cur.todos.map { if (it.id == id) updated else it }.sortedBy { it.sortKey }
        cur.copy(todos = nextList, outbox = cur.outbox + op) to newSortKey
    }

    suspend fun saveNote(
        note: NoteItem,
        body: String,
        versionIndex: Int,
    ) = mutateSnapshot { cur ->
        SyncMutations.saveNote(cur, note, body, versionIndex, clockMs()) to Unit
    }

    suspend fun queueUpload(
        filename: String,
        mimeType: String,
        bytes: ByteArray,
        suggestedFolder: String = "Inbox",
    ): PendingUpload {
        val now = clockMs()
        val id = UuidV7.generate(now)
        val rel = withContext(ioDispatcher) { store.saveUploadBlob(id, bytes) }
        val upload = PendingUpload(id, filename, mimeType, rel, bytes.size.toLong(), suggestedFolder, now)
        mutateSnapshot { cur -> cur.copy(pendingUploads = listOf(upload) + cur.pendingUploads) to Unit }
        return upload
    }

    suspend fun queueUploadFile(
        filename: String,
        mimeType: String,
        sourceFile: File,
        suggestedFolder: String = "Inbox",
    ): PendingUpload {
        val now = clockMs()
        val id = UuidV7.generate(now)
        val sizeBytes = withContext(ioDispatcher) { sourceFile.length() }
        val rel = withContext(ioDispatcher) { store.saveUploadBlobFromFile(id, sourceFile) }
        val upload = PendingUpload(id, filename, mimeType, rel, sizeBytes, suggestedFolder, now)
        mutateSnapshot { cur -> cur.copy(pendingUploads = listOf(upload) + cur.pendingUploads) to Unit }
        return upload
    }

    suspend fun flushDemoOutbox(): SyncStatus {
        if (!connectivity.isOnline.value) return refreshStatus()
        val now = clockMs()
        mutateSnapshot { cur ->
            cur.copy(outbox = emptyList(), pendingUploads = emptyList(), lastSyncEpochMs = now) to Unit
        }
        return _status.value
    }

    suspend fun syncNow(): SyncStatus = syncMutex.withLock {
        ensureLoaded()
        val activeTransport = transport
        if (!connectivity.isOnline.value || activeTransport == null) {
            return refreshStatus()
        }
        syncing = true
        _status.update { it.copy(phase = SyncPhase.Syncing) }
        return try {
            val conflicts = pushOutbox(activeTransport)
            val uploadFailure = flushPendingUploads(activeTransport)
            pullDelta(activeTransport)
            if (uploadFailure != null) throw uploadFailure
            val now = clockMs()
            mutateSnapshot(durable = true) { cur -> cur.copy(lastSyncEpochMs = now) to Unit }
            syncing = false
            val next = buildStatus(
                snap = _snapshot.value,
                online = connectivity.isOnline.value,
                conflicts = conflicts,
                rejected = _status.value.rejectedNotices,
            )
            _status.value = next
            next
        } catch (err: CancellationException) {
            syncing = false
            refreshStatus()
            throw err
        } catch (err: Exception) {
            syncing = false
            val online = connectivity.isOnline.value
            val snap = _snapshot.value
            val phase = if (!online) {
                SyncPhase.Offline(snap.outbox.size + snap.pendingUploads.size)
            } else {
                SyncPhase.Error(err.message.orEmpty())
            }
            val next = SyncStatus(
                isOnline = online,
                pendingCount = snap.outbox.size,
                pendingUploadsCount = snap.pendingUploads.size,
                lastSyncEpochMs = snap.lastSyncEpochMs,
                phase = phase,
                conflictCopies = _status.value.conflictCopies,
                rejectedNotices = _status.value.rejectedNotices,
            )
            _status.value = next
            next
        } finally {
            syncing = false
        }
    }

    fun visibleTodos(): List<TodoItem> {
        val snap = _snapshot.value
        val pendingIds = snap.outbox.filter { it.kind.startsWith("todo.") }.map { it.entityId }.toSet()
        return snap.todos
            .filter { it.deletedAt == null }
            .sortedBy { it.sortKey }
            .map { it.toTodoItem(pendingSync = it.id in pendingIds) }
    }

    fun visibleNotes(): List<NoteItem> {
        val snap = _snapshot.value
        val pendingPaths = snap.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
        return snap.notes
            .filterNot { it.deleted }
            .map { it.toNoteItem(pendingSync = it.path in pendingPaths || it.id in pendingPaths) }
    }

    fun visibleDocuments(): List<DocumentItem> = _snapshot.value.documents.filterNot { it.deleted }.map { it.toDocumentItem() }

    fun visibleChats(): List<ChatThread> = _snapshot.value.chats.filterNot { it.deleted }.map { it.toChatThread() }

    private suspend fun pushOutbox(activeTransport: SyncTransport): List<String> {
        var mergedConflicts = _status.value.conflictCopies
        var batchCap = MAX_PUSH_BATCH_SIZE
        while (true) {
            val snap = _snapshot.value
            if (snap.outbox.isEmpty()) break
            val batch = SyncWireMappers.selectPushBatch(snap.clientId, snap.outbox, batchCap, MAX_PUSH_BATCH_BYTES)
            if (batch.size == 1 &&
                SyncWireMappers.encodedPushBodyByteSize(snap.clientId, batch) > MAX_SERVER_PUSH_BODY_BYTES
            ) {
                quarantineOutboxOp(batch.single(), "Operation exceeds 4 MiB push limit")
                batchCap = MAX_PUSH_BATCH_SIZE
                continue
            }
            val resp = try {
                activeTransport.pushSync(snap.clientId, batch)
            } catch (err: TonaApiException) {
                if (err.code != HTTP_PAYLOAD_TOO_LARGE) throw err
                if (batch.size > 1) {
                    batchCap = (batch.size / 2).coerceAtLeast(1)
                } else {
                    quarantineOutboxOp(batch.single(), err.message.orEmpty().ifBlank { "HTTP 413 payload too large" })
                    batchCap = MAX_PUSH_BATCH_SIZE
                }
                continue
            }
            val now = clockMs()
            val outcome = mutateSnapshot(durable = true) { cur ->
                val applied = SyncMutations.applyPushBatch(cur, batch, resp, now)
                applied.snapshot to applied
            }
            if (outcome.conflicts.isNotEmpty() || outcome.rejectedNotices.isNotEmpty()) {
                mergedConflicts = (mergedConflicts + outcome.conflicts).distinct()
                _status.update {
                    it.copy(
                        conflictCopies = mergedConflicts,
                        rejectedNotices = (it.rejectedNotices + outcome.rejectedNotices).distinct(),
                    )
                }
            }
            if (outcome.settledIds.isEmpty()) break
        }
        return mergedConflicts
    }

    private suspend fun flushPendingUploads(activeTransport: SyncTransport): Exception? {
        val queue = _snapshot.value.pendingUploads
        var firstTransient: Exception? = null
        for (item in queue) {
            val bytes = withContext(ioDispatcher) { store.readUploadBlob(item.relativeFile) }
            if (bytes == null) {
                mutateSnapshot { cur ->
                    cur.copy(pendingUploads = cur.pendingUploads.filterNot { it.id == item.id }) to Unit
                }
                continue
            }
            try {
                val uploaded = activeTransport.uploadDocument(item.filename, bytes)
                withContext(ioDispatcher) { store.deleteUploadBlob(item.relativeFile) }
                mutateSnapshot { cur ->
                    val cached = CachedDocument.fromDocumentItem(uploaded)
                    cur.copy(
                        pendingUploads = cur.pendingUploads.filterNot { it.id == item.id },
                        documents = listOf(cached) + cur.documents.filterNot { it.id == cached.id },
                    ) to Unit
                }
            } catch (err: CancellationException) {
                throw err
            } catch (err: TonaApiException) {
                if (err.code in PERMANENT_UPLOAD_ERROR_CODES) {
                    quarantineUpload(item, err.message.orEmpty().ifBlank { "HTTP ${err.code}" })
                } else if (firstTransient == null) {
                    firstTransient = err
                }
            } catch (err: Exception) {
                if (firstTransient == null) firstTransient = err
            }
        }
        return firstTransient
    }

    private suspend fun quarantineOutboxOp(op: SyncOperation, reason: String) {
        val notice = mutateSnapshot(durable = true) { cur ->
            SyncMutations.quarantineOp(cur, op, reason, clockMs())
        }
        _status.update { it.copy(rejectedNotices = (it.rejectedNotices + notice).distinct()) }
    }

    private suspend fun quarantineUpload(upload: PendingUpload, reason: String) {
        withContext(ioDispatcher) { store.deleteUploadBlob(upload.relativeFile) }
        val notice = mutateSnapshot(durable = true) { cur ->
            SyncMutations.quarantineUpload(cur, upload, reason, clockMs())
        }
        _status.update { it.copy(rejectedNotices = (it.rejectedNotices + notice).distinct()) }
    }

    private suspend fun pullDelta(activeTransport: SyncTransport) {
        val snap = _snapshot.value
        var delta = try {
            activeTransport.pullSync(snap.syncCursor, snap.syncEpoch)
        } catch (err: TonaApiException) {
            if (err.code == HTTP_GONE) {
                activeTransport.pullSync(0L, "").copy(reset = true)
            } else {
                throw err
            }
        }
        if (!delta.reset && snap.syncEpoch.isNotBlank() && delta.epoch.isNotBlank() && delta.epoch != snap.syncEpoch) {
            delta = activeTransport.pullSync(0L, "").copy(reset = true)
        }
        mutateSnapshot(durable = delta.reset) { cur ->
            SyncMutations.applyDelta(cur, delta) to Unit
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

    private suspend fun <T> mutateSnapshot(
        durable: Boolean = true,
        transform: (WorkspaceSnapshot) -> Pair<WorkspaceSnapshot, T>,
    ): T = stateMutex.withLock {
        val current = ensureLoadedLocked()
        val (next, result) = transform(current)
        if (next !== current) {
            _snapshot.value = next
            refreshStatusLocked(next)
            val mustPersistImmediately = durable ||
                next.outbox != current.outbox ||
                next.pendingUploads != current.pendingUploads
            withContext(ioDispatcher) {
                if (mustPersistImmediately) store.save(next) else store.scheduleSave(next)
            }
        }
        result
    }

    fun refreshStatus(): SyncStatus {
        val cur = _status.value
        val next = buildStatus(_snapshot.value, connectivity.isOnline.value, cur.conflictCopies, cur.rejectedNotices)
        _status.value = next
        return next
    }

    private fun refreshStatusLocked(snap: WorkspaceSnapshot) {
        val cur = _status.value
        _status.value = buildStatus(snap, connectivity.isOnline.value, cur.conflictCopies, cur.rejectedNotices)
    }

    private fun buildStatus(
        snap: WorkspaceSnapshot,
        online: Boolean,
        conflicts: List<String> = emptyList(),
        rejected: List<String> = emptyList(),
    ): SyncStatus {
        val total = snap.outbox.size + snap.pendingUploads.size
        val phase = when {
            !online -> SyncPhase.Offline(total)
            syncing -> SyncPhase.Syncing
            else -> SyncPhase.Synced
        }
        return SyncStatus(
            isOnline = online,
            pendingCount = snap.outbox.size,
            pendingUploadsCount = snap.pendingUploads.size,
            lastSyncEpochMs = snap.lastSyncEpochMs,
            phase = phase,
            conflictCopies = conflicts,
            rejectedNotices = rejected,
        )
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
