// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.TodoItem
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

interface SyncTransport {
    suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse

    suspend fun pullSync(since: Long): SyncDeltaResponse

    suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem
}

class SyncEngine(
    private val store: OfflineWorkspaceStore,
    private val connectivity: ConnectivityObserver,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    private val syncMutex = Mutex()

    @Volatile
    private var transport: SyncTransport? = null

    private val _snapshot = MutableStateFlow(store.load())
    val snapshot: StateFlow<WorkspaceSnapshot> = _snapshot.asStateFlow()

    private val _status = MutableStateFlow(buildStatus(_snapshot.value, connectivity.isOnline.value))
    val status: StateFlow<SyncStatus> = _status.asStateFlow()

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

    fun clearLocalWorkspace() {
        store.clear()
        _snapshot.value = WorkspaceSnapshot()
        refreshStatus()
    }

    fun seedWorkspace(
        todos: List<TodoItem>,
        notes: List<NoteItem>,
        documents: List<DocumentItem>,
        chats: List<ChatThread>,
    ) {
        val keys = FractionalIndex.initial(todos.size)
        val cachedTodos = todos.mapIndexed { idx, t ->
            val key = if (FractionalIndex.isValidKey(t.sortKey)) t.sortKey else keys[idx]
            CachedTodo.fromTodoItem(t.copy(sortKey = key))
        }
        updateSnapshot { cur ->
            cur.copy(
                todos = cachedTodos,
                notes = notes.map { CachedNote.fromNoteItem(it, clockMs()) },
                documents = documents.map { CachedDocument.fromDocumentItem(it) },
                chats = chats.map { CachedChat.fromChatThread(it) },
            )
        }
    }

    fun upsertTodo(title: String, bucket: String, due: String, listName: String): TodoItem {
        val now = clockMs()
        val id = UuidV7.generate(now)
        val firstKey = _snapshot.value.todos.filter { it.deletedAt == null }.minOfOrNull { it.sortKey }
        val sortKey = FractionalIndex.between(null, firstKey)
        val clocks = mapOf(
            "title" to now,
            "done" to now,
            "bucket" to now,
            "due" to now,
            "list_name" to now,
            "sort_key" to now,
        )
        val todo = CachedTodo(
            id = id,
            title = title,
            done = false,
            bucket = bucket,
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
        updateSnapshot { cur ->
            cur.copy(
                todos = listOf(todo) + cur.todos.filterNot { it.id == id },
                outbox = cur.outbox + op,
            )
        }
        return todo.toTodoItem(pendingSync = true)
    }

    fun toggleTodo(id: String): TodoItem? {
        val current = _snapshot.value.todos.firstOrNull { it.id == id && it.deletedAt == null } ?: return null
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
        updateSnapshot { cur ->
            cur.copy(
                todos = cur.todos.map { if (it.id == id) updated else it },
                outbox = cur.outbox + op,
            )
        }
        return updated.toTodoItem(pendingSync = true)
    }

    fun patchTodo(item: TodoItem): TodoItem {
        val now = clockMs()
        val existing = _snapshot.value.todos.firstOrNull { it.id == item.id }
        val clocks = (existing?.fieldClocks ?: item.fieldClocks).toMutableMap()
        if (existing == null || existing.title != item.title) clocks["title"] = now
        if (existing == null || existing.done != item.done) clocks["done"] = now
        if (existing == null || existing.due != item.due) clocks["due"] = now
        if (existing == null || existing.listName != item.listName) clocks["list_name"] = now
        if (existing == null || existing.bucket != item.bucket) clocks["bucket"] = now
        clocks["steps"] = now
        val cached = CachedTodo.fromTodoItem(item).copy(
            sortKey = existing?.sortKey ?: item.sortKey,
            fieldClocks = clocks,
        )
        val op = SyncOperation(
            opId = UuidV7.generate(now),
            kind = SyncOpKind.TODO_PATCH,
            entityId = item.id,
            timestampMs = now,
            payload = SyncMerge.todoPayload(cached),
        )
        updateSnapshot { cur ->
            cur.copy(
                todos = cur.todos.map { if (it.id == item.id) cached else it },
                outbox = cur.outbox + op,
            )
        }
        return cached.toTodoItem(pendingSync = true)
    }

    fun deleteTodo(id: String) {
        val existing = _snapshot.value.todos.firstOrNull { it.id == id } ?: return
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
        updateSnapshot { cur ->
            cur.copy(
                todos = cur.todos.map { if (it.id == id) tombstoned else it },
                outbox = cur.outbox + op,
            )
        }
    }

    fun reorderTodo(id: String, prevId: String?, nextId: String?): String? {
        val active = _snapshot.value.todos.filter { it.deletedAt == null }
        val target = active.firstOrNull { it.id == id } ?: return null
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
        updateSnapshot { cur ->
            val nextList = cur.todos.map { if (it.id == id) updated else it }.sortedBy { it.sortKey }
            cur.copy(todos = nextList, outbox = cur.outbox + op)
        }
        return newSortKey
    }

    fun saveNote(
        noteId: String,
        path: String,
        title: String,
        body: String,
        baseRev: String,
        versionIndex: Int,
    ) {
        val now = clockMs()
        val op = SyncOperation(
            opId = UuidV7.generate(now),
            kind = SyncOpKind.NOTE_SAVE,
            entityId = path,
            timestampMs = now,
            baseRev = baseRev.toLongOrNull() ?: 0L,
            payload = buildJsonObject {
                put("path", path)
                put("text", body)
            },
        )
        updateSnapshot { cur ->
            val nextNotes = cur.notes.map { note ->
                if (note.id != noteId && note.path != path) {
                    note
                } else {
                    val versions = if (note.versions.isEmpty()) {
                        listOf(CachedNoteVersion("current", CachedNote.LABEL_CURRENT, body))
                    } else {
                        note.versions.mapIndexed { idx, v -> if (idx == versionIndex) v.copy(body = body) else v }
                    }
                    note.copy(content = body, updatedAt = now, updatedLabel = CachedNote.LABEL_JUST_NOW, versions = versions)
                }
            }
            val finalNotes = if (nextNotes.any { it.id == noteId || it.path == path }) {
                nextNotes
            } else {
                listOf(
                    CachedNote(
                        id = noteId,
                        path = path,
                        title = title,
                        content = body,
                        rev = baseRev,
                        updatedAt = now,
                        updatedLabel = CachedNote.LABEL_JUST_NOW,
                        versions = listOf(CachedNoteVersion("current", CachedNote.LABEL_CURRENT, body)),
                    ),
                ) + nextNotes
            }
            cur.copy(notes = finalNotes, outbox = cur.outbox + op)
        }
    }

    fun queueUpload(
        filename: String,
        mimeType: String,
        bytes: ByteArray,
        suggestedFolder: String = "Inbox",
    ): PendingUpload {
        val now = clockMs()
        val id = UuidV7.generate(now)
        val rel = store.saveUploadBlob(id, bytes)
        val upload = PendingUpload(
            id = id,
            filename = filename,
            mimeType = mimeType,
            relativeFile = rel,
            sizeBytes = bytes.size.toLong(),
            suggestedFolder = suggestedFolder,
            createdAtMs = now,
        )
        updateSnapshot { cur -> cur.copy(pendingUploads = listOf(upload) + cur.pendingUploads) }
        return upload
    }

    fun flushDemoOutbox(): SyncStatus {
        if (!connectivity.isOnline.value) return refreshStatus()
        val now = clockMs()
        updateSnapshot { cur ->
            cur.copy(
                outbox = emptyList(),
                pendingUploads = emptyList(),
                lastSyncEpochMs = now,
            )
        }
        return _status.value
    }

    suspend fun syncNow(): SyncStatus = syncMutex.withLock {
        val activeTransport = transport
        if (!connectivity.isOnline.value || activeTransport == null) {
            return refreshStatus()
        }
        _status.update { it.copy(phase = SyncPhase.Syncing) }
        return try {
            val conflicts = pushOutbox(activeTransport)
            flushPendingUploads(activeTransport)
            pullDelta(activeTransport)
            val now = clockMs()
            updateSnapshot { it.copy(lastSyncEpochMs = now) }
            val next = buildStatus(_snapshot.value, online = true, conflicts = conflicts)
            _status.value = next
            next
        } catch (err: Exception) {
            val snap = _snapshot.value
            val phase = if (!connectivity.isOnline.value) {
                SyncPhase.Offline(snap.outbox.size + snap.pendingUploads.size)
            } else {
                SyncPhase.Error(err.message.orEmpty())
            }
            val next = SyncStatus(
                isOnline = connectivity.isOnline.value,
                pendingCount = snap.outbox.size,
                pendingUploadsCount = snap.pendingUploads.size,
                lastSyncEpochMs = snap.lastSyncEpochMs,
                phase = phase,
                conflictCopies = _status.value.conflictCopies,
            )
            _status.value = next
            next
        }
    }

    fun visibleTodos(): List<TodoItem> {
        val pendingIds = _snapshot.value.outbox.filter { it.kind.startsWith("todo.") }.map { it.entityId }.toSet()
        return _snapshot.value.todos
            .filter { it.deletedAt == null }
            .sortedBy { it.sortKey }
            .map { it.toTodoItem(pendingSync = it.id in pendingIds) }
    }

    fun visibleNotes(): List<NoteItem> {
        val pendingPaths = _snapshot.value.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
        return _snapshot.value.notes.map { it.toNoteItem(pendingSync = it.path in pendingPaths || it.id in pendingPaths) }
    }

    fun visibleDocuments(): List<DocumentItem> = _snapshot.value.documents.map { it.toDocumentItem() }

    fun visibleChats(): List<ChatThread> = _snapshot.value.chats.map { it.toChatThread() }

    private suspend fun pushOutbox(activeTransport: SyncTransport): List<String> {
        val snap = _snapshot.value
        if (snap.outbox.isEmpty()) return _status.value.conflictCopies
        val resp = activeTransport.pushSync(snap.clientId, snap.outbox)
        val doneStatuses = setOf("applied", "duplicate", "ok", "conflict_copy")
        val settledIds = resp.results.filter { it.status in doneStatuses }.map { it.opId }.toSet()
        val conflicts = resp.results.mapNotNull { it.conflictCopyPath?.takeIf { p -> p.isNotBlank() } }
        updateSnapshot { cur ->
            cur.copy(
                outbox = cur.outbox.filterNot { it.opId in settledIds },
                syncCursor = maxOf(cur.syncCursor, resp.serverCursor),
            )
        }
        return (_status.value.conflictCopies + conflicts).distinct()
    }

    private suspend fun flushPendingUploads(activeTransport: SyncTransport) {
        val queue = _snapshot.value.pendingUploads
        for (item in queue) {
            val bytes = store.readUploadBlob(item.relativeFile)
            if (bytes == null) {
                updateSnapshot { cur -> cur.copy(pendingUploads = cur.pendingUploads.filterNot { it.id == item.id }) }
                continue
            }
            val uploaded = activeTransport.uploadDocument(item.filename, bytes)
            store.deleteUploadBlob(item.relativeFile)
            updateSnapshot { cur ->
                val cached = CachedDocument.fromDocumentItem(uploaded)
                cur.copy(
                    pendingUploads = cur.pendingUploads.filterNot { it.id == item.id },
                    documents = listOf(cached) + cur.documents.filterNot { it.id == cached.id },
                )
            }
        }
    }

    private suspend fun pullDelta(activeTransport: SyncTransport) {
        val snap = _snapshot.value
        val delta = activeTransport.pullSync(snap.syncCursor)
        updateSnapshot { cur ->
            val pendingNotePaths = cur.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
            cur.copy(
                syncCursor = maxOf(cur.syncCursor, delta.cursor),
                todos = SyncMerge.mergeTodos(cur.todos, delta.todos),
                notes = SyncMerge.mergeNotes(cur.notes, delta.notes, pendingNotePaths),
                documents = SyncMerge.mergeById(cur.documents, delta.documents) { it.id },
                chats = SyncMerge.mergeById(cur.chats, delta.chats) { it.id },
            )
        }
    }

    private fun updateSnapshot(transform: (WorkspaceSnapshot) -> WorkspaceSnapshot) {
        val next = transform(_snapshot.value)
        _snapshot.value = next
        store.save(next)
        refreshStatus()
    }

    private fun refreshStatus(): SyncStatus {
        val next = buildStatus(_snapshot.value, connectivity.isOnline.value, _status.value.conflictCopies)
        _status.value = next
        return next
    }

    private fun buildStatus(
        snap: WorkspaceSnapshot,
        online: Boolean,
        conflicts: List<String> = emptyList(),
    ): SyncStatus {
        val total = snap.outbox.size + snap.pendingUploads.size
        val phase = if (!online) SyncPhase.Offline(total) else SyncPhase.Synced
        return SyncStatus(
            isOnline = online,
            pendingCount = snap.outbox.size,
            pendingUploadsCount = snap.pendingUploads.size,
            lastSyncEpochMs = snap.lastSyncEpochMs,
            phase = phase,
            conflictCopies = conflicts,
        )
    }
}
