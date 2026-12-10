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
            documents = SyncMerge.mergeById(cur.documents, documents.map { CachedDocument.fromDocumentItem(it) }) { it.id },
            chats = SyncMerge.mergeById(cur.chats, chats.map { CachedChat.fromChatThread(it) }) { it.id },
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
        val firstKey = cur.todos.filter { it.deletedAt == null }.minOfOrNull { it.sortKey }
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
        val next = cur.copy(todos = listOf(todo) + cur.todos.filterNot { it.id == id }, outbox = cur.outbox + op)
        return next to todo.toTodoItem(pendingSync = true)
    }

    fun patchTodo(cur: WorkspaceSnapshot, item: TodoItem, now: Long): Pair<WorkspaceSnapshot, TodoItem> {
        val existing = cur.todos.firstOrNull { it.id == item.id }
        val clocks = (existing?.fieldClocks ?: item.fieldClocks).toMutableMap()
        if (existing == null || existing.title != item.title) clocks["title"] = now
        if (existing == null || existing.done != item.done) clocks["done"] = now
        if (existing == null || existing.due != item.due) clocks["due"] = now
        if (existing == null || existing.listName != item.listName) clocks["list_name"] = now
        if (existing == null || existing.bucket != item.bucket) clocks["bucket"] = now
        if (existing == null || existing.steps.map { it.text to it.done } != item.steps.map { it.text to it.done }) {
            clocks["steps"] = now
        }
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
        val next = cur.copy(
            todos = cur.todos.map { if (it.id == item.id) cached else it },
            outbox = cur.outbox + op,
        )
        return next to cached.toTodoItem(pendingSync = true)
    }

    fun saveNote(
        cur: WorkspaceSnapshot,
        noteId: String,
        path: String,
        title: String,
        body: String,
        baseRev: String,
        versionIndex: Int,
        now: Long,
    ): WorkspaceSnapshot {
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
        return cur.copy(notes = finalNotes, outbox = cur.outbox + op)
    }
}
