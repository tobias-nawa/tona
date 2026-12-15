// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.TodoItem

/**
 * Authoritative per-collection REST refresh reconciliation helpers. Each non-null remote list
 * represents a complete server listing (including an empty list) and evicts non-pending cached
 * entries absent from that list while keeping pending offline outbox items intact.
 */
internal object SyncRemoteRefresh {
    fun mergeTodos(cur: WorkspaceSnapshot, todos: List<TodoItem>?): List<CachedTodo> {
        if (todos == null) return cur.todos
        val pendingIds = cur.outbox.filter { it.kind.startsWith("todo.") }.map { it.entityId }.toSet()
        val remote = TodoSortKeyRebalancer.assignDistinctSortKeys(todos, cur.todos.associateBy { it.id })
        val pendingLocal = cur.todos.filter { it.id in pendingIds }
        return SyncMerge.mergeTodos(pendingLocal, remote, pendingIds)
    }

    fun mergeNotes(cur: WorkspaceSnapshot, notes: List<NoteItem>?, now: Long): List<CachedNote> {
        if (notes == null) return cur.notes
        val pendingPaths = cur.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
        val remote = notes.map { CachedNote.fromNoteItem(it, now) }
        val remotePaths = remote.mapTo(HashSet()) { it.path }
        val surviving = cur.notes.filter {
            it.path in remotePaths || it.path in pendingPaths || it.id in pendingPaths
        }
        return SyncMerge.mergeNotes(surviving, remote, pendingPaths)
    }

    fun mergeDocuments(cur: WorkspaceSnapshot, documents: List<DocumentItem>?): List<CachedDocument> {
        if (documents == null) return cur.documents
        val remote = documents.map { CachedDocument.fromDocumentItem(it) }
        val remoteIds = remote.mapTo(HashSet()) { it.id }
        val surviving = cur.documents.filter { it.id in remoteIds }
        return SyncMerge.mergeDocuments(surviving, remote, sparse = false)
    }

    fun mergeChats(cur: WorkspaceSnapshot, chats: List<ChatThread>?): List<CachedChat> {
        if (chats == null) return cur.chats
        val remote = chats.map { CachedChat.fromChatThread(it) }
        val remoteIds = remote.mapTo(HashSet()) { it.id }
        val surviving = cur.chats.filter { it.id in remoteIds }
        return SyncMerge.mergeChats(surviving, remote)
    }
}
