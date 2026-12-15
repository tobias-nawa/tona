// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import androidx.compose.runtime.Immutable
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.TodoItem
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject

/** User text that could not be queued or was rejected by the server; shown in Settings until discarded. */
@Immutable
@Serializable
data class DraftEntry(
    val id: String,
    val kind: String,
    @SerialName("entity_id") val entityId: String,
    val text: String,
    val reason: String = "",
    @SerialName("created_at_ms") val createdAtMs: Long = 0L,
)

internal object SyncDrafts {
    const val MAX_DRAFTS = 100

    /** Recoverable text of an op: the note body, or a todo's title and steps. Empty for other ops. */
    fun textOf(op: SyncOperation): String = when {
        op.kind == SyncOpKind.NOTE_SAVE -> (op.payload["text"] as? JsonPrimitive)?.contentOrNull.orEmpty()
        op.kind.startsWith("todo.") -> todoText(op.payload)
        else -> ""
    }

    private fun todoText(payload: JsonObject): String {
        val title = (payload["title"] as? JsonPrimitive)?.contentOrNull.orEmpty()
        val steps = (payload["subtasks"] as? JsonArray).orEmpty().mapNotNull { el ->
            (el.jsonObject["text"] as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }
        }
        return (listOf(title) + steps).filter { it.isNotBlank() }.joinToString("\n")
    }

    fun append(existing: List<DraftEntry>, quarantined: List<QuarantinedSyncOp>): List<DraftEntry> {
        val fresh = quarantined.filter { it.draftText.isNotBlank() && existing.none { d -> d.id == it.opId } }
            .map { DraftEntry(it.opId, it.kind, it.entityId, it.draftText, it.error, it.quarantinedAtMs) }
        return if (fresh.isEmpty()) existing else (existing + fresh).takeLast(MAX_DRAFTS)
    }

    fun visibleTodos(snap: WorkspaceSnapshot): List<TodoItem> {
        val pendingIds = snap.outbox.filter { it.kind.startsWith("todo.") }.map { it.entityId }.toSet()
        return SyncMerge.sortTodos(snap.todos.filter { it.deletedAt == null })
            .map { it.toTodoItem(pendingSync = it.id in pendingIds) }
    }

    fun visibleNotes(snap: WorkspaceSnapshot): List<NoteItem> {
        val pendingPaths = snap.outbox.filter { it.kind == SyncOpKind.NOTE_SAVE }.map { it.entityId }.toSet()
        return snap.notes
            .filterNot { it.deleted }
            .map { it.toNoteItem(pendingSync = it.path in pendingPaths || it.id in pendingPaths) }
    }

    fun add(cur: WorkspaceSnapshot, draft: DraftEntry): WorkspaceSnapshot =
        cur.copy(drafts = (cur.drafts.filterNot { it.id == draft.id } + draft).takeLast(MAX_DRAFTS))

    /**
     * Drops drafts of entities that left through the local scope (desktop-only now) so their text is
     * not kept on the phone. A note or todo that is merely gone on the server keeps its draft.
     */
    fun dropLocalScoped(drafts: List<DraftEntry>, noteKeys: Set<String>, todoIds: Set<String>): List<DraftEntry> {
        if (drafts.isEmpty() || (noteKeys.isEmpty() && todoIds.isEmpty())) return drafts
        return drafts.filterNot { d ->
            (d.kind == SyncOpKind.NOTE_SAVE && d.entityId in noteKeys) ||
                (d.kind.startsWith("todo.") && d.entityId in todoIds)
        }
    }

    fun discard(cur: WorkspaceSnapshot, id: String): WorkspaceSnapshot =
        if (cur.drafts.none { it.id == id }) cur else cur.copy(drafts = cur.drafts.filterNot { it.id == id })
}
