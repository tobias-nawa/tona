// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import androidx.compose.runtime.Immutable
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.DocumentLineItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoStep
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.Transient
import kotlinx.serialization.json.JsonObject
import java.io.File

object SyncOpKind {
    const val TODO_UPSERT = "todo.upsert"
    const val TODO_PATCH = "todo.patch"
    const val TODO_DELETE = "todo.delete"
    const val TODO_REORDER = "todo.reorder"
    const val NOTE_SAVE = "note.save"
}

@Serializable
data class SyncOperation(
    @SerialName("op_id") val opId: String,
    val kind: String,
    @SerialName("entity_id") val entityId: String,
    @SerialName("ts_ms") val timestampMs: Long,
    @SerialName("base_rev") val baseRev: Long = 0L,
    val payload: JsonObject = JsonObject(emptyMap()),
    /** Set before the first push; the server may have applied the op even if the response was lost. */
    @SerialName("sent_attempted") val sentAttempted: Boolean = false,
)

@Immutable
@Serializable
data class PendingUpload(
    val id: String,
    val filename: String,
    @SerialName("mime_type") val mimeType: String,
    @SerialName("relative_file") val relativeFile: String,
    @SerialName("size_bytes") val sizeBytes: Long,
    @SerialName("suggested_folder") val suggestedFolder: String = "Inbox",
    @SerialName("created_at_ms") val createdAtMs: Long,
)

@Serializable
data class CachedTodoStep(
    val text: String,
    val done: Boolean,
)

@Serializable
data class CachedTodo(
    val id: String,
    val title: String,
    val done: Boolean,
    val bucket: String = "today",
    val due: String = "",
    @SerialName("list_name") val listName: String = "General",
    @SerialName("sort_key") val sortKey: String = "V",
    @SerialName("field_clocks") val fieldClocks: Map<String, Long> = emptyMap(),
    @SerialName("deleted_at") val deletedAt: Long? = null,
    @SerialName("sync_rev") val syncRev: Long = 0L,
    @SerialName("source_type") val sourceType: String? = null,
    @SerialName("source_id") val sourceId: String? = null,
    @SerialName("source_label") val sourceLabel: String? = null,
    val steps: List<CachedTodoStep> = emptyList(),
    @Transient val localScopeExcluded: Boolean = false,
) {
    fun isLocalScopeExcluded(): Boolean = localScopeExcluded || deletedAt == SyncWireMappers.LOCAL_SCOPE_TOMBSTONE_MS

    fun toTodoItem(pendingSync: Boolean = false): TodoItem = TodoItem(
        id = id,
        title = title,
        done = done,
        bucket = bucket,
        due = due,
        listName = listName,
        sourceType = sourceType,
        sourceId = sourceId,
        sourceLabel = sourceLabel,
        steps = steps.map { TodoStep(it.text, it.done) },
        sortKey = sortKey,
        fieldClocks = fieldClocks,
        deletedAt = deletedAt,
        syncRev = syncRev,
        pendingSync = pendingSync,
    )

    companion object {
        fun fromTodoItem(item: TodoItem): CachedTodo = CachedTodo(
            id = item.id,
            title = item.title,
            done = item.done,
            bucket = item.bucket,
            due = item.due,
            listName = item.listName,
            sortKey = item.sortKey,
            fieldClocks = item.fieldClocks,
            deletedAt = item.deletedAt,
            syncRev = item.syncRev,
            sourceType = item.sourceType,
            sourceId = item.sourceId,
            sourceLabel = item.sourceLabel,
            steps = item.steps.map { CachedTodoStep(it.text, it.done) },
        )
    }
}

@Serializable
data class CachedNoteVersion(
    val id: String,
    val label: String,
    val body: String,
    val loaded: Boolean = body.isNotEmpty(),
) {
    fun toNoteVersion(): NoteVersion = NoteVersion(id = id, label = label, body = body, loaded = loaded)

    companion object {
        fun fromNoteVersion(version: NoteVersion): CachedNoteVersion = CachedNoteVersion(
            id = version.id,
            label = version.label,
            body = version.body,
            loaded = version.loaded,
        )
    }
}

internal fun NoteVersion.toCached(): CachedNoteVersion = CachedNoteVersion.fromNoteVersion(this)

@Serializable
data class CachedNote(
    val id: String,
    val path: String,
    val title: String,
    val content: String = "",
    @SerialName("sync_rev") val syncRev: Long = 0L,
    @SerialName("content_rev") val contentRev: String = "",
    @SerialName("updated_at") val updatedAt: Long = 0L,
    @SerialName("updated_label") val updatedLabel: String = "",
    val versions: List<CachedNoteVersion> = emptyList(),
    val deleted: Boolean = false,
    @SerialName("body_loaded") val bodyLoaded: Boolean = content.isNotEmpty() || versions.any { it.id == "current" && it.loaded },
    @Transient val localScopeExcluded: Boolean = false,
) {
    fun toNoteItem(pendingSync: Boolean = false): NoteItem {
        val resolvedVersions = versions.ifEmpty {
            listOf(CachedNoteVersion(id = "current", label = LABEL_CURRENT, body = content, loaded = bodyLoaded))
        }.map { it.toNoteVersion() }
        return NoteItem(
            id = id,
            path = path,
            title = title,
            updated = updatedLabel.ifBlank { LABEL_RECENT },
            rev = contentRev,
            syncRev = syncRev,
            versions = resolvedVersions,
            pendingSync = pendingSync,
        )
    }

    companion object {
        const val LABEL_JUST_NOW = "@just_now"
        const val LABEL_RECENT = "@recent"
        const val LABEL_CURRENT = "@current"

        fun fromNoteItem(item: NoteItem, updatedAt: Long = System.currentTimeMillis()): CachedNote {
            val latest = item.versions.lastOrNull()
            val content = latest?.body.orEmpty()
            return CachedNote(
                id = item.id,
                path = item.path,
                title = item.title,
                content = content,
                syncRev = item.syncRev,
                contentRev = item.rev,
                updatedAt = updatedAt,
                updatedLabel = item.updated,
                versions = item.versions.map { it.toCached() },
                bodyLoaded = content.isNotEmpty() || (latest?.loaded == true),
            )
        }
    }
}

@Serializable
data class CachedDocumentLine(
    val label: String,
    val amount: String,
)

@Serializable
data class CachedDocument(
    val id: String,
    val title: String,
    val filename: String,
    val folder: String,
    val date: String,
    val amount: String,
    val pages: Int = 1,
    val summary: String = "",
    @SerialName("line_items") val lineItems: List<CachedDocumentLine> = emptyList(),
    val deleted: Boolean = false,
) {
    fun toDocumentItem(): DocumentItem = DocumentItem(
        id = id,
        title = title,
        filename = filename,
        folder = folder,
        date = date,
        amount = amount,
        pages = pages,
        summary = summary,
        lineItems = lineItems.map { DocumentLineItem(it.label, it.amount) },
    )

    companion object {
        fun fromDocumentItem(item: DocumentItem): CachedDocument = CachedDocument(
            id = item.id,
            title = item.title,
            filename = item.filename,
            folder = item.folder,
            date = item.date,
            amount = item.amount,
            pages = item.pages,
            summary = item.summary,
            lineItems = item.lineItems.map { CachedDocumentLine(it.label, it.amount) },
        )
    }
}

@Serializable
data class CachedChatMessage(
    val id: String,
    val role: String,
    val text: String,
)

@Serializable
data class CachedChat(
    val id: String,
    val title: String,
    val group: String = "today",
    val updated: String = "",
    val messages: List<CachedChatMessage> = emptyList(),
    val deleted: Boolean = false,
    @SerialName("messages_loaded") val messagesLoaded: Boolean = messages.isNotEmpty(),
    @SerialName("updated_at") val updatedAt: String = "",
    @SerialName("detail_invalidated") val detailInvalidated: Boolean = false,
) {
    fun toChatThread(): ChatThread = ChatThread(
        id = id,
        title = title,
        group = group,
        updated = updated,
        messages = messages.map { ChatMessage(id = it.id, role = it.role, text = it.text) },
        widgets = emptyList(),
        // Offline cache omits citations, paragraphs, and canvas widgets; only live getChat responses are authoritative.
        messagesLoaded = false,
        updatedAt = updatedAt,
    )

    companion object {
        fun fromChatThread(chat: ChatThread): CachedChat = CachedChat(
            id = chat.id,
            title = chat.title,
            group = chat.group,
            updated = chat.updated,
            messages = chat.messages.map { CachedChatMessage(it.id, it.role, it.text) },
            messagesLoaded = chat.messagesLoaded,
            updatedAt = chat.updatedAt,
        )
    }
}

@Immutable
@Serializable
data class QuarantinedSyncOp(
    @SerialName("op_id") val opId: String,
    val kind: String,
    @SerialName("entity_id") val entityId: String,
    val error: String = "",
    @SerialName("quarantined_at_ms") val quarantinedAtMs: Long = 0L,
    /** Text of a rejected note.save so the user's edit stays recoverable. */
    @SerialName("draft_text") val draftText: String = "",
)

@Immutable
@Serializable
data class NoteConflictNotice(
    @SerialName("original_path") val originalPath: String,
    @SerialName("conflict_path") val conflictPath: String,
)

@Serializable
data class WorkspaceSnapshot(
    @SerialName("client_id") val clientId: String = UuidV7.generate(),
    @SerialName("sync_cursor") val syncCursor: Long = 0L,
    @SerialName("sync_epoch") val syncEpoch: String = "",
    val todos: List<CachedTodo> = emptyList(),
    val notes: List<CachedNote> = emptyList(),
    val documents: List<CachedDocument> = emptyList(),
    val chats: List<CachedChat> = emptyList(),
    val outbox: List<SyncOperation> = emptyList(),
    @SerialName("quarantined_ops") val quarantinedOps: List<QuarantinedSyncOp> = emptyList(),
    @SerialName("conflict_notices") val conflictNotices: List<NoteConflictNotice> = emptyList(),
    /** Text of edits that could not be queued or were rejected; kept until the user copies or discards it. */
    val drafts: List<DraftEntry> = emptyList(),
    @SerialName("pending_uploads") val pendingUploads: List<PendingUpload> = emptyList(),
    @SerialName("last_sync_epoch_ms") val lastSyncEpochMs: Long = 0L,
    @SerialName("needs_reset_pull") val needsResetPull: Boolean = false,
)

internal data class NoteSaveRequest(
    val note: NoteItem,
    val body: String,
    val versionIndex: Int,
    val baseSyncRev: Long? = null,
    val baseContentRev: String? = null,
)

data class TodoFieldPatch(
    val title: String? = null,
    val done: Boolean? = null,
    val due: String? = null,
    val bucket: String? = null,
    val listName: String? = null,
    val steps: List<TodoStep>? = null,
    val toggleStepIndex: Int? = null,
    val appendStepText: String? = null,
)

data class SyncPushOpResult(
    val opId: String,
    val status: String,
    val rev: Long = 0L,
    val conflictCopyPath: String? = null,
    val error: String? = null,
)

data class SyncPushResponse(
    val results: List<SyncPushOpResult>,
    val serverCursor: Long = 0L,
    val protocolVersion: Int = 1,
)

data class SyncDeltaResponse(
    val cursor: Long,
    val epoch: String = "",
    val reset: Boolean = false,
    val todos: List<CachedTodo> = emptyList(),
    val notes: List<CachedNote> = emptyList(),
    val documents: List<CachedDocument> = emptyList(),
    val chats: List<CachedChat> = emptyList(),
    val protocolVersion: Int = 1,
)

@Immutable
sealed interface SyncPhase {
    @Immutable
    data object Synced : SyncPhase

    @Immutable
    data object Syncing : SyncPhase

    @Immutable
    data class Offline(val pendingCount: Int) : SyncPhase

    @Immutable
    data class Error(val message: String) : SyncPhase
}

@Immutable
data class SyncStatus(
    val isOnline: Boolean = true,
    val pendingCount: Int = 0,
    val pendingUploadsCount: Int = 0,
    val lastSyncEpochMs: Long = 0L,
    val phase: SyncPhase = SyncPhase.Synced,
    val conflictCopies: List<String> = emptyList(),
    val rejectedNotices: List<String> = emptyList(),
    val pullGeneration: Long = 0L,
) {
    val totalPending: Int get() = pendingCount + pendingUploadsCount
}

interface SyncTransport {
    suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse

    suspend fun pullSync(since: Long, epoch: String = ""): SyncDeltaResponse

    suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem?

    suspend fun uploadDocumentFile(filename: String, file: File): DocumentItem? =
        uploadDocument(filename, file.readBytes())

    /** Upload that carries a stable `Idempotency-Key` so a retry after a lost response returns the same document. */
    suspend fun uploadDocumentKeyed(filename: String, bytes: ByteArray, idempotencyKey: String): DocumentItem? =
        uploadDocument(filename, bytes)

    suspend fun uploadDocumentFileKeyed(filename: String, file: File, idempotencyKey: String): DocumentItem? =
        uploadDocumentFile(filename, file)
}

internal fun buildSyncStatus(
    snap: WorkspaceSnapshot,
    online: Boolean,
    syncing: Boolean,
    conflicts: List<String> = snap.conflictNotices.map { it.conflictPath },
    rejected: List<String> = emptyList(),
    pullGeneration: Long = 0L,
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
        pullGeneration = pullGeneration,
    )
}
