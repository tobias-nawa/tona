// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.R
import dev.tona.mobile.sync.PendingUpload
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import java.io.File
import java.util.concurrent.atomic.AtomicReference

/**
 * Session-guarded detail hydration, chat streaming, and document upload helpers delegated from
 * [TonaRemoteActions] to keep each file concise.
 */
internal object TonaRemoteDetailActions {
    private fun isCurrentSession(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        syncGen: Long,
    ): Boolean = !activeClient.isDetached() &&
        !state.value.authRevoked &&
        syncEngine.currentTransportGeneration() == syncGen

    suspend fun streamLiveMessage(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        prompt: String,
        state: MutableStateFlow<TonaUiState>,
        streamingText: MutableStateFlow<String>,
        stringProvider: (Int) -> String = { "" },
    ) {
        val syncGen = syncEngine.currentTransportGeneration()
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, syncGen)
        val chatId = ensureLiveChat(activeClient, syncEngine, prompt, state, syncGen) ?: return
        if (!isCurrent()) return
        val stamp = System.currentTimeMillis().toString()
        val userMsg = ChatMessage(id = "u-$stamp", role = "user", text = prompt)
        val draftMsg = ChatMessage(id = "a-$stamp", role = "assistant", streaming = true)
        streamingText.value = ""
        state.update {
            TonaStateReducers.appendMessages(it, chatId, listOf(userMsg, draftMsg)).copy(isStreaming = true)
        }
        val lastSnapshot = AtomicReference("")
        try {
            var localReplyDropped = false
            val full = try {
                activeClient.streamMessage(chatId, prompt) { snapshot ->
                    lastSnapshot.set(snapshot)
                    if (isCurrent()) streamingText.value = snapshot
                }
            } catch (_: LocalScopeReplyExcludedException) {
                localReplyDropped = true
                ""
            }
            if (!isCurrent()) return
            streamingText.value = ""
            state.update {
                if (!isCurrent()) {
                    it
                } else if (localReplyDropped) {
                    TonaStateReducers.removeMessage(it, chatId, draftMsg.id).copy(isStreaming = false)
                } else {
                    TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, full, false).copy(isStreaming = false)
                }
            }
            reconcileStreamedChat(activeClient, syncEngine, chatId, localReplyDropped, state, syncGen)
        } catch (err: CancellationException) {
            if (isCurrent()) {
                val partial = lastSnapshot.get().ifEmpty { streamingText.value }
                if (streamingText.value == partial) streamingText.value = ""
                state.update { cur ->
                    val updated = TonaStateReducers.updateStreaming(cur, chatId, draftMsg.id, partial, false)
                    val stillStreaming = updated.chats.any { c -> c.messages.any { m -> m.streaming } }
                    updated.copy(isStreaming = stillStreaming)
                }
            }
            throw err
        } catch (err: Exception) {
            if (!isCurrent()) return
            streamingText.value = ""
            if (isEntityEvictionError(err)) {
                syncEngine.evictCachedChat(chatId, expectedGeneration = syncGen)
                state.update { cur ->
                    if (!isCurrent()) cur else TonaStateReducers.evictChat(cur, chatId).copy(isStreaming = false)
                }
                return
            }
            val resolved = (err as? TonaApiException)?.resolveMessage(stringProvider)?.takeIf(String::isNotBlank)
            val fallback = resolveLocalizedString(R.string.error_server_unreachable, stringProvider, "Could not reach server.")
            val msg = resolved ?: err.message?.takeIf(String::isNotBlank) ?: fallback
            state.update {
                TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, msg, false).copy(isStreaming = false)
            }
        }
    }

    private suspend fun reconcileStreamedChat(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        chatId: String,
        localReplyDropped: Boolean,
        state: MutableStateFlow<TonaUiState>,
        syncGen: Long,
    ) {
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, syncGen)
        val syncedResult = suspendRunCatching { activeClient.getChat(chatId) }
        if (!isCurrent()) return
        if (isEntityEvictionError(syncedResult.exceptionOrNull())) {
            syncEngine.evictCachedChat(chatId, expectedGeneration = syncGen)
            state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictChat(cur, chatId) }
            return
        }
        val synced = syncedResult.getOrNull()
        if (synced != null) {
            syncEngine.upsertCachedChat(synced, expectedGeneration = syncGen)
            state.update { cur ->
                if (!isCurrent()) cur else applySyncedChat(cur, synced)
            }
        } else if (!localReplyDropped) {
            state.value.chats.firstOrNull { it.id == chatId }?.let { syncEngine.upsertCachedChat(it, expectedGeneration = syncGen) }
        }
    }

    private fun applySyncedChat(cur: TonaUiState, synced: ChatThread): TonaUiState {
        val nextChats = if (cur.chats.any { it.id == synced.id }) {
            cur.chats.map { existing ->
                when {
                    existing.id != synced.id -> existing
                    synced.widgetsLoadFailed -> synced.copy(widgets = existing.widgets, widgetsLoadFailed = false)
                    else -> synced
                }
            }
        } else {
            listOf(synced.copy(widgetsLoadFailed = false)) + cur.chats
        }
        return cur.copy(chats = nextChats)
    }

    private suspend fun ensureLiveChat(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        prompt: String,
        state: MutableStateFlow<TonaUiState>,
        syncGen: Long,
    ): String? {
        state.value.activeChat?.id?.let { return it }
        val created = suspendRunCatching { activeClient.createChat(LocalScopeFilters.titleFromMessage(prompt)) }
            .onFailure { err ->
                if (isCurrentSession(activeClient, syncEngine, state, syncGen)) {
                    state.update { it.copy(errorMessage = err.message) }
                }
            }
            .getOrNull() ?: return null
        if (!isCurrentSession(activeClient, syncEngine, state, syncGen)) return null
        if (created.id.isBlank()) {
            state.update { it.copy(errorMessage = "Server returned a chat without an id.") }
            return null
        }
        syncEngine.upsertCachedChat(created, expectedGeneration = syncGen)
        state.update { cur ->
            cur.copy(chats = listOf(created) + cur.chats.filterNot { it.id == created.id }, activeChatId = created.id)
        }
        return created.id
    }

    suspend fun uploadOrQueueDocument(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        filename: String,
        mimeType: String,
        bytes: ByteArray,
        queuedBanner: String,
    ) = uploadOrQueueDocumentWith(
        activeClient = activeClient,
        syncEngine = syncEngine,
        state = state,
        queuedBanner = queuedBanner,
        upload = { activeClient.uploadDocument(filename, bytes) },
        queue = { syncGen ->
            syncEngine.queueUpload(filename, mimeType, bytes, suggestedFolder = "Inbox", expectedGeneration = syncGen)
        },
    )

    suspend fun uploadOrQueueDocumentFile(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        filename: String,
        mimeType: String,
        file: File,
        queuedBanner: String,
    ) = uploadOrQueueDocumentWith(
        activeClient = activeClient,
        syncEngine = syncEngine,
        state = state,
        queuedBanner = queuedBanner,
        upload = { activeClient.uploadDocumentFile(filename, file) },
        queue = { syncGen ->
            syncEngine.queueUploadFile(filename, mimeType, file, suggestedFolder = "Inbox", expectedGeneration = syncGen)
        },
    )

    private suspend fun uploadOrQueueDocumentWith(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        queuedBanner: String,
        upload: suspend () -> DocumentItem?,
        queue: suspend (Long) -> PendingUpload?,
    ) {
        val syncGen = syncEngine.currentTransportGeneration()
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, syncGen)
        if (!isCurrent()) return
        state.update { it.copy(isBusy = true) }
        try {
            suspendRunCatching { upload() }.onSuccess { doc ->
                if (!isCurrent()) return@onSuccess
                if (doc != null) {
                    syncEngine.updateCachedDocument(doc, expectedGeneration = syncGen)
                    state.update {
                        if (!isCurrent()) return@update it
                        it.copy(
                            documents = listOf(doc) + it.documents.filterNot { existing -> existing.id == doc.id },
                            activeTab = MainTab.DOCS,
                            selectedDocFolder = doc.folder,
                        )
                    }
                } else {
                    state.update { if (!isCurrent()) it else it.copy(activeTab = MainTab.DOCS) }
                }
            }.onFailure { err ->
                if (!isCurrent()) return@onFailure
                val apiCode = (err as? TonaApiException)?.code
                if (state.value.authRevoked || apiCode in ShareBatchUploader.NON_QUEUEABLE_HTTP_CODES) {
                    if (!state.value.authRevoked) {
                        state.update { it.copy(errorMessage = err.message ?: "HTTP ${apiCode ?: 0}") }
                    }
                    return@onFailure
                }
                val queuedResult = suspendRunCatching { queue(syncGen) }
                val queueErr = queuedResult.exceptionOrNull()
                if (queueErr != null) {
                    if (isCurrent()) {
                        val msg = queueErr.message?.takeIf(String::isNotBlank)
                            ?: err.message?.takeIf(String::isNotBlank)
                            ?: "Upload failed."
                        state.update {
                            if (!isCurrent()) it else it.copy(errorMessage = msg, statusBanner = null)
                        }
                    }
                    return@onFailure
                }
                val queued = queuedResult.getOrNull()
                if (queued == null || !isCurrent()) return@onFailure
                state.update {
                    if (!isCurrent()) return@update it
                    it.copy(
                        pendingUploads = syncEngine.snapshot.value.pendingUploads,
                        activeTab = MainTab.DOCS,
                        statusBanner = queuedBanner,
                    )
                }
            }
        } finally {
            if (isCurrent() || state.value.authRevoked) {
                state.update { it.copy(isBusy = false) }
            }
        }
    }

    suspend fun loadDocumentDetailAndCache(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        docId: String,
        state: MutableStateFlow<TonaUiState>,
        docPreview: MutableStateFlow<DocumentPreviewData?>? = null,
    ): Boolean {
        val syncGen = syncEngine.currentTransportGeneration()
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, syncGen)
        val result = suspendRunCatching { activeClient.getDocument(docId) }
        if (!isCurrent()) return false
        val shouldEvict = isEntityEvictionError(result.exceptionOrNull()) ||
            (result.isSuccess && result.getOrNull() == null)
        if (shouldEvict) {
            syncEngine.evictCachedDocument(docId, expectedGeneration = syncGen)
            if (docPreview?.value?.docId == docId) docPreview.value = null
            state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictDocument(cur, docId) }
            return false
        }
        val detailed = result.getOrNull() ?: return false
        syncEngine.updateCachedDocument(detailed, expectedGeneration = syncGen)
        state.update { cur ->
            if (!isCurrent()) return@update cur
            val exists = cur.documents.any { it.id == detailed.id }
            val nextDocs = if (exists) {
                cur.documents.map { if (it.id == detailed.id) TonaStateReducers.mergeDocumentDetail(it, detailed) else it }
            } else {
                listOf(detailed) + cur.documents
            }
            cur.copy(documents = nextDocs)
        }
        return true
    }

    suspend fun loadNoteDetailAndCache(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        note: NoteItem,
        state: MutableStateFlow<TonaUiState>,
    ) {
        val syncGen = syncEngine.currentTransportGeneration()
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, syncGen)
        suspendRunCatching { activeClient.loadNoteDetail(note) }.onSuccess { loaded ->
            if (!isCurrent()) return@onSuccess
            syncEngine.updateCachedNote(loaded, expectedGeneration = syncGen)
            val resolved = syncEngine.visibleNotes()
                .firstOrNull { it.id == loaded.id || it.path == loaded.path } ?: loaded
            state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.upsertNote(cur, note, resolved) }
        }.onFailure { err ->
            if (!isCurrent()) return@onFailure
            if (isEntityEvictionError(err)) {
                syncEngine.evictCachedNote(note.path, expectedGeneration = syncGen)
                state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictNote(cur, note) }
            } else {
                state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.clearMissingActiveNote(cur, note) }
            }
        }
    }

    suspend fun loadNoteVersionBody(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        note: NoteItem,
        versionId: String,
        state: MutableStateFlow<TonaUiState>,
    ) {
        val syncGen = syncEngine.currentTransportGeneration()
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, syncGen)
        suspendRunCatching { activeClient.loadNoteVersion(note.path, versionId) }.onSuccess { body ->
            if (!isCurrent()) return@onSuccess
            val current = state.value.notes.firstOrNull { it.id == note.id } ?: note
            val updatedNote = current.copy(
                versions = current.versions.map { v ->
                    if (v.id == versionId) v.copy(body = body, loaded = true) else v
                },
            )
            syncEngine.updateCachedNote(updatedNote, expectedGeneration = syncGen)
            state.update { cur ->
                if (!isCurrent()) cur else cur.copy(notes = cur.notes.map { n -> if (n.id == updatedNote.id) updatedNote else n })
            }
        }.onFailure { err ->
            if (isEntityEvictionError(err) && isCurrent()) {
                syncEngine.evictCachedNote(note.path, expectedGeneration = syncGen)
                state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictNote(cur, note) }
            }
        }
    }
}
