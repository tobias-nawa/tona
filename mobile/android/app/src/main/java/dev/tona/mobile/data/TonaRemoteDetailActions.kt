// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.R
import dev.tona.mobile.sync.PendingUpload
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.UuidV7
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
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

    private data class StreamReconcileArgs(
        val chatId: String,
        val localReplyDropped: Boolean,
        val transportGen: Long,
        val streamStartSyncGen: Long,
    )

    suspend fun streamLiveMessage(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        prompt: String,
        state: MutableStateFlow<TonaUiState>,
        streamingText: MutableStateFlow<String>,
        stringProvider: (Int) -> String = { "" },
    ) {
        val transportGen = syncEngine.currentTransportGeneration()
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, transportGen)
        val chatId = ensureLiveChat(activeClient, syncEngine, prompt, state, transportGen) ?: return
        if (!isCurrent()) return
        val streamStartSyncGen = syncEngine.currentSyncMutationGeneration()
        val stamp = System.currentTimeMillis().toString()
        val userMsg = ChatMessage(id = "u-$stamp", role = "user", text = prompt)
        val draftMsg = ChatMessage(id = "a-$stamp", role = "assistant", streaming = true)
        streamingText.value = ""
        state.update {
            TonaStateReducers.appendMessages(it, chatId, listOf(userMsg, draftMsg)).copy(isStreaming = true)
        }
        val lastSnapshot = AtomicReference("")
        val scopeDropped = AtomicBoolean(false)
        try {
            var localReplyDropped = false
            val full = try {
                activeClient.streamMessage(chatId, prompt, onLocalScopeDropped = { scopeDropped.set(true) }) { snapshot ->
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
                when {
                    !isCurrent() -> it
                    localReplyDropped -> TonaStateReducers.removeMessage(it, chatId, draftMsg.id).copy(isStreaming = false)
                    else -> TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, full, false).copy(isStreaming = false)
                }
            }
            val args = StreamReconcileArgs(chatId, localReplyDropped, transportGen, streamStartSyncGen)
            reconcileStreamedChat(activeClient, syncEngine, state, args)
        } catch (err: CancellationException) {
            if (isCurrent()) {
                val partial = if (scopeDropped.get()) "" else lastSnapshot.get().ifEmpty { streamingText.value }
                if (streamingText.value == partial) streamingText.value = ""
                state.update { cur ->
                    val updated = if (scopeDropped.get()) {
                        TonaStateReducers.removeMessage(cur, chatId, draftMsg.id)
                    } else {
                        TonaStateReducers.updateStreaming(cur, chatId, draftMsg.id, partial, false)
                    }
                    val stillStreaming = updated.chats.any { c -> c.messages.any { m -> m.streaming } }
                    updated.copy(isStreaming = stillStreaming)
                }
                evictStreamedChatIfRemoved(syncEngine, state, chatId, streamStartSyncGen, ::isCurrent)
            }
            throw err
        } catch (err: Exception) {
            if (!isCurrent()) return
            streamingText.value = ""
            if (isEntityEvictionError(err)) {
                syncEngine.evictCachedChat(chatId, expectedGeneration = transportGen)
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
            evictStreamedChatIfRemoved(syncEngine, state, chatId, streamStartSyncGen, ::isCurrent)
        }
    }

    private fun evictStreamedChatIfRemoved(
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        chatId: String,
        streamStartSyncGen: Long,
        isCurrent: () -> Boolean,
    ) {
        if (syncEngine.currentSyncMutationGeneration() == streamStartSyncGen) return
        if (syncEngine.snapshot.value.chats.any { it.id == chatId && !it.deleted }) return
        state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictChat(cur, chatId) }
    }

    private suspend fun reconcileStreamedChat(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        args: StreamReconcileArgs,
    ) {
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, args.transportGen)
        val getSyncGen = syncEngine.currentSyncMutationGeneration()
        val syncedResult = suspendRunCatching { activeClient.getChat(args.chatId) }
        if (!isCurrent()) return
        if (isEntityEvictionError(syncedResult.exceptionOrNull())) {
            syncEngine.evictCachedChat(args.chatId, expectedGeneration = args.transportGen)
            state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictChat(cur, args.chatId) }
            return
        }
        val synced = syncedResult.getOrNull()
        if (synced != null) {
            val committed = syncEngine.upsertCachedChat(
                synced,
                expectedGeneration = args.transportGen,
                expectedSyncGeneration = getSyncGen,
            )
            if (committed) {
                state.update { cur ->
                    if (!isCurrent() || syncEngine.currentSyncMutationGeneration() != getSyncGen) cur else applySyncedChat(cur, synced)
                }
            } else {
                evictStreamedChatIfRemoved(syncEngine, state, args.chatId, getSyncGen, ::isCurrent)
            }
            return
        }
        val chatInSnapshot = syncEngine.snapshot.value.chats.any { it.id == args.chatId && !it.deleted }
        val genAdvanced = syncEngine.currentSyncMutationGeneration() != args.streamStartSyncGen
        if (!chatInSnapshot || genAdvanced) {
            if (!chatInSnapshot) {
                state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictChat(cur, args.chatId) }
            }
            return
        }
        if (!args.localReplyDropped) {
            state.value.chats.firstOrNull { it.id == args.chatId }?.let { localChat ->
                syncEngine.upsertCachedChat(
                    localChat,
                    expectedGeneration = args.transportGen,
                    expectedSyncGeneration = args.streamStartSyncGen,
                )
            }
        }
    }

    internal fun applySyncedChat(cur: TonaUiState, synced: ChatThread): TonaUiState {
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
    ) {
        // One key per user action: the direct attempt and any queued retry send the same value.
        val key = UuidV7.generate()
        uploadOrQueueDocumentWith(
            activeClient = activeClient,
            syncEngine = syncEngine,
            state = state,
            queuedBanner = queuedBanner,
            upload = { activeClient.uploadDocumentKeyed(filename, bytes, key) },
            queue = { syncGen ->
                syncEngine.queueUpload(filename, mimeType, bytes, suggestedFolder = "Inbox", expectedGeneration = syncGen, idempotencyKey = key)
            },
        )
    }

    suspend fun uploadOrQueueDocumentFile(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        filename: String,
        mimeType: String,
        file: File,
        queuedBanner: String,
    ) {
        // One key per user action: the direct attempt and any queued retry send the same value.
        val key = UuidV7.generate()
        uploadOrQueueDocumentWith(
            activeClient = activeClient,
            syncEngine = syncEngine,
            state = state,
            queuedBanner = queuedBanner,
            upload = { activeClient.uploadDocumentFileKeyed(filename, file, key) },
            queue = { syncGen ->
                syncEngine.queueUploadFile(filename, mimeType, file, suggestedFolder = "Inbox", expectedGeneration = syncGen, idempotencyKey = key)
            },
        )
    }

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
        val transportGen = syncEngine.currentTransportGeneration()
        val syncGen = syncEngine.currentSyncMutationGeneration()
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, transportGen)
        val result = suspendRunCatching { activeClient.getDocument(docId) }
        if (!isCurrent()) return false
        val shouldEvict = isEntityEvictionError(result.exceptionOrNull()) ||
            (result.isSuccess && result.getOrNull() == null)
        if (shouldEvict) {
            syncEngine.evictCachedDocument(docId, expectedGeneration = transportGen)
            if (docPreview?.value?.docId == docId) docPreview.value = null
            state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictDocument(cur, docId) }
            return false
        }
        val detailed = result.getOrNull() ?: return false
        val committed = syncEngine.updateCachedDocument(
            detailed,
            expectedGeneration = transportGen,
            expectedSyncGeneration = syncGen,
        )
        if (!committed) return false
        state.update { cur ->
            if (!isCurrent() || syncEngine.currentSyncMutationGeneration() != syncGen) return@update cur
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
        val transportGen = syncEngine.currentTransportGeneration()
        val syncGen = syncEngine.currentSyncMutationGeneration()
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, transportGen)
        suspendRunCatching { activeClient.loadNoteDetail(note) }.onSuccess { loaded ->
            if (!isCurrent()) return@onSuccess
            val committed = syncEngine.updateCachedNote(
                loaded,
                expectedGeneration = transportGen,
                expectedSyncGeneration = syncGen,
            )
            if (!committed) return@onSuccess
            val resolved = syncEngine.visibleNotes()
                .firstOrNull { it.id == loaded.id || it.path == loaded.path } ?: return@onSuccess
            state.update { cur ->
                if (!isCurrent() || syncEngine.currentSyncMutationGeneration() != syncGen) {
                    cur
                } else {
                    TonaStateReducers.upsertNote(cur, note, resolved)
                }
            }
        }.onFailure { err ->
            if (!isCurrent()) return@onFailure
            if (isEntityEvictionError(err)) {
                evictNoteUnlessPending(syncEngine, state, note, err, transportGen, ::isCurrent)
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
        val transportGen = syncEngine.currentTransportGeneration()
        val syncGen = syncEngine.currentSyncMutationGeneration()
        fun isCurrent(): Boolean = isCurrentSession(activeClient, syncEngine, state, transportGen)
        suspendRunCatching { activeClient.loadNoteVersion(note.path, versionId) }.onSuccess { body ->
            if (!isCurrent()) return@onSuccess
            val patch = { n: NoteItem ->
                n.copy(
                    versions = n.versions.map { v ->
                        if (v.id == versionId) v.copy(body = body, loaded = true) else v
                    },
                )
            }
            // Patch only the version entry on the live note so a concurrent save is not overwritten.
            val liveNote = state.value.notes.firstOrNull { it.id == note.id } ?: return@onSuccess
            val committed = syncEngine.updateCachedNote(
                patch(liveNote),
                expectedGeneration = transportGen,
                expectedSyncGeneration = syncGen,
            )
            if (!committed) return@onSuccess
            state.update { cur ->
                if (!isCurrent() || syncEngine.currentSyncMutationGeneration() != syncGen) {
                    cur
                } else {
                    cur.copy(notes = cur.notes.map { n -> if (n.id == note.id) patch(n) else n })
                }
            }
        }.onFailure { err ->
            if (isEntityEvictionError(err) && isCurrent()) {
                evictNoteUnlessPending(syncEngine, state, note, err, transportGen, ::isCurrent)
            }
        }
    }

    /**
     * A 403/404 on a detail fetch must not discard text the user typed offline. Only a local-scope
     * exclusion may drop a note that still has a queued save.
     */
    internal suspend fun evictNoteUnlessPending(
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        note: NoteItem,
        err: Throwable?,
        transportGen: Long,
        isCurrent: () -> Boolean,
    ) {
        val scopeExcluded = err is LocalScopeExcludedException
        if (!scopeExcluded && syncEngine.hasPendingNoteSave(note.path, note.id)) return
        syncEngine.evictCachedNote(note.path, expectedGeneration = transportGen, localScopeExcluded = scopeExcluded)
        state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictNote(cur, note) }
    }
}
