// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.update

/**
 * Coordinates tab selection, active detail selection, remote detail hydration (chat, document
 * preview, note detail, note versions), canvas sheet visibility, and status banners.
 */
internal class NavigationCoordinator(
    private val host: SessionHost,
    private val syncEngine: SyncEngine,
    private val onCancelStream: () -> Unit = {},
) {
    private var chatDetailJob: Job? = null
    private var docDetailJob: Job? = null
    private var noteDetailJob: Job? = null
    private var activeReloadNoteId: String? = null
    private var activeReloadNoteSyncGen: Long = -1L
    private var activeReloadChatId: String? = null
    private var activeReloadChatSyncGen: Long = -1L
    private var chatReloadSeq: Long = 0L
    private var noteReloadSeq: Long = 0L

    init {
        host.registerSessionReset { cancelDetailJobs() }
    }

    private fun cancelChatDetailJob() {
        chatReloadSeq++
        chatDetailJob?.cancel()
        chatDetailJob = null
        activeReloadChatId = null
        activeReloadChatSyncGen = -1L
    }

    private fun cancelDocDetailJob() {
        docDetailJob?.cancel()
        docDetailJob = null
    }

    private fun cancelNoteDetailJob() {
        noteReloadSeq++
        noteDetailJob?.cancel()
        noteDetailJob = null
        activeReloadNoteId = null
        activeReloadNoteSyncGen = -1L
    }

    private fun cancelDetailJobs() {
        cancelChatDetailJob()
        cancelDocDetailJob()
        cancelNoteDetailJob()
    }

    fun selectTab(tab: MainTab) {
        cancelDocDetailJob()
        cancelNoteDetailJob()
        host.docPreview.value = null
        host.state.update {
            it.copy(
                activeTab = tab,
                activeTodoId = null,
                activeDocId = null,
                activeNoteId = null,
                canvasOpen = false,
            )
        }
    }

    fun startNewChat() {
        onCancelStream()
        cancelChatDetailJob()
        host.state.update {
            it.copy(activeChatId = null, canvasOpen = false, activeTab = MainTab.CHAT, isStreaming = false)
        }
    }

    fun selectChat(chatId: String) {
        if (host.state.value.activeChatId != chatId) {
            onCancelStream()
        }
        host.state.update { it.copy(activeChatId = chatId, activeTab = MainTab.CHAT) }
        hydrateChat(chatId, deduplicate = false)
    }

    fun reloadChatIfInvalidated(chatId: String) {
        if (host.state.value.isStreaming) return
        if (host.state.value.activeChatId != chatId) return
        hydrateChat(chatId, deduplicate = true)
    }

    private fun hydrateChat(chatId: String, deduplicate: Boolean) {
        val activeClient = host.client ?: return
        if (!syncEngine.isOnline()) return
        val syncGen = syncEngine.currentSyncMutationGeneration()
        if (deduplicate && chatDetailJob?.isActive == true && activeReloadChatId == chatId && activeReloadChatSyncGen == syncGen) return
        val gen = host.sessionGeneration
        val transportGen = syncEngine.currentTransportGeneration()
        val seq = ++chatReloadSeq
        activeReloadChatId = chatId
        activeReloadChatSyncGen = syncGen
        chatDetailJob?.cancel()
        chatDetailJob = host.launchSession {
            try {
                suspendRunCatching { activeClient.getChat(chatId) }.onSuccess { full ->
                    if (!host.isCurrentSession(gen, activeClient)) return@onSuccess
                    val committed = syncEngine.upsertCachedChat(
                        full,
                        expectedGeneration = transportGen,
                        expectedSyncGeneration = syncGen,
                    )
                    if (!committed) return@onSuccess
                    host.state.update { cur ->
                        if (!host.isCurrentSession(gen, activeClient) || syncEngine.currentSyncMutationGeneration() != syncGen) {
                            cur
                        } else {
                            cur.copy(chats = upsertHydratedChat(cur.chats, full))
                        }
                    }
                }.onFailure { err ->
                    if (isEntityEvictionError(err) && host.isCurrentSession(gen, activeClient)) {
                        syncEngine.evictCachedChat(chatId, expectedGeneration = transportGen)
                        host.state.update { cur ->
                            if (!host.isCurrentSession(gen, activeClient)) cur else TonaStateReducers.evictChat(cur, chatId)
                        }
                    }
                }
            } finally {
                if (chatReloadSeq == seq) {
                    activeReloadChatId = null
                    activeReloadChatSyncGen = -1L
                }
            }
        }
    }

    private fun upsertHydratedChat(chats: List<ChatThread>, full: ChatThread): List<ChatThread> {
        if (chats.any { it.id == full.id }) {
            return chats.map { existing ->
                when {
                    existing.id != full.id -> existing
                    full.widgetsLoadFailed -> full.copy(widgets = existing.widgets, widgetsLoadFailed = false)
                    else -> full
                }
            }
        }
        return listOf(full.copy(widgetsLoadFailed = false)) + chats
    }

    fun setCanvasOpen(open: Boolean) = host.state.update { it.copy(canvasOpen = open) }

    fun setTodoView(filter: TodoViewFilter) = host.state.update { it.copy(todoView = filter) }

    fun openTodo(id: String?) = host.state.update {
        it.copy(
            activeTodoId = id,
            activeTab = if (id != null) MainTab.TODOS else it.activeTab,
            activeDocId = if (id != null) null else it.activeDocId,
            activeNoteId = if (id != null) null else it.activeNoteId,
        )
    }

    fun setDocFolder(folder: String) = host.state.update { it.copy(selectedDocFolder = folder) }

    fun openDocument(docId: String?) {
        cancelDocDetailJob()
        host.docPreview.value = null
        host.state.update {
            it.copy(
                activeDocId = docId,
                activeTab = if (docId != null) MainTab.DOCS else it.activeTab,
                activeTodoId = null,
                activeNoteId = null,
            )
        }
        val id = docId ?: return
        val activeClient = host.client ?: return
        if (!syncEngine.isOnline()) return
        val gen = host.sessionGeneration
        docDetailJob = host.launchSession {
            val loaded = TonaRemoteActions.loadDocumentDetailAndCache(activeClient, syncEngine, id, host.state, host.docPreview)
            if (!loaded || !host.isCurrentSession(gen, activeClient) || host.state.value.activeDocId != id) {
                if (host.docPreview.value?.docId == id) host.docPreview.value = null
                return@launchSession
            }
            val previewSyncGen = syncEngine.currentSyncMutationGeneration()
            val bytes = suspendRunCatching { activeClient.fetchDocumentPreview(id) }.getOrNull()
            if (
                bytes != null &&
                host.isCurrentSession(gen, activeClient) &&
                syncEngine.currentSyncMutationGeneration() == previewSyncGen &&
                host.state.value.activeDocId == id &&
                syncEngine.visibleDocuments().any { it.id == id }
            ) {
                host.docPreview.value = DocumentPreviewData(docId = id, page = 1, bytes = bytes)
            }
        }
    }

    fun openNote(noteId: String?) {
        val normalizedId = noteId?.substringBefore("#")
        if (normalizedId == null) {
            cancelNoteDetailJob()
            host.state.update { it.copy(activeNoteId = null, activeTodoId = null, activeDocId = null) }
            return
        }
        val cached = host.state.value.notes.firstOrNull { it.id == normalizedId || it.path == normalizedId }
            ?: syncEngine.visibleNotes().firstOrNull { it.id == normalizedId || it.path == normalizedId }
        val activeClient = host.client
        val canFetch = activeClient != null && syncEngine.isOnline()
        if (cached == null && !canFetch) {
            cancelNoteDetailJob()
            host.state.update {
                it.copy(
                    activeNoteId = null,
                    activeTab = MainTab.NOTES,
                    activeTodoId = null,
                    activeDocId = null,
                )
            }
            return
        }
        val targetNote = cached ?: placeholderNote(normalizedId)
        host.state.update {
            it.copy(
                activeNoteId = targetNote.id,
                activeTab = MainTab.NOTES,
                activeTodoId = null,
                activeDocId = null,
            )
        }
        if (activeClient == null || !syncEngine.isOnline()) {
            cancelNoteDetailJob()
            return
        }
        // A queued save is the newest text; a detail fetch could 404 or overwrite it.
        if (targetNote.pendingSync) {
            cancelNoteDetailJob()
            return
        }
        launchNoteDetailLoad(activeClient, targetNote)
    }

    private fun placeholderNote(id: String): NoteItem = NoteItem(
        id = id,
        path = id,
        title = id.substringAfterLast('/'),
        updated = CachedNote.LABEL_RECENT,
        versions = listOf(
            NoteVersion(
                id = "current",
                label = CachedNote.LABEL_CURRENT,
                body = "",
                loaded = false,
            ),
        ),
    )

    fun reloadNoteIfUnloaded(noteId: String) {
        val activeClient = host.client ?: return
        if (!syncEngine.isOnline()) return
        val note = host.state.value.notes.firstOrNull { it.id == noteId || it.path == noteId } ?: return
        if (note.pendingSync) return
        val latest = note.versions.lastOrNull()
        if (latest != null && latest.loaded) return
        val curSyncGen = syncEngine.currentSyncMutationGeneration()
        if (noteDetailJob?.isActive == true && activeReloadNoteId == note.id && activeReloadNoteSyncGen == curSyncGen) return
        launchNoteDetailLoad(activeClient, note)
    }

    private fun launchNoteDetailLoad(activeClient: TonaClient, note: NoteItem) {
        val seq = ++noteReloadSeq
        activeReloadNoteId = note.id
        activeReloadNoteSyncGen = syncEngine.currentSyncMutationGeneration()
        noteDetailJob?.cancel()
        noteDetailJob = host.launchSession {
            try {
                TonaRemoteActions.loadNoteDetailAndCache(activeClient, syncEngine, note, host.state)
            } finally {
                if (noteReloadSeq == seq) {
                    activeReloadNoteId = null
                    activeReloadNoteSyncGen = -1L
                }
            }
        }
    }

    fun loadNoteVersion(noteId: String, versionId: String) {
        val activeClient = host.client ?: return
        if (!syncEngine.isOnline()) return
        val note = host.state.value.notes.firstOrNull { it.id == noteId } ?: return
        val version = note.versions.firstOrNull { it.id == versionId } ?: return
        if (version.loaded || note.pendingSync) return
        if (versionId == "current" || versionId == "latest") {
            reloadNoteIfUnloaded(note.id)
            return
        }
        cancelNoteDetailJob()
        noteDetailJob = host.launchSession {
            TonaRemoteActions.loadNoteVersionBody(activeClient, syncEngine, note, versionId, host.state)
        }
    }

    fun openChatForContext() {
        cancelDocDetailJob()
        host.docPreview.value = null
        host.state.update {
            it.copy(activeTab = MainTab.CHAT, activeTodoId = null, activeDocId = null)
        }
    }

    fun showBanner(message: String) = host.state.update { it.copy(statusBanner = message) }

    fun clearBanner() = host.state.update { it.copy(statusBanner = null, errorMessage = null) }
}
