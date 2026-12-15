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
    private var detailJob: Job? = null
    private var activeReloadNoteId: String? = null
    private var activeReloadChatId: String? = null

    init {
        host.registerSessionReset {
            detailJob = null
            activeReloadNoteId = null
            activeReloadChatId = null
        }
    }

    fun selectTab(tab: MainTab) = host.state.update {
        it.copy(
            activeTab = tab,
            activeTodoId = null,
            activeDocId = null,
            activeNoteId = null,
            canvasOpen = false,
        )
    }

    fun startNewChat() {
        onCancelStream()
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
        if (deduplicate && detailJob?.isActive == true && activeReloadChatId == chatId) return
        val gen = host.sessionGeneration
        val syncGen = syncEngine.currentTransportGeneration()
        activeReloadChatId = chatId
        detailJob?.cancel()
        detailJob = host.launchSession {
            try {
                suspendRunCatching { activeClient.getChat(chatId) }.onSuccess { full ->
                    if (!host.isCurrentSession(gen, activeClient)) return@onSuccess
                    syncEngine.upsertCachedChat(full, expectedGeneration = syncGen)
                    host.state.update { cur ->
                        if (!host.isCurrentSession(gen, activeClient)) {
                            cur
                        } else {
                            cur.copy(
                                chats = cur.chats.map { existing ->
                                    if (existing.id != full.id) {
                                        existing
                                    } else if (full.widgetsLoadFailed) {
                                        full.copy(widgets = existing.widgets, widgetsLoadFailed = false)
                                    } else {
                                        full
                                    }
                                },
                            )
                        }
                    }
                }.onFailure { err ->
                    if (isEntityEvictionError(err) && host.isCurrentSession(gen, activeClient)) {
                        syncEngine.evictCachedChat(chatId, expectedGeneration = syncGen)
                        host.state.update { cur ->
                            if (!host.isCurrentSession(gen, activeClient)) cur else TonaStateReducers.evictChat(cur, chatId)
                        }
                    }
                }
            } finally {
                if (activeReloadChatId == chatId) activeReloadChatId = null
            }
        }
    }

    fun setCanvasOpen(open: Boolean) = host.state.update { it.copy(canvasOpen = open) }

    fun setTodoView(filter: TodoViewFilter) = host.state.update { it.copy(todoView = filter) }

    fun openTodo(id: String?) = host.state.update { it.copy(activeTodoId = id) }

    fun setDocFolder(folder: String) = host.state.update { it.copy(selectedDocFolder = folder) }

    fun openDocument(docId: String?) {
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
        detailJob?.cancel()
        detailJob = host.launchSession {
            val loaded = TonaRemoteActions.loadDocumentDetailAndCache(activeClient, syncEngine, id, host.state, host.docPreview)
            if (!loaded || !host.isCurrentSession(gen, activeClient) || host.state.value.activeDocId != id) {
                if (host.docPreview.value?.docId == id) host.docPreview.value = null
                return@launchSession
            }
            val bytes = suspendRunCatching { activeClient.fetchDocumentPreview(id) }.getOrNull()
            if (bytes != null && host.isCurrentSession(gen, activeClient) && host.state.value.activeDocId == id) {
                host.docPreview.value = DocumentPreviewData(docId = id, page = 1, bytes = bytes)
            }
        }
    }

    fun openNote(noteId: String?) {
        val normalizedId = noteId?.substringBefore("#")
        if (normalizedId == null) {
            host.state.update { it.copy(activeNoteId = null, activeTodoId = null, activeDocId = null) }
            return
        }
        val cached = host.state.value.notes.firstOrNull { it.id == normalizedId || it.path == normalizedId }
            ?: syncEngine.visibleNotes().firstOrNull { it.id == normalizedId || it.path == normalizedId }
        val activeClient = host.client
        val canFetch = activeClient != null && syncEngine.isOnline()
        if (cached == null && !canFetch) {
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
        if (activeClient == null || !syncEngine.isOnline()) return
        activeReloadNoteId = targetNote.id
        detailJob?.cancel()
        detailJob = host.launchSession {
            try {
                TonaRemoteActions.loadNoteDetailAndCache(activeClient, syncEngine, targetNote, host.state)
            } finally {
                if (activeReloadNoteId == targetNote.id) activeReloadNoteId = null
            }
        }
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
        if (detailJob?.isActive == true && activeReloadNoteId == note.id) return
        activeReloadNoteId = note.id
        detailJob?.cancel()
        detailJob = host.launchSession {
            try {
                TonaRemoteActions.loadNoteDetailAndCache(activeClient, syncEngine, note, host.state)
            } finally {
                if (activeReloadNoteId == note.id) activeReloadNoteId = null
            }
        }
    }

    fun loadNoteVersion(noteId: String, versionId: String) {
        val activeClient = host.client ?: return
        if (!syncEngine.isOnline()) return
        val note = host.state.value.notes.firstOrNull { it.id == noteId } ?: return
        val version = note.versions.firstOrNull { it.id == versionId } ?: return
        if (version.loaded) return
        if (versionId == "current" || versionId == "latest") {
            reloadNoteIfUnloaded(note.id)
            return
        }
        activeReloadNoteId = null
        detailJob?.cancel()
        detailJob = host.launchSession {
            TonaRemoteActions.loadNoteVersionBody(activeClient, syncEngine, note, versionId, host.state)
        }
    }

    fun openChatForContext() = host.state.update {
        it.copy(activeTab = MainTab.CHAT, activeTodoId = null, activeDocId = null)
    }

    fun showBanner(message: String) = host.state.update { it.copy(statusBanner = message) }

    fun clearBanner() = host.state.update { it.copy(statusBanner = null, errorMessage = null) }
}
