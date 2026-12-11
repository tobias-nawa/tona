// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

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
) {
    private var detailJob: Job? = null

    init {
        host.registerSessionReset { detailJob = null }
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

    fun startNewChat() = host.state.update {
        it.copy(activeChatId = null, canvasOpen = false, activeTab = MainTab.CHAT)
    }

    fun selectChat(chatId: String) {
        host.state.update { it.copy(activeChatId = chatId, activeTab = MainTab.CHAT) }
        val activeClient = host.client ?: return
        if (!syncEngine.isOnline()) return
        detailJob?.cancel()
        detailJob = host.launchSession {
            suspendRunCatching { activeClient.getChat(chatId) }.onSuccess { full ->
                host.state.update { cur ->
                    cur.copy(chats = cur.chats.map { if (it.id == full.id) full else it })
                }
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
        detailJob?.cancel()
        detailJob = host.launchSession {
            val bytes = suspendRunCatching { activeClient.fetchDocumentPreview(id) }.getOrNull()
            if (bytes != null && host.state.value.activeDocId == id) {
                host.docPreview.value = DocumentPreviewData(docId = id, page = 1, bytes = bytes)
            }
        }
    }

    fun openNote(noteId: String?) {
        host.state.update {
            it.copy(
                activeNoteId = noteId,
                activeTab = if (noteId != null) MainTab.NOTES else it.activeTab,
                activeTodoId = null,
                activeDocId = null,
            )
        }
        val id = noteId ?: return
        val activeClient = host.client ?: return
        if (!syncEngine.isOnline()) return
        val note = host.state.value.notes.firstOrNull { it.id == id } ?: return
        detailJob?.cancel()
        detailJob = host.launchSession {
            TonaRemoteActions.loadNoteDetailAndCache(activeClient, syncEngine, note, host.state)
        }
    }

    fun loadNoteVersion(noteId: String, versionId: String) {
        val activeClient = host.client ?: return
        if (!syncEngine.isOnline()) return
        val note = host.state.value.notes.firstOrNull { it.id == noteId } ?: return
        if (note.versions.firstOrNull { it.id == versionId }?.loaded != false) return
        detailJob?.cancel()
        detailJob = host.launchSession {
            TonaRemoteActions.loadNoteVersionBody(activeClient, note, versionId, host.state)
        }
    }

    fun openChatForContext() = host.state.update {
        it.copy(activeTab = MainTab.CHAT, activeTodoId = null, activeDocId = null)
    }

    fun showBanner(message: String) = host.state.update { it.copy(statusBanner = message) }

    fun clearBanner() = host.state.update { it.copy(statusBanner = null, errorMessage = null) }
}
