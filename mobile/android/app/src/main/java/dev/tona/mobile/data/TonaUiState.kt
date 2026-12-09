// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.PendingUpload
import dev.tona.mobile.sync.SyncStatus

data class TonaUiState(
    val showOnboarding: Boolean = true,
    val offlineDemo: Boolean = false,
    val isLocked: Boolean = false,
    val biometricEnabled: Boolean = false,
    val biometricError: String? = null,
    val language: AppLanguage = AppLanguage.EN,
    val themeMode: AppThemeMode = AppThemeMode.SYSTEM,
    val activeTab: MainTab = MainTab.CHAT,
    val server: ServerProfile = ServerProfile(
        name = "Studio Workstation",
        baseUrl = "http://192.168.1.50:8667",
        hostLabel = "192.168.1.50:8667",
        transport = "LAN",
    ),
    val discoveredServers: List<DiscoveredServer> = emptyList(),
    val models: List<ModelOption> = DemoRepository.demoModels,
    val activeModel: String = DemoRepository.demoModels.first().name,
    val chats: List<ChatThread> = emptyList(),
    val activeChatId: String? = null,
    val canvasOpen: Boolean = false,
    val todos: List<TodoItem> = emptyList(),
    val todoView: TodoViewFilter = TodoViewFilter.TODAY,
    val activeTodoId: String? = null,
    val documents: List<DocumentItem> = emptyList(),
    val pendingUploads: List<PendingUpload> = emptyList(),
    val selectedDocFolder: String = "all",
    val activeDocId: String? = null,
    val docPreviewBytes: ByteArray? = null,
    val notes: List<NoteItem> = emptyList(),
    val activeNoteId: String? = null,
    val searchQuery: String = "",
    val searchHits: List<SearchHitItem> = emptyList(),
    val syncStatus: SyncStatus = SyncStatus(),
    val compatibility: CompatibilityState = CompatibilityState.Unknown,
    val authRevoked: Boolean = false,
    val isBusy: Boolean = false,
    val errorMessage: String? = null,
    val statusBanner: String? = null,
) {
    val activeChat: ChatThread?
        get() = chats.firstOrNull { it.id == activeChatId }

    val activeTodo: TodoItem?
        get() = todos.firstOrNull { it.id == activeTodoId }

    val activeDocument: DocumentItem?
        get() = documents.firstOrNull { it.id == activeDocId }

    val activeNote: NoteItem?
        get() = notes.firstOrNull { it.id == activeNoteId }

    /** True when the app is offline and host-only AI features (LLM chat, voice, AI ask) cannot run. */
    val hostOnlyActionsDisabled: Boolean
        get() = !syncStatus.isOnline && !offlineDemo

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is TonaUiState) return false
        return showOnboarding == other.showOnboarding &&
            offlineDemo == other.offlineDemo &&
            isLocked == other.isLocked &&
            biometricEnabled == other.biometricEnabled &&
            biometricError == other.biometricError &&
            language == other.language &&
            themeMode == other.themeMode &&
            activeTab == other.activeTab &&
            server == other.server &&
            discoveredServers == other.discoveredServers &&
            models == other.models &&
            activeModel == other.activeModel &&
            chats == other.chats &&
            activeChatId == other.activeChatId &&
            canvasOpen == other.canvasOpen &&
            todos == other.todos &&
            todoView == other.todoView &&
            activeTodoId == other.activeTodoId &&
            documents == other.documents &&
            pendingUploads == other.pendingUploads &&
            selectedDocFolder == other.selectedDocFolder &&
            activeDocId == other.activeDocId &&
            (docPreviewBytes contentEquals other.docPreviewBytes) &&
            notes == other.notes &&
            activeNoteId == other.activeNoteId &&
            searchQuery == other.searchQuery &&
            searchHits == other.searchHits &&
            syncStatus == other.syncStatus &&
            compatibility == other.compatibility &&
            authRevoked == other.authRevoked &&
            isBusy == other.isBusy &&
            errorMessage == other.errorMessage &&
            statusBanner == other.statusBanner
    }

    override fun hashCode(): Int {
        var result = showOnboarding.hashCode()
        result = 31 * result + offlineDemo.hashCode()
        result = 31 * result + activeTab.hashCode()
        result = 31 * result + chats.hashCode()
        result = 31 * result + (activeChatId?.hashCode() ?: 0)
        result = 31 * result + todos.hashCode()
        result = 31 * result + documents.hashCode()
        result = 31 * result + pendingUploads.hashCode()
        result = 31 * result + notes.hashCode()
        result = 31 * result + syncStatus.hashCode()
        result = 31 * result + (docPreviewBytes?.contentHashCode() ?: 0)
        return result
    }
}
