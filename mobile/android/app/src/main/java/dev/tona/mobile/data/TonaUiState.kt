// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.compose.runtime.Immutable
import dev.tona.mobile.sync.PendingUpload
import dev.tona.mobile.sync.SyncStatus

/**
 * Identity-keyed wrapper for binary document previews stored in a dedicated [kotlinx.coroutines.flow.StateFlow]
 * outside [TonaUiState] so state equality never scans multi-megabyte [ByteArray]s.
 */
@Immutable
data class DocumentPreviewData(
    val docId: String,
    val page: Int = 1,
    val bytes: ByteArray,
) {
    override fun equals(other: Any?): Boolean =
        this === other || (other is DocumentPreviewData && docId == other.docId && page == other.page && bytes === other.bytes)

    override fun hashCode(): Int = 31 * docId.hashCode() + page
}

@Immutable
data class TonaUiState(
    val isInitializing: Boolean = false,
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
    val isStreaming: Boolean = false,
    val canvasOpen: Boolean = false,
    val todos: List<TodoItem> = emptyList(),
    val todoView: TodoViewFilter = TodoViewFilter.TODAY,
    val activeTodoId: String? = null,
    val documents: List<DocumentItem> = emptyList(),
    val pendingUploads: List<PendingUpload> = emptyList(),
    val selectedDocFolder: String = "all",
    val activeDocId: String? = null,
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
}
