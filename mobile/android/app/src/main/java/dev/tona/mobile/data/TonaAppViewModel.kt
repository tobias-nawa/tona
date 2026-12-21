// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import dev.tona.mobile.R
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.sync.ConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.TodoFieldPatch
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch

class TonaAppViewModel internal constructor(
    application: Application,
    store: SessionStore,
    private val connectivity: ConnectivityObserver,
    val syncEngine: SyncEngine,
    enableNsdDiscovery: Boolean,
    private val ownsConnectivity: Boolean = false,
) : AndroidViewModel(application) {

    constructor(application: Application) : this(application, TonaAppGraph.get(application))

    private constructor(application: Application, graph: TonaAppGraph) : this(
        application = application,
        store = graph.sessionStore,
        connectivity = graph.connectivity,
        syncEngine = graph.syncEngine,
        enableNsdDiscovery = true,
        ownsConnectivity = false,
    )

    // The stored lock setting seeds the state so that any transition ending the initialization (such as a revoked
    // session) keeps it and MainActivity never clears FLAG_SECURE from a default.
    private val _state = MutableStateFlow(
        TonaUiState(
            isInitializing = true,
            showOnboarding = false,
            biometricEnabled = store.isBiometricEnabled(),
            syncStatus = syncEngine.status.value,
        ),
    )
    val state: StateFlow<TonaUiState> = _state.asStateFlow()

    private val _streamingText = MutableStateFlow("")
    val streamingText: StateFlow<String> = _streamingText.asStateFlow()

    private val _docPreview = MutableStateFlow<DocumentPreviewData?>(null)
    val docPreview: StateFlow<DocumentPreviewData?> = _docPreview.asStateFlow()

    private val stringResolver = LocalizedStringResolver(application) { _state.value.language }

    private val sessionHost = SessionHost(
        scope = viewModelScope,
        state = _state,
        streamingText = _streamingText,
        docPreview = _docPreview,
        stringProvider = stringResolver::getString,
        pairedBannerOf = { name, host -> stringResolver.getString(R.string.paired_banner, name, host) },
    )

    internal val navigation: NavigationCoordinator = NavigationCoordinator(
        host = sessionHost,
        syncEngine = syncEngine,
        onCancelStream = { workspace.cancelActiveStream() },
    )
    internal val sync: SyncCoordinator = SyncCoordinator(
        host = sessionHost,
        connectivity = connectivity,
        syncEngine = syncEngine,
        onActiveNoteInvalidated = navigation::reloadNoteIfUnloaded,
        onActiveChatInvalidated = navigation::reloadChatIfInvalidated,
    )
    internal val workspace: WorkspaceCoordinator = WorkspaceCoordinator(
        host = sessionHost,
        syncEngine = syncEngine,
        onSyncNow = sync::syncNow,
        spoolPickedUri = { uri, fallbackMime -> ShareUriValidator.spoolPickedUri(getApplication(), uri, fallbackMime) },
    )
    internal val auth = AuthCoordinator(
        host = sessionHost,
        store = store,
        syncEngine = syncEngine,
        enableNsdDiscovery = enableNsdDiscovery,
        discoverServers = { NsdDiscovery.discoverServers(getApplication()) },
    )

    init {
        sync.observe()
        auth.observeRevocations()
        auth.startBootstrap {
            sync.applyCachedSnapshot()
            sync.refreshFromServer()
        }
    }

    override fun onCleared() {
        super.onCleared()
        sessionHost.cancelSessionJobs()
        auth.stopDiscovery()
        if (ownsConnectivity) connectivity.stop()
    }

    fun startDiscovery() = auth.startDiscovery()

    fun stopDiscovery() = auth.stopDiscovery()

    internal fun isDiscoveryActive(): Boolean = auth.isDiscoveryActive()

    fun unlockBiometric() = auth.unlockBiometric()

    fun setBiometricError(message: String) = auth.setBiometricError(message)

    fun lockIfBiometricEnabled() = auth.lockIfBiometricEnabled()

    fun setLanguage(language: AppLanguage) = auth.setLanguage(language)

    fun setThemeMode(mode: AppThemeMode) = auth.setThemeMode(mode)

    fun setBiometricEnabled(enabled: Boolean, canAuthenticateStatus: Int? = null): Boolean =
        auth.setBiometricEnabled(enabled, canAuthenticateStatus)

    fun setOfflineOverride(offline: Boolean?) = sync.setOfflineOverride(offline)

    fun flushPendingWrites() = sync.flushPendingWrites()

    fun syncNow() = sync.syncNow()

    fun dismissConflictNotice() = sync.dismissConflictNotice()

    fun dismissRejectedNotices() = sync.dismissRejectedNotices()

    internal fun attachClientForTest(testClient: TonaClient?) = auth.attachClientForTest(testClient)

    fun enterOfflineDemo() = auth.enterOfflineDemo()

    fun enterPairedWorkspaceForTest(serverName: String, transport: SyncTransport) =
        auth.enterPairedWorkspaceForTest(serverName, transport)

    fun openOnboarding() = auth.openOnboarding()

    fun pairWithUrl(rawUrl: String, displayName: String? = null) =
        auth.pairWithUrl(rawUrl, displayName, onPaired = sync::refreshFromServer)

    fun refreshFromServer() = sync.refreshFromServer()

    fun selectTab(tab: MainTab) = navigation.selectTab(tab)

    fun selectModel(option: ModelOption) = workspace.selectModel(option)

    fun startNewChat() = navigation.startNewChat()

    fun selectChat(chatId: String) = navigation.selectChat(chatId)

    fun setCanvasOpen(open: Boolean) = navigation.setCanvasOpen(open)

    fun sendChatMessage(rawText: String) = workspace.sendChatMessage(rawText)

    fun updateCalculatorExpression(widgetId: String, expression: String, recordHistory: Boolean) =
        workspace.updateCalculatorExpression(widgetId, expression, recordHistory)

    fun setTodoView(filter: TodoViewFilter) = navigation.setTodoView(filter)

    fun openTodo(id: String?) = navigation.openTodo(id)

    fun toggleTodo(id: String) = workspace.toggleTodo(id)

    fun addTodo(title: String) = workspace.addTodo(title)

    fun updateTodo(updated: TodoItem) = workspace.updateTodo(updated)

    fun patchTodo(id: String, patch: TodoFieldPatch) = workspace.patchTodo(id, patch)

    fun deleteTodo(id: String) = workspace.deleteTodo(id)

    fun moveTodo(id: String, moveUp: Boolean, siblingIds: List<String>? = null) =
        workspace.moveTodo(id, moveUp, siblingIds)

    fun setDocFolder(folder: String) = navigation.setDocFolder(folder)

    fun openDocument(docId: String?) = navigation.openDocument(docId)

    fun handlePickedAttachment(uri: Uri, fallbackMime: String) =
        workspace.handlePickedAttachment(uri, fallbackMime)

    fun uploadCapturedDocument(filename: String, bytes: ByteArray, mimeType: String = "image/jpeg") =
        workspace.uploadCapturedDocument(filename, bytes, mimeType)

    fun openNote(noteId: String?) = navigation.openNote(noteId)

    fun loadNoteVersion(noteId: String, versionId: String) = navigation.loadNoteVersion(noteId, versionId)

    fun saveNoteBody(
        noteId: String,
        versionIndex: Int,
        body: String,
        baseSyncRev: Long? = null,
        baseContentRev: String? = null,
        fallbackNote: NoteItem? = null,
    ): Boolean = workspace.saveNoteBody(noteId, versionIndex, body, baseSyncRev, baseContentRev, fallbackNote)

    val drafts: kotlinx.coroutines.flow.Flow<List<dev.tona.mobile.sync.DraftEntry>> =
        syncEngine.snapshot.map { it.drafts }.distinctUntilChanged()

    fun discardDraft(id: String) {
        viewModelScope.launch { syncEngine.discardDraft(id) }
    }

    fun updateSearchQuery(query: String) = workspace.updateSearchQuery(query)

    suspend fun transcribeVoice(wavBytes: ByteArray): Result<String> = workspace.transcribeVoice(wavBytes)

    fun askAboutContext(prefix: String, question: String) =
        workspace.askAboutContext(prefix, question, onOpenChat = navigation::openChatForContext)

    fun signOut(revokeAll: Boolean = false) = auth.signOut(revokeAll)

    fun showBanner(message: String) = navigation.showBanner(message)

    fun clearBanner() = navigation.clearBanner()

    internal fun cancelForTest(): Job? {
        auth.stopDiscovery()
        sessionHost.cancelSessionJobs()
        viewModelScope.cancel()
        return viewModelScope.coroutineContext[Job]
    }

    companion object {
        internal const val SEARCH_DEBOUNCE_MS = 200L
    }
}
