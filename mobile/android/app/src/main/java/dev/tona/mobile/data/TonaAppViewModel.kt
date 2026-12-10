// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.app.Application
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import dev.tona.mobile.R
import dev.tona.mobile.TonaAppGraph
import dev.tona.mobile.sync.ConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

class TonaAppViewModel internal constructor(
    application: Application,
    private val store: SessionStore,
    private val connectivity: ConnectivityObserver,
    val syncEngine: SyncEngine,
    private val enableNsdDiscovery: Boolean,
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

    @Volatile
    private var client: TonaClient? = null
    private var sessionJob = SupervisorJob()
    private var bootstrapJob: Job? = null
    private var discoveryJob: Job? = null
    private var pairJob: Job? = null
    private var refreshJob: Job? = null
    private var streamJob: Job? = null
    private var detailJob: Job? = null
    private var searchJob: Job? = null
    private var syncJob: Job? = null

    private val _state = MutableStateFlow(TonaUiState(isInitializing = true, showOnboarding = false, syncStatus = syncEngine.status.value))
    val state: StateFlow<TonaUiState> = _state.asStateFlow()

    private val _streamingText = MutableStateFlow("")
    val streamingText: StateFlow<String> = _streamingText.asStateFlow()

    private val _docPreview = MutableStateFlow<DocumentPreviewData?>(null)
    val docPreview: StateFlow<DocumentPreviewData?> = _docPreview.asStateFlow()

    init {
        observeSyncEngine()
        bootstrapJob = launchSession { initializeFromDisk() }
    }

    override fun onCleared() {
        super.onCleared()
        cancelSessionJobs()
        stopDiscovery()
        if (ownsConnectivity) connectivity.stop()
    }

    private suspend fun initializeFromDisk() {
        val bootstrap = store.loadBootstrapAsync()
        syncEngine.ensureLoaded()
        _state.value = TonaRemoteActions.buildInitialUiState(bootstrap, syncEngine, str(R.string.keystore_error_notice))
        val saved = bootstrap.session
        if (saved != null) {
            val live = TonaRemoteActions.buildClient(saved, store, _state)
            client = live
            syncEngine.attachTransport(live)
            applyCachedSnapshot()
            refreshFromServer()
        } else if (enableNsdDiscovery) {
            startDiscovery()
        }
    }

    private fun observeSyncEngine() {
        viewModelScope.launch {
            syncEngine.status.collect { status -> _state.update { it.copy(syncStatus = status) } }
        }
        viewModelScope.launch {
            syncEngine.snapshot.collect { snap ->
                if (!_state.value.showOnboarding && !_state.value.isInitializing) {
                    _state.update { cur ->
                        val todos = syncEngine.visibleTodos()
                        val notes = syncEngine.visibleNotes()
                        val docs = syncEngine.visibleDocuments()
                        cur.copy(
                            todos = if (todos.isNotEmpty() || snap.todos.isNotEmpty()) todos else cur.todos,
                            notes = if (notes.isNotEmpty() || snap.notes.isNotEmpty()) notes else cur.notes,
                            documents = if (docs.isNotEmpty() || snap.documents.isNotEmpty()) docs else cur.documents,
                            pendingUploads = snap.pendingUploads,
                        )
                    }
                }
            }
        }
        viewModelScope.launch {
            connectivity.isOnline.drop(1).collect { online ->
                syncEngine.refreshStatus()
                if (online && !_state.value.showOnboarding && !_state.value.isInitializing) {
                    if (client != null) refreshFromServer() else syncNow()
                }
            }
        }
    }

    private fun applyCachedSnapshot() {
        val snap = syncEngine.snapshot.value
        _state.update { cur ->
            val cachedChats = syncEngine.visibleChats()
            cur.copy(
                todos = syncEngine.visibleTodos(),
                notes = syncEngine.visibleNotes(),
                documents = syncEngine.visibleDocuments(),
                pendingUploads = snap.pendingUploads,
                chats = cachedChats.ifEmpty { cur.chats },
                activeChatId = cur.activeChatId ?: cachedChats.firstOrNull()?.id,
            )
        }
    }

    private fun launchSession(block: suspend () -> Unit): Job =
        viewModelScope.launch(sessionJob) { block() }

    private fun cancelSessionJobs() {
        sessionJob.cancel()
        sessionJob = SupervisorJob()
        bootstrapJob = null; pairJob = null; refreshJob = null; streamJob = null
        detailJob = null; searchJob = null; syncJob = null
        _streamingText.value = ""
        _docPreview.value = null
    }

    fun startDiscovery() {
        discoveryJob?.cancel()
        discoveryJob = viewModelScope.launch {
            NsdDiscovery.discoverServers(getApplication()).collect { found ->
                _state.update { it.copy(discoveredServers = found) }
            }
        }
    }

    fun stopDiscovery() {
        discoveryJob?.cancel()
        discoveryJob = null
    }

    internal fun isDiscoveryActive(): Boolean = discoveryJob?.isActive == true

    fun unlockBiometric() = _state.update { it.copy(isLocked = false, biometricError = null) }

    fun setBiometricError(message: String) = _state.update { it.copy(biometricError = message) }

    fun lockIfBiometricEnabled() {
        val cur = _state.value
        if (cur.biometricEnabled && !cur.showOnboarding) _state.update { it.copy(isLocked = true) }
    }

    fun setLanguage(language: AppLanguage) {
        _state.update { it.copy(language = language) }
        viewModelScope.launch { store.saveLanguageAsync(language) }
        runCatching { AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(language.tag)) }
    }

    fun setThemeMode(mode: AppThemeMode) {
        _state.update { it.copy(themeMode = mode) }
        viewModelScope.launch { store.saveThemeAsync(mode) }
    }

    fun setBiometricEnabled(enabled: Boolean) {
        _state.update { it.copy(biometricEnabled = enabled) }
        viewModelScope.launch { store.setBiometricEnabledAsync(enabled) }
    }

    fun setOfflineOverride(offline: Boolean?) {
        syncEngine.setOfflineOverride(offline)
        if (offline == false) syncNow()
    }

    fun syncNow() {
        syncJob = launchSession {
            if (_state.value.offlineDemo) syncEngine.flushDemoOutbox() else syncEngine.syncNow()
        }
    }

    fun dismissConflictNotice() = syncEngine.dismissConflictNotices()

    fun enterOfflineDemo() {
        bootstrapJob?.cancel()
        stopDiscovery()
        client = null
        loadSeededWorkspace(true, ServerProfile(str(R.string.connected_demo), "", "", "Demo"), null)
    }

    fun enterPairedWorkspaceForTest(serverName: String, transport: SyncTransport) {
        bootstrapJob?.cancel()
        stopDiscovery()
        client = null
        loadSeededWorkspace(false, ServerProfile(serverName, "http://192.168.1.50:8667", "192.168.1.50:8667", "LAN"), transport)
    }

    private fun loadSeededWorkspace(offlineDemo: Boolean, server: ServerProfile, transport: SyncTransport?) {
        if (transport != null) syncEngine.attachTransport(transport)
        val (todos, notes, docs, chats) = TonaRemoteActions.applySeededWorkspace(_state, syncEngine, offlineDemo, server)
        viewModelScope.launch { syncEngine.seedWorkspace(todos, notes, docs, chats) }
    }

    fun openOnboarding() {
        bootstrapJob?.cancel()
        _state.update { it.copy(isInitializing = false, showOnboarding = true, errorMessage = null) }
        if (enableNsdDiscovery) startDiscovery()
    }

    fun pairWithUrl(rawUrl: String, displayName: String? = null) {
        val parsed = PairingUrl.parse(rawUrl, requireToken = false)
        if (parsed is PairingParseResult.Invalid) {
            _state.update { it.copy(errorMessage = parsed.reason) }
            return
        }
        val info = (parsed as PairingParseResult.Valid).value
        bootstrapJob?.cancel()
        pairJob?.cancel()
        pairJob = launchSession {
            val config = TonaRemoteActions.PairingConfig(
                info = info, displayName = displayName, qrHint = str(R.string.qr_hint),
                keystoreNotice = str(R.string.keystore_error_notice), connectionFailed = str(R.string.connection_failed),
                pairedBannerOf = { name, host -> getApplication<Application>().getString(R.string.paired_banner, name, host) },
            )
            val paired = TonaRemoteActions.completePairing(config, store, syncEngine, _state)
            if (paired != null) { stopDiscovery(); client = paired; refreshFromServer() }
        }
    }

    fun refreshFromServer() {
        val activeClient = client ?: return
        if (!syncEngine.isOnline()) return
        refreshJob?.cancel()
        refreshJob = launchSession { TonaRemoteActions.fetchRemoteSnapshot(activeClient, syncEngine, _state) }
    }

    fun selectTab(tab: MainTab) = _state.update {
        it.copy(activeTab = tab, activeTodoId = null, activeDocId = null, activeNoteId = null, canvasOpen = false)
    }

    fun selectModel(option: ModelOption) {
        _state.update { it.copy(activeModel = option.name) }
        val activeClient = client ?: return
        if (!syncEngine.isOnline()) return
        viewModelScope.launch { suspendRunCatching { activeClient.selectModel(option.id) } }
    }

    fun startNewChat() = _state.update { it.copy(activeChatId = null, canvasOpen = false, activeTab = MainTab.CHAT) }

    fun selectChat(chatId: String) {
        _state.update { it.copy(activeChatId = chatId, activeTab = MainTab.CHAT) }
        val activeClient = client ?: return
        if (!syncEngine.isOnline()) return
        detailJob?.cancel()
        detailJob = launchSession {
            suspendRunCatching { activeClient.getChat(chatId) }.onSuccess { full ->
                _state.update { cur -> cur.copy(chats = cur.chats.map { if (it.id == full.id) full else it }) }
            }
        }
    }

    fun setCanvasOpen(open: Boolean) = _state.update { it.copy(canvasOpen = open) }

    fun sendChatMessage(rawText: String) {
        val prompt = rawText.trim()
        if (prompt.isEmpty() || streamJob?.isActive == true) return
        if (_state.value.hostOnlyActionsDisabled) {
            _state.update { it.copy(statusBanner = str(R.string.offline_host_required)) }
            return
        }
        val activeClient = client
        if (_state.value.offlineDemo || activeClient == null) {
            _state.update { TonaStateReducers.appendDemoReply(it, prompt, System.currentTimeMillis().toString()) }
            return
        }
        streamJob = launchSession {
            TonaRemoteActions.streamLiveMessage(activeClient, prompt, _state, _streamingText)
        }
    }

    fun updateCalculatorExpression(widgetId: String, expression: String, recordHistory: Boolean) {
        _state.update { TonaStateReducers.updateCalculator(it, widgetId, expression, recordHistory) }
    }

    fun setTodoView(filter: TodoViewFilter) = _state.update { it.copy(todoView = filter) }

    fun openTodo(id: String?) = _state.update { it.copy(activeTodoId = id) }

    fun toggleTodo(id: String) = launchTodoMutation { syncEngine.toggleTodo(id) }

    fun addTodo(title: String) {
        val clean = title.trim()
        if (clean.isEmpty()) return
        val bucket = if (_state.value.todoView == TodoViewFilter.UPCOMING) "upcoming" else "today"
        val due = if (bucket == "upcoming") str(R.string.next_week) else str(R.string.today)
        val defaultList = str(R.string.todo_list_general)
        launchTodoMutation { syncEngine.upsertTodo(clean, bucket, due, defaultList) }
    }

    fun updateTodo(updated: TodoItem) = launchTodoMutation { syncEngine.patchTodo(updated) }

    fun deleteTodo(id: String) {
        viewModelScope.launch {
            syncEngine.deleteTodo(id)
            _state.update { cur ->
                cur.copy(todos = syncEngine.visibleTodos(), activeTodoId = if (cur.activeTodoId == id) null else cur.activeTodoId)
            }
            if (syncEngine.isOnline()) syncNow()
        }
    }

    fun moveTodo(id: String, moveUp: Boolean) = launchTodoMutation {
        val visible = syncEngine.visibleTodos()
        val idx = visible.indexOfFirst { it.id == id }
        val targetIdx = if (moveUp) idx - 1 else idx + 1
        if (idx < 0 || targetIdx !in visible.indices) return@launchTodoMutation
        val without = visible.filterNot { it.id == id }
        val prevId = if (targetIdx > 0) without[targetIdx - 1].id else null
        val nextId = if (targetIdx < without.size) without[targetIdx].id else null
        syncEngine.reorderTodo(id = id, prevId = prevId, nextId = nextId)
    }

    private fun launchTodoMutation(action: suspend () -> Unit) {
        viewModelScope.launch {
            action()
            _state.update { it.copy(todos = syncEngine.visibleTodos()) }
            if (syncEngine.isOnline()) syncNow()
        }
    }

    fun setDocFolder(folder: String) = _state.update { it.copy(selectedDocFolder = folder) }

    fun openDocument(docId: String?) {
        _docPreview.value = null
        _state.update {
            it.copy(
                activeDocId = docId, activeTab = if (docId != null) MainTab.DOCS else it.activeTab,
                activeTodoId = null, activeNoteId = null,
            )
        }
        val id = docId ?: return
        val activeClient = client ?: return
        if (!syncEngine.isOnline()) return
        detailJob?.cancel()
        detailJob = launchSession {
            val bytes = suspendRunCatching { activeClient.fetchDocumentPreview(id) }.getOrNull()
            if (bytes != null && _state.value.activeDocId == id) {
                _docPreview.value = DocumentPreviewData(docId = id, page = 1, bytes = bytes)
            }
        }
    }

    fun uploadCapturedDocument(filename: String, bytes: ByteArray, mimeType: String = "image/jpeg") {
        val activeClient = client
        if (!syncEngine.isOnline()) {
            viewModelScope.launch {
                syncEngine.queueUpload(filename, mimeType, bytes, suggestedFolder = "Inbox")
                _state.update {
                    it.copy(
                        pendingUploads = syncEngine.snapshot.value.pendingUploads, activeTab = MainTab.DOCS,
                        statusBanner = str(R.string.upload_queued_badge),
                    )
                }
            }
            return
        }
        if (_state.value.offlineDemo || activeClient == null) {
            val base = DemoRepository.demoScannedDocument(System.currentTimeMillis().toString())
            val added = if (filename.isNotBlank()) base.copy(title = filename, filename = filename) else base
            _state.update { it.copy(documents = listOf(added) + it.documents, activeTab = MainTab.DOCS, selectedDocFolder = added.folder) }
            return
        }
        viewModelScope.launch {
            TonaRemoteActions.uploadOrQueueDocument(
                activeClient, syncEngine, _state, filename, mimeType, bytes, str(R.string.upload_queued_badge),
            )
        }
    }

    fun openNote(noteId: String?) {
        _state.update {
            it.copy(
                activeNoteId = noteId, activeTab = if (noteId != null) MainTab.NOTES else it.activeTab,
                activeTodoId = null, activeDocId = null,
            )
        }
        val id = noteId ?: return
        val activeClient = client ?: return
        if (!syncEngine.isOnline()) return
        val note = _state.value.notes.firstOrNull { it.id == id } ?: return
        detailJob?.cancel()
        detailJob = launchSession {
            suspendRunCatching { activeClient.loadNoteDetail(note) }.onSuccess { loaded ->
                _state.update { cur -> cur.copy(notes = cur.notes.map { if (it.id == loaded.id) loaded else it }) }
            }
        }
    }

    fun saveNoteBody(noteId: String, versionIndex: Int, body: String) {
        val target = _state.value.notes.firstOrNull { it.id == noteId } ?: return
        viewModelScope.launch {
            syncEngine.saveNote(target.id, target.path, target.title, body, target.rev, versionIndex)
            _state.update { it.copy(notes = syncEngine.visibleNotes()) }
            if (syncEngine.isOnline()) syncNow()
        }
    }

    fun updateSearchQuery(query: String) {
        searchJob?.cancel()
        _state.update { it.copy(searchQuery = query) }
        val trimmed = query.trim()
        if (trimmed.isEmpty()) {
            _state.update { it.copy(searchHits = emptyList()) }
            return
        }
        val activeClient = client
        if (_state.value.offlineDemo || activeClient == null || !syncEngine.isOnline()) {
            val s = _state.value
            _state.update { it.copy(searchHits = DemoRepository.demoSearch(trimmed, s.chats, s.documents, s.notes)) }
            return
        }
        searchJob = launchSession {
            delay(SEARCH_DEBOUNCE_MS)
            if (_state.value.searchQuery.trim() != trimmed) return@launchSession
            val hits = suspendRunCatching { activeClient.search(trimmed) }.getOrDefault(emptyList())
            if (_state.value.searchQuery.trim() == trimmed) {
                _state.update { it.copy(searchHits = hits) }
            }
        }
    }

    suspend fun transcribeVoice(wavBytes: ByteArray): Result<String> {
        if (_state.value.hostOnlyActionsDisabled) return Result.failure(IllegalStateException(str(R.string.offline_host_required)))
        val activeClient = client
        if (_state.value.offlineDemo || activeClient == null) return Result.success(str(R.string.voice_sample_transcript))
        return suspendRunCatching { activeClient.transcribeAudio(wavBytes, _state.value.language.tag) }
    }

    fun askAboutContext(prefix: String, question: String) {
        val clean = question.trim()
        if (clean.isEmpty()) return
        if (_state.value.hostOnlyActionsDisabled) {
            _state.update { it.copy(statusBanner = str(R.string.offline_host_required)) }
            return
        }
        _state.update { it.copy(activeTab = MainTab.CHAT, activeTodoId = null, activeDocId = null) }
        sendChatMessage("[$prefix] $clean")
    }

    fun signOut(revokeAll: Boolean = false) {
        val activeClient = client
        cancelSessionJobs()
        client = null
        syncEngine.attachTransport(null)
        val banner = str(if (revokeAll) R.string.signed_out_all_banner else R.string.signed_out_banner)
        viewModelScope.launch {
            TonaRemoteActions.signOutAndClear(activeClient, revokeAll, syncEngine, store, _state, banner)
            if (enableNsdDiscovery) startDiscovery()
        }
    }

    fun showBanner(message: String) = _state.update { it.copy(statusBanner = message) }

    fun clearBanner() = _state.update { it.copy(statusBanner = null, errorMessage = null) }

    private fun str(resId: Int): String = getApplication<Application>().getString(resId)

    companion object {
        internal const val SEARCH_DEBOUNCE_MS = 200L
    }
}
