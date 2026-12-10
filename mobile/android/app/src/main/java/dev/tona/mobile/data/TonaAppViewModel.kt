// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.app.Application
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import dev.tona.mobile.R
import dev.tona.mobile.sync.AndroidConnectivityObserver
import dev.tona.mobile.sync.ConnectivityObserver
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.Job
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
) : AndroidViewModel(application) {

    constructor(application: Application) : this(
        application = application,
        observer = AndroidConnectivityObserver(application),
    )

    private constructor(application: Application, observer: ConnectivityObserver) : this(
        application = application,
        store = SessionStore(application),
        connectivity = observer,
        syncEngine = SyncEngine(OfflineWorkspaceStore(application), observer),
        enableNsdDiscovery = true,
    )

    private var client: TonaClient? = null
    private var discoveryJob: Job? = null

    private val _state = MutableStateFlow(
        TonaRemoteActions.buildInitialUiState(store, syncEngine, str(R.string.keystore_error_notice)),
    )
    val state: StateFlow<TonaUiState> = _state.asStateFlow()

    init {
        observeSyncEngine()
        val saved = store.loadSession()
        if (saved != null) {
            val live = TonaRemoteActions.buildClient(saved, store, _state)
            client = live
            syncEngine.attachTransport(live)
            applyCachedSnapshot()
            refreshFromServer()
        }
        if (enableNsdDiscovery && saved == null) {
            startDiscovery()
        }
    }

    override fun onCleared() {
        super.onCleared()
        stopDiscovery()
        connectivity.stop()
    }

    private fun observeSyncEngine() {
        viewModelScope.launch {
            syncEngine.status.collect { status -> _state.update { it.copy(syncStatus = status) } }
        }
        viewModelScope.launch {
            syncEngine.snapshot.collect { snap ->
                if (!_state.value.showOnboarding) {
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
                if (online && !_state.value.showOnboarding) {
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
        if (cur.biometricEnabled && !cur.showOnboarding) {
            _state.update { it.copy(isLocked = true) }
        }
    }

    fun setLanguage(language: AppLanguage) {
        store.saveLanguage(language)
        _state.update { it.copy(language = language) }
        runCatching { AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(language.tag)) }
    }

    fun setThemeMode(mode: AppThemeMode) {
        store.saveTheme(mode)
        _state.update { it.copy(themeMode = mode) }
    }

    fun setBiometricEnabled(enabled: Boolean) {
        store.setBiometricEnabled(enabled)
        _state.update { it.copy(biometricEnabled = enabled) }
    }

    fun setOfflineOverride(offline: Boolean?) {
        syncEngine.setOfflineOverride(offline)
        if (offline == false) syncNow()
    }

    fun syncNow() {
        viewModelScope.launch {
            if (_state.value.offlineDemo) {
                syncEngine.flushDemoOutbox()
            } else {
                syncEngine.syncNow()
            }
        }
    }

    fun dismissConflictNotice() = syncEngine.dismissConflictNotices()

    fun enterOfflineDemo() {
        stopDiscovery()
        client = null
        loadSeededWorkspace(
            offlineDemo = true,
            server = ServerProfile(str(R.string.connected_demo), "", "", "Demo"),
            transport = null,
        )
    }

    fun enterPairedWorkspaceForTest(serverName: String, transport: SyncTransport) {
        stopDiscovery()
        client = null
        loadSeededWorkspace(
            offlineDemo = false,
            server = ServerProfile(serverName, "http://192.168.1.50:8667", "192.168.1.50:8667", "LAN"),
            transport = transport,
        )
    }

    private fun loadSeededWorkspace(offlineDemo: Boolean, server: ServerProfile, transport: SyncTransport?) {
        val chats = DemoRepository.initialChats()
        val todos = DemoRepository.initialTodos()
        val docs = DemoRepository.initialDocuments()
        val notes = DemoRepository.initialNotes()
        syncEngine.seedWorkspace(todos, notes, docs, chats)
        if (transport != null) syncEngine.attachTransport(transport)
        _state.update {
            it.copy(
                showOnboarding = false,
                offlineDemo = offlineDemo,
                activeTab = MainTab.CHAT,
                server = server,
                models = DemoRepository.demoModels,
                activeModel = DemoRepository.demoModels.first().name,
                chats = chats,
                activeChatId = chats.firstOrNull()?.id,
                todos = syncEngine.visibleTodos(),
                documents = docs,
                pendingUploads = syncEngine.snapshot.value.pendingUploads,
                notes = syncEngine.visibleNotes(),
                errorMessage = null,
            )
        }
    }

    fun openOnboarding() {
        _state.update { it.copy(showOnboarding = true, errorMessage = null) }
        if (enableNsdDiscovery) {
            startDiscovery()
        }
    }

    fun pairWithUrl(rawUrl: String, displayName: String? = null) {
        val parsed = PairingUrl.parse(rawUrl, requireToken = false)
        if (parsed is PairingParseResult.Invalid) {
            _state.update { it.copy(errorMessage = parsed.reason) }
            return
        }
        val info = (parsed as PairingParseResult.Valid).value
        viewModelScope.launch { completePairing(info, displayName) }
    }

    private suspend fun completePairing(info: ParsedPairingUrl, displayName: String?) {
        _state.update { it.copy(isBusy = true, errorMessage = null, authRevoked = false) }
        val result = TonaRemoteActions.pairWithHost(info, displayName, str(R.string.qr_hint), store, _state)
        result.onSuccess { (candidate, session) ->
            stopDiscovery()
            client = candidate
            syncEngine.attachTransport(candidate)
            val persisted = store.saveSession(session)
            val banner = if (persisted) {
                getApplication<Application>().getString(R.string.paired_banner, session.serverName, info.hostLabel)
            } else {
                str(R.string.keystore_error_notice)
            }
            _state.update {
                it.copy(
                    isBusy = false,
                    showOnboarding = false,
                    offlineDemo = false,
                    activeTab = MainTab.CHAT,
                    server = ServerProfile(session.serverName, info.baseUrl, info.hostLabel, info.transport),
                    statusBanner = banner,
                )
            }
            refreshFromServer()
        }.onFailure { err ->
            _state.update { it.copy(isBusy = false, errorMessage = err.message ?: str(R.string.connection_failed)) }
        }
    }

    fun refreshFromServer() {
        val activeClient = client ?: return
        if (!syncEngine.isOnline()) return
        viewModelScope.launch { TonaRemoteActions.fetchRemoteSnapshot(activeClient, syncEngine, _state) }
    }

    fun selectTab(tab: MainTab) = _state.update {
        it.copy(activeTab = tab, activeTodoId = null, activeDocId = null, activeNoteId = null, canvasOpen = false)
    }

    fun selectModel(option: ModelOption) {
        _state.update { it.copy(activeModel = option.name) }
        val activeClient = client ?: return
        if (!syncEngine.isOnline()) return
        viewModelScope.launch { runCatching { activeClient.selectModel(option.id) } }
    }

    fun startNewChat() = _state.update { it.copy(activeChatId = null, canvasOpen = false, activeTab = MainTab.CHAT) }

    fun selectChat(chatId: String) {
        _state.update { it.copy(activeChatId = chatId, activeTab = MainTab.CHAT) }
        val activeClient = client ?: return
        if (!syncEngine.isOnline()) return
        viewModelScope.launch {
            runCatching { activeClient.getChat(chatId) }.onSuccess { full ->
                _state.update { cur -> cur.copy(chats = cur.chats.map { if (it.id == full.id) full else it }) }
            }
        }
    }

    fun setCanvasOpen(open: Boolean) = _state.update { it.copy(canvasOpen = open) }

    fun sendChatMessage(rawText: String) {
        val prompt = rawText.trim()
        if (prompt.isEmpty()) return
        if (_state.value.hostOnlyActionsDisabled) {
            _state.update { it.copy(statusBanner = str(R.string.offline_host_required)) }
            return
        }
        val activeClient = client
        if (_state.value.offlineDemo || activeClient == null) {
            val stamp = System.currentTimeMillis().toString()
            _state.update { TonaStateReducers.appendDemoReply(it, prompt, stamp) }
            return
        }
        viewModelScope.launch { TonaRemoteActions.streamLiveMessage(activeClient, prompt, _state) }
    }

    fun updateCalculatorExpression(widgetId: String, expression: String, recordHistory: Boolean) {
        _state.update { TonaStateReducers.updateCalculator(it, widgetId, expression, recordHistory) }
    }

    fun setTodoView(filter: TodoViewFilter) = _state.update { it.copy(todoView = filter) }

    fun openTodo(id: String?) = _state.update { it.copy(activeTodoId = id) }

    fun toggleTodo(id: String) {
        syncEngine.toggleTodo(id)
        _state.update { it.copy(todos = syncEngine.visibleTodos()) }
        if (syncEngine.isOnline()) syncNow()
    }

    fun addTodo(title: String) {
        val clean = title.trim()
        if (clean.isEmpty()) return
        val bucket = if (_state.value.todoView == TodoViewFilter.UPCOMING) "upcoming" else "today"
        val due = if (bucket == "upcoming") str(R.string.next_week) else str(R.string.today)
        syncEngine.upsertTodo(title = clean, bucket = bucket, due = due, listName = str(R.string.todo_list_general))
        _state.update { it.copy(todos = syncEngine.visibleTodos()) }
        if (syncEngine.isOnline()) syncNow()
    }

    fun updateTodo(updated: TodoItem) {
        syncEngine.patchTodo(updated)
        _state.update { it.copy(todos = syncEngine.visibleTodos()) }
        if (syncEngine.isOnline()) syncNow()
    }

    fun deleteTodo(id: String) {
        syncEngine.deleteTodo(id)
        _state.update { cur ->
            cur.copy(todos = syncEngine.visibleTodos(), activeTodoId = if (cur.activeTodoId == id) null else cur.activeTodoId)
        }
        if (syncEngine.isOnline()) syncNow()
    }

    fun moveTodo(id: String, moveUp: Boolean) {
        val visible = syncEngine.visibleTodos()
        val idx = visible.indexOfFirst { it.id == id }
        val targetIdx = if (moveUp) idx - 1 else idx + 1
        if (idx < 0 || targetIdx !in visible.indices) return
        val without = visible.filterNot { it.id == id }
        val prevId = if (targetIdx > 0) without[targetIdx - 1].id else null
        val nextId = if (targetIdx < without.size) without[targetIdx].id else null
        syncEngine.reorderTodo(id = id, prevId = prevId, nextId = nextId)
        _state.update { it.copy(todos = syncEngine.visibleTodos()) }
        if (syncEngine.isOnline()) syncNow()
    }

    fun setDocFolder(folder: String) = _state.update { it.copy(selectedDocFolder = folder) }

    fun openDocument(docId: String?) {
        _state.update {
            it.copy(
                activeDocId = docId,
                docPreviewBytes = null,
                activeTab = if (docId != null) MainTab.DOCS else it.activeTab,
                activeTodoId = null,
                activeNoteId = null,
            )
        }
        val id = docId ?: return
        val activeClient = client ?: return
        if (!syncEngine.isOnline()) return
        viewModelScope.launch {
            val bytes = runCatching { activeClient.fetchDocumentPreview(id) }.getOrNull()
            if (_state.value.activeDocId == id) _state.update { it.copy(docPreviewBytes = bytes) }
        }
    }

    fun uploadCapturedDocument(filename: String, bytes: ByteArray, mimeType: String = "image/jpeg") {
        val activeClient = client
        if (!syncEngine.isOnline()) {
            syncEngine.queueUpload(filename, mimeType, bytes, suggestedFolder = "Inbox")
            _state.update {
                it.copy(
                    pendingUploads = syncEngine.snapshot.value.pendingUploads,
                    activeTab = MainTab.DOCS,
                    statusBanner = str(R.string.upload_queued_badge),
                )
            }
            return
        }
        if (_state.value.offlineDemo || activeClient == null) {
            val base = DemoRepository.demoScannedDocument(System.currentTimeMillis().toString())
            val added = if (filename.isNotBlank()) base.copy(title = filename, filename = filename) else base
            _state.update {
                it.copy(documents = listOf(added) + it.documents, activeTab = MainTab.DOCS, selectedDocFolder = added.folder)
            }
            return
        }
        viewModelScope.launch {
            TonaRemoteActions.uploadOrQueueDocument(
                activeClient,
                syncEngine,
                _state,
                filename,
                mimeType,
                bytes,
                str(R.string.upload_queued_badge),
            )
        }
    }

    fun openNote(noteId: String?) {
        _state.update {
            it.copy(
                activeNoteId = noteId,
                activeTab = if (noteId != null) MainTab.NOTES else it.activeTab,
                activeTodoId = null,
                activeDocId = null,
            )
        }
        val id = noteId ?: return
        val activeClient = client ?: return
        if (!syncEngine.isOnline()) return
        val note = _state.value.notes.firstOrNull { it.id == id } ?: return
        viewModelScope.launch {
            runCatching { activeClient.loadNoteDetail(note) }.onSuccess { loaded ->
                _state.update { cur -> cur.copy(notes = cur.notes.map { if (it.id == loaded.id) loaded else it }) }
            }
        }
    }

    fun saveNoteBody(noteId: String, versionIndex: Int, body: String) {
        val target = _state.value.notes.firstOrNull { it.id == noteId } ?: return
        syncEngine.saveNote(target.id, target.path, target.title, body, target.rev, versionIndex)
        _state.update { it.copy(notes = syncEngine.visibleNotes()) }
        if (syncEngine.isOnline()) syncNow()
    }

    fun updateSearchQuery(query: String) {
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
        viewModelScope.launch {
            val hits = runCatching { activeClient.search(trimmed) }.getOrDefault(emptyList())
            _state.update { it.copy(searchHits = hits) }
        }
    }

    suspend fun transcribeVoice(wavBytes: ByteArray): Result<String> {
        if (_state.value.hostOnlyActionsDisabled) return Result.failure(IllegalStateException(str(R.string.offline_host_required)))
        val activeClient = client
        if (_state.value.offlineDemo || activeClient == null) return Result.success(str(R.string.voice_sample_transcript))
        return runCatching { activeClient.transcribeAudio(wavBytes, _state.value.language.tag) }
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
        viewModelScope.launch {
            if (activeClient != null) {
                if (revokeAll) activeClient.revokeAllSessions() else activeClient.signOut()
            }
            client = null
            syncEngine.attachTransport(null)
            syncEngine.clearLocalWorkspace()
            store.clearSession()
            val banner = str(if (revokeAll) R.string.signed_out_all_banner else R.string.signed_out_banner)
            _state.update {
                it.copy(
                    showOnboarding = true, offlineDemo = false, chats = emptyList(), activeChatId = null,
                    todos = emptyList(), documents = emptyList(), pendingUploads = emptyList(),
                    notes = emptyList(), statusBanner = banner,
                )
            }
            if (enableNsdDiscovery) {
                startDiscovery()
            }
        }
    }

    fun showBanner(message: String) = _state.update { it.copy(statusBanner = message) }

    fun clearBanner() = _state.update { it.copy(statusBanner = null, errorMessage = null) }

    private fun str(resId: Int): String = getApplication<Application>().getString(resId)
}
