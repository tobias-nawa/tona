// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.app.Application
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

class TonaAppViewModel(application: Application) : AndroidViewModel(application) {
    private val store = SessionStore(application)
    private var client: TonaClient? = null
    private var discoveryJob: Job? = null

    private val _state = MutableStateFlow(buildInitialState())
    val state: StateFlow<TonaUiState> = _state.asStateFlow()

    init {
        val saved = store.loadSession()
        if (saved != null) {
            client = TonaClient(saved.baseUrl, saved.cookieHeader)
            refreshFromServer()
        }
        startDiscovery()
    }

    private fun buildInitialState(): TonaUiState {
        val saved = store.loadSession()
        val bio = store.isBiometricEnabled()
        val lang = store.loadLanguage()
        val theme = store.loadTheme()
        if (saved == null) {
            return TonaUiState(
                showOnboarding = true,
                biometricEnabled = bio,
                language = lang,
                themeMode = theme,
            )
        }
        val parsed = PairingUrl.parse(saved.baseUrl)
        val hostLabel = (parsed as? PairingParseResult.Valid)?.value?.hostLabel ?: saved.baseUrl
        return TonaUiState(
            showOnboarding = false,
            isLocked = bio,
            biometricEnabled = bio,
            language = lang,
            themeMode = theme,
            server = ServerProfile(saved.serverName, saved.baseUrl, hostLabel, saved.transport),
        )
    }

    fun startDiscovery() {
        discoveryJob?.cancel()
        discoveryJob = viewModelScope.launch {
            NsdDiscovery.discoverServers(getApplication()).collect { found ->
                _state.update { it.copy(discoveredServers = found) }
            }
        }
    }

    fun unlockBiometric() = _state.update { it.copy(isLocked = false) }

    fun setLanguage(language: AppLanguage) {
        store.saveLanguage(language)
        _state.update { it.copy(language = language) }
        AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(language.tag))
    }

    fun setThemeMode(mode: AppThemeMode) {
        store.saveTheme(mode)
        _state.update { it.copy(themeMode = mode) }
    }

    fun setBiometricEnabled(enabled: Boolean) {
        store.setBiometricEnabled(enabled)
        _state.update { it.copy(biometricEnabled = enabled) }
    }

    fun enterOfflineDemo() {
        client = null
        val chats = DemoRepository.initialChats()
        _state.update {
            it.copy(
                showOnboarding = false,
                offlineDemo = true,
                activeTab = MainTab.CHAT,
                server = ServerProfile("Offline Demo", "http://192.168.1.50:8667", "192.168.1.50:8667", "Demo"),
                models = DemoRepository.demoModels,
                activeModel = DemoRepository.demoModels.first().name,
                chats = chats,
                activeChatId = chats.firstOrNull()?.id,
                todos = DemoRepository.initialTodos(),
                documents = DemoRepository.initialDocuments(),
                notes = DemoRepository.initialNotes(),
                errorMessage = null,
            )
        }
    }

    fun openOnboarding() = _state.update { it.copy(showOnboarding = true, errorMessage = null) }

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
        _state.update { it.copy(isBusy = true, errorMessage = null) }
        val candidate = TonaClient(info.baseUrl)
        val result = runCatching {
            val token = info.token
            if (token != null) {
                candidate.exchangePairingToken(token)
            } else {
                if (!candidate.checkSession()) {
                    throw TonaApiException(401, "Scan the QR code in tona desktop -> Settings -> Mobile.")
                }
                ""
            }
        }
        result.onSuccess { cookie ->
            val name = displayName?.ifBlank { null } ?: info.host
            client = candidate
            store.saveSession(StoredSession(name, info.baseUrl, cookie, info.transport))
            _state.update {
                it.copy(
                    isBusy = false,
                    showOnboarding = false,
                    offlineDemo = false,
                    activeTab = MainTab.CHAT,
                    server = ServerProfile(name, info.baseUrl, info.hostLabel, info.transport),
                    statusBanner = "Paired with $name (${info.hostLabel})",
                )
            }
            refreshFromServer()
        }.onFailure { err ->
            _state.update { it.copy(isBusy = false, errorMessage = err.message ?: "Connection failed.") }
        }
    }

    fun refreshFromServer() {
        val activeClient = client ?: return
        viewModelScope.launch {
            _state.update { it.copy(isBusy = true) }
            val models = runCatching { activeClient.listModels() }.getOrDefault(emptyList())
            val chats = runCatching { activeClient.listChats() }.getOrDefault(emptyList())
            val todos = runCatching { activeClient.listTodos() }.getOrDefault(emptyList())
            val docs = runCatching { activeClient.listDocuments() }.getOrDefault(emptyList())
            val notes = runCatching { activeClient.listNotes() }.getOrDefault(emptyList())
            val firstChat = chats.firstOrNull()?.let { c ->
                runCatching { activeClient.getChat(c.id) }.getOrDefault(c)
            }
            val merged = if (firstChat != null) listOf(firstChat) + chats.drop(1) else chats
            val modelName = models.firstOrNull { it.loaded }?.name
                ?: models.firstOrNull()?.name
                ?: _state.value.activeModel
            _state.update {
                it.copy(
                    isBusy = false,
                    models = models.ifEmpty { it.models },
                    activeModel = modelName,
                    chats = merged,
                    activeChatId = firstChat?.id ?: it.activeChatId,
                    todos = todos,
                    documents = docs,
                    notes = notes,
                )
            }
        }
    }

    fun selectTab(tab: MainTab) = _state.update {
        it.copy(activeTab = tab, activeTodoId = null, activeDocId = null, activeNoteId = null, canvasOpen = false)
    }

    fun selectModel(option: ModelOption) {
        _state.update { it.copy(activeModel = option.name) }
        val activeClient = client ?: return
        viewModelScope.launch { runCatching { activeClient.selectModel(option.id) } }
    }

    fun startNewChat() = _state.update {
        it.copy(activeChatId = null, canvasOpen = false, activeTab = MainTab.CHAT)
    }

    fun selectChat(chatId: String) {
        _state.update { it.copy(activeChatId = chatId, activeTab = MainTab.CHAT) }
        val activeClient = client ?: return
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
        if (_state.value.offlineDemo || client == null) {
            val stamp = System.currentTimeMillis().toString()
            _state.update { TonaStateReducers.appendDemoReply(it, prompt, stamp) }
            return
        }
        sendLiveMessage(prompt)
    }

    private fun sendLiveMessage(prompt: String) {
        val activeClient = client ?: return
        viewModelScope.launch {
            val chatId = ensureLiveChat(activeClient, prompt) ?: return@launch
            val stamp = System.currentTimeMillis().toString()
            val userMsg = ChatMessage(id = "u-$stamp", role = "user", text = prompt)
            val draftMsg = ChatMessage(id = "a-$stamp", role = "assistant", streaming = true)
            _state.update { TonaStateReducers.appendMessages(it, chatId, listOf(userMsg, draftMsg)) }
            runCatching {
                activeClient.streamMessage(chatId, prompt) { partial ->
                    _state.update { TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, partial, true) }
                }
            }.onSuccess { full ->
                _state.update { TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, full, false) }
                runCatching { activeClient.getChat(chatId) }.onSuccess { synced ->
                    _state.update { cur -> cur.copy(chats = cur.chats.map { if (it.id == synced.id) synced else it }) }
                }
            }.onFailure { err ->
                val msg = err.message ?: "Could not reach server."
                _state.update { TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, msg, false) }
            }
        }
    }

    private suspend fun ensureLiveChat(activeClient: TonaClient, prompt: String): String? {
        _state.value.activeChatId?.let { return it }
        return runCatching { activeClient.createChat(prompt.take(48)) }.onSuccess { created ->
            _state.update { cur -> cur.copy(chats = listOf(created) + cur.chats, activeChatId = created.id) }
        }.onFailure { err ->
            _state.update { it.copy(errorMessage = err.message) }
        }.getOrNull()?.id
    }

    fun updateCalculatorExpression(widgetId: String, expression: String, recordHistory: Boolean) {
        _state.update { TonaStateReducers.updateCalculator(it, widgetId, expression, recordHistory) }
    }

    fun setTodoView(filter: TodoViewFilter) = _state.update { it.copy(todoView = filter) }

    fun openTodo(id: String?) = _state.update { it.copy(activeTodoId = id) }

    fun toggleTodo(id: String) {
        _state.update { cur -> cur.copy(todos = cur.todos.map { if (it.id == id) it.copy(done = !it.done) else it }) }
        val activeClient = client ?: return
        viewModelScope.launch { runCatching { activeClient.toggleTodo(id) } }
    }

    fun addTodo(title: String) {
        val clean = title.trim()
        if (clean.isEmpty()) return
        val bucket = if (_state.value.todoView == TodoViewFilter.UPCOMING) "upcoming" else "today"
        val local = TodoItem(
            id = "t-${System.currentTimeMillis()}",
            title = clean,
            done = false,
            bucket = bucket,
            due = if (bucket == "upcoming") "Next week" else "Today",
            listName = "Workshop",
        )
        _state.update { it.copy(todos = listOf(local) + it.todos) }
        val activeClient = client ?: return
        viewModelScope.launch {
            runCatching { activeClient.createTodo(clean, bucket) }.onSuccess { saved ->
                _state.update { cur -> cur.copy(todos = cur.todos.map { if (it.id == local.id) saved else it }) }
            }
        }
    }

    fun updateTodo(updated: TodoItem) = _state.update { cur ->
        cur.copy(todos = cur.todos.map { if (it.id == updated.id) updated else it })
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
        viewModelScope.launch {
            val bytes = runCatching { activeClient.fetchDocumentPreview(id) }.getOrNull()
            if (_state.value.activeDocId == id) _state.update { it.copy(docPreviewBytes = bytes) }
        }
    }

    fun uploadCapturedDocument(filename: String, bytes: ByteArray) {
        val activeClient = client
        if (_state.value.offlineDemo || activeClient == null) {
            val added = DemoRepository.demoScannedDocument(System.currentTimeMillis().toString())
            _state.update {
                it.copy(
                    documents = listOf(added) + it.documents,
                    activeTab = MainTab.DOCS,
                    selectedDocFolder = added.folder,
                    statusBanner = "Saved & auto-filed to ${added.folder}",
                )
            }
            return
        }
        viewModelScope.launch {
            _state.update { it.copy(isBusy = true) }
            runCatching { activeClient.uploadDocument(filename, bytes) }.onSuccess { doc ->
                _state.update {
                    it.copy(
                        isBusy = false,
                        documents = listOf(doc) + it.documents,
                        activeTab = MainTab.DOCS,
                        selectedDocFolder = doc.folder,
                        statusBanner = "Filed ${doc.filename} into ${doc.folder}",
                    )
                }
            }.onFailure { err -> _state.update { it.copy(isBusy = false, errorMessage = err.message) } }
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
        val note = _state.value.notes.firstOrNull { it.id == id } ?: return
        viewModelScope.launch {
            runCatching { activeClient.loadNoteDetail(note) }.onSuccess { loaded ->
                _state.update { cur -> cur.copy(notes = cur.notes.map { if (it.id == loaded.id) loaded else it }) }
            }
        }
    }

    fun saveNoteBody(noteId: String, versionIndex: Int, body: String) {
        val target = _state.value.notes.firstOrNull { it.id == noteId } ?: return
        _state.update { TonaStateReducers.updateNoteBody(it, noteId, versionIndex, body) }
        val activeClient = client ?: return
        viewModelScope.launch {
            runCatching { activeClient.saveNote(target.path, body, target.rev) }.onSuccess { rev ->
                _state.update { cur -> cur.copy(notes = cur.notes.map { if (it.id == noteId) it.copy(rev = rev) else it }) }
            }
        }
    }

    fun updateSearchQuery(query: String) {
        _state.update { it.copy(searchQuery = query) }
        val trimmed = query.trim()
        if (trimmed.isEmpty()) {
            _state.update { it.copy(searchHits = emptyList()) }
            return
        }
        val activeClient = client
        if (_state.value.offlineDemo || activeClient == null) {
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
        val activeClient = client
        if (_state.value.offlineDemo || activeClient == null) {
            return Result.success("Summarize the Sonnenberg invoice and add a reminder for Friday.")
        }
        return runCatching { activeClient.transcribeAudio(wavBytes, _state.value.language.tag) }
    }

    fun askAboutContext(prefix: String, question: String) {
        val clean = question.trim()
        if (clean.isEmpty()) return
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
            store.clearSession()
            _state.update {
                it.copy(
                    showOnboarding = true,
                    offlineDemo = false,
                    chats = emptyList(),
                    activeChatId = null,
                    todos = emptyList(),
                    documents = emptyList(),
                    notes = emptyList(),
                    statusBanner = if (revokeAll) "Signed out all devices" else "Signed out",
                )
            }
        }
    }

    fun clearBanner() = _state.update { it.copy(statusBanner = null, errorMessage = null) }
}
