// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update

/**
 * Remote server operations (pairing, full refresh, and live SSE chat streaming) extracted from
 * [TonaAppViewModel] to keep each file concise and modular.
 */
internal object TonaRemoteActions {
    fun buildClient(
        session: StoredSession,
        store: SessionStore,
        state: MutableStateFlow<TonaUiState>,
    ): TonaClient = TonaClient(
        baseUrl = session.baseUrl,
        cookieHeader = session.cookieHeader,
        deviceToken = session.deviceToken,
        deviceId = session.deviceId,
        onSessionRefreshed = { auth ->
            store.saveSession(
                session.copy(
                    cookieHeader = auth.cookieHeader,
                    deviceToken = auth.deviceToken ?: session.deviceToken,
                    deviceId = auth.deviceId ?: session.deviceId,
                ),
            )
            state.update { it.copy(authRevoked = false) }
        },
        onAuthRevoked = {
            store.clearSession()
            state.update { it.copy(authRevoked = true) }
        },
    )

    suspend fun pairWithHost(
        info: ParsedPairingUrl,
        displayName: String?,
        qrHint: String,
        store: SessionStore,
        state: MutableStateFlow<TonaUiState>,
    ): Result<Pair<TonaClient, StoredSession>> = runCatching {
        val candidate = TonaClient(info.baseUrl)
        val token = info.token
        val auth = if (token != null) {
            candidate.exchangePairingToken(token)
        } else {
            if (!candidate.checkSession()) throw TonaApiException(401, qrHint)
            PairingAuthResult(cookieHeader = "")
        }
        val name = displayName?.ifBlank { null } ?: info.host
        val session = StoredSession(
            serverName = name,
            baseUrl = info.baseUrl,
            cookieHeader = auth.cookieHeader,
            transport = info.transport,
            deviceToken = auth.deviceToken,
            deviceId = auth.deviceId,
        )
        val wired = buildClient(session, store, state)
        wired to session
    }

    suspend fun fetchRemoteSnapshot(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
    ) {
        state.update { it.copy(isBusy = true) }
        val compat = runCatching {
            ApiCompatibility.evaluateServerCompatibility(activeClient.fetchServerInfo())
        }.getOrDefault(CompatibilityState.Unknown)
        state.update { it.copy(compatibility = compat) }

        val syncSupported = compat !is CompatibilityState.ServerUpdateRequired &&
            compat !is CompatibilityState.AppUpdateRequired &&
            !(compat is CompatibilityState.Degraded && ApiCompatibility.CAP_SYNC_V1 in compat.missingCapabilities)
        if (syncSupported) {
            syncEngine.syncNow()
        }
        val models = runCatching { activeClient.listModels() }.getOrDefault(emptyList())
        val chats = runCatching { activeClient.listChats() }.getOrDefault(emptyList())
        val todos = runCatching { activeClient.listTodos() }.getOrDefault(emptyList())
        val docs = runCatching { activeClient.listDocuments() }.getOrDefault(emptyList())
        val notes = runCatching { activeClient.listNotes() }.getOrDefault(emptyList())
        val firstChat = chats.firstOrNull()?.let { c ->
            runCatching { activeClient.getChat(c.id) }.getOrDefault(c)
        }
        val mergedChats = if (firstChat != null) listOf(firstChat) + chats.drop(1) else chats
        if (todos.isNotEmpty() || notes.isNotEmpty() || docs.isNotEmpty() || mergedChats.isNotEmpty()) {
            syncEngine.seedWorkspace(
                todos = todos.ifEmpty { syncEngine.visibleTodos() },
                notes = notes.ifEmpty { syncEngine.visibleNotes() },
                documents = docs.ifEmpty { syncEngine.visibleDocuments() },
                chats = mergedChats.ifEmpty { syncEngine.visibleChats() },
            )
        }
        val modelName = models.firstOrNull { it.loaded }?.name
            ?: models.firstOrNull()?.name
            ?: state.value.activeModel
        state.update {
            it.copy(
                isBusy = false,
                models = models.ifEmpty { it.models },
                activeModel = modelName,
                chats = mergedChats.ifEmpty { it.chats },
                activeChatId = firstChat?.id ?: it.activeChatId,
                todos = syncEngine.visibleTodos(),
                documents = syncEngine.visibleDocuments(),
                notes = syncEngine.visibleNotes(),
            )
        }
    }

    suspend fun streamLiveMessage(
        activeClient: TonaClient,
        prompt: String,
        state: MutableStateFlow<TonaUiState>,
    ) {
        val chatId = ensureLiveChat(activeClient, prompt, state) ?: return
        val stamp = System.currentTimeMillis().toString()
        val userMsg = ChatMessage(id = "u-$stamp", role = "user", text = prompt)
        val draftMsg = ChatMessage(id = "a-$stamp", role = "assistant", streaming = true)
        state.update { TonaStateReducers.appendMessages(it, chatId, listOf(userMsg, draftMsg)) }
        runCatching {
            activeClient.streamMessage(chatId, prompt) { partial ->
                state.update { TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, partial, true) }
            }
        }.onSuccess { full ->
            state.update { TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, full, false) }
            runCatching { activeClient.getChat(chatId) }.onSuccess { synced ->
                state.update { cur -> cur.copy(chats = cur.chats.map { if (it.id == synced.id) synced else it }) }
            }
        }.onFailure { err ->
            val msg = err.message ?: "Could not reach server."
            state.update { TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, msg, false) }
        }
    }

    private suspend fun ensureLiveChat(
        activeClient: TonaClient,
        prompt: String,
        state: MutableStateFlow<TonaUiState>,
    ): String? {
        state.value.activeChatId?.let { return it }
        return runCatching { activeClient.createChat(prompt.take(48)) }.onSuccess { created ->
            state.update { cur -> cur.copy(chats = listOf(created) + cur.chats, activeChatId = created.id) }
        }.onFailure { err ->
            state.update { it.copy(errorMessage = err.message) }
        }.getOrNull()?.id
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
        state.update { it.copy(isBusy = true) }
        runCatching { activeClient.uploadDocument(filename, bytes) }.onSuccess { doc ->
            state.update {
                it.copy(isBusy = false, documents = listOf(doc) + it.documents, activeTab = MainTab.DOCS, selectedDocFolder = doc.folder)
            }
        }.onFailure {
            syncEngine.queueUpload(filename, mimeType, bytes, suggestedFolder = "Inbox")
            state.update {
                it.copy(
                    isBusy = false,
                    pendingUploads = syncEngine.snapshot.value.pendingUploads,
                    activeTab = MainTab.DOCS,
                    statusBanner = queuedBanner,
                )
            }
        }
    }

    suspend fun signOutRemote(activeClient: TonaClient?, revokeAll: Boolean) {
        if (activeClient != null) {
            if (revokeAll) activeClient.revokeAllSessions() else activeClient.signOut()
        }
    }

    fun buildInitialUiState(
        store: SessionStore,
        syncEngine: SyncEngine,
        keystoreNotice: String,
    ): TonaUiState {
        val saved = store.loadSession()
        val bio = store.isBiometricEnabled()
        val lang = store.loadLanguage()
        val theme = store.loadTheme()
        val keystoreErr = if (store.keystoreUnavailable) keystoreNotice else null
        if (saved == null) {
            return TonaUiState(
                showOnboarding = true,
                biometricEnabled = bio,
                language = lang,
                themeMode = theme,
                syncStatus = syncEngine.status.value,
                errorMessage = keystoreErr,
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
            syncStatus = syncEngine.status.value,
            errorMessage = keystoreErr,
        )
    }
}
