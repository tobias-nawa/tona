// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CancellationException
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
    ): Result<Pair<TonaClient, StoredSession>> = suspendRunCatching {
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

    internal data class PairingConfig(
        val info: ParsedPairingUrl,
        val displayName: String?,
        val qrHint: String,
        val keystoreNotice: String,
        val connectionFailed: String,
        val pairedBannerOf: (String, String) -> String,
    )

    suspend fun completePairing(
        config: PairingConfig,
        store: SessionStore,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
    ): TonaClient? {
        state.update { it.copy(isBusy = true, errorMessage = null, authRevoked = false) }
        val result = pairWithHost(config.info, config.displayName, config.qrHint, store, state)
        return result.fold(
            onSuccess = { (candidate, session) ->
                syncEngine.attachTransport(candidate)
                val persisted = store.saveSessionAsync(session)
                val banner = if (persisted) {
                    config.pairedBannerOf(session.serverName, config.info.hostLabel)
                } else {
                    config.keystoreNotice
                }
                state.update {
                    it.copy(
                        isInitializing = false,
                        isBusy = false,
                        showOnboarding = false,
                        offlineDemo = false,
                        activeTab = MainTab.CHAT,
                        server = ServerProfile(session.serverName, config.info.baseUrl, config.info.hostLabel, config.info.transport),
                        statusBanner = banner,
                    )
                }
                candidate
            },
            onFailure = { err ->
                state.update { it.copy(isBusy = false, errorMessage = err.message ?: config.connectionFailed) }
                null
            },
        )
    }

    suspend fun fetchRemoteSnapshot(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
    ) {
        state.update { it.copy(isBusy = true) }
        try {
            val compat = suspendRunCatching {
                ApiCompatibility.evaluateServerCompatibility(activeClient.fetchServerInfo())
            }.getOrDefault(CompatibilityState.Unknown)
            state.update { it.copy(compatibility = compat) }

            val syncSupported = compat !is CompatibilityState.ServerUpdateRequired &&
                compat !is CompatibilityState.AppUpdateRequired &&
                !(compat is CompatibilityState.Degraded && ApiCompatibility.CAP_SYNC_V1 in compat.missingCapabilities)
            if (syncSupported) {
                syncEngine.syncNow()
            }
            val models = suspendRunCatching { activeClient.listModels() }.getOrDefault(emptyList())
            val chats = suspendRunCatching { activeClient.listChats() }.getOrDefault(emptyList())
            val todos = suspendRunCatching { activeClient.listTodos() }.getOrDefault(emptyList())
            val docs = suspendRunCatching { activeClient.listDocuments() }.getOrDefault(emptyList())
            val notes = suspendRunCatching { activeClient.listNotes() }.getOrDefault(emptyList())
            val firstChat = chats.firstOrNull()?.let { c ->
                suspendRunCatching { activeClient.getChat(c.id) }.getOrDefault(c)
            }
            val mergedChats = if (firstChat != null) listOf(firstChat) + chats.drop(1) else chats
            if (todos.isNotEmpty() || notes.isNotEmpty() || docs.isNotEmpty() || mergedChats.isNotEmpty()) {
                syncEngine.mergeRemoteRefresh(
                    todos = todos,
                    notes = notes,
                    documents = docs,
                    chats = mergedChats,
                )
            }
            val modelName = models.firstOrNull { it.loaded }?.name
                ?: models.firstOrNull()?.name
                ?: state.value.activeModel
            state.update {
                it.copy(
                    models = models.ifEmpty { it.models },
                    activeModel = modelName,
                    chats = mergedChats.ifEmpty { it.chats },
                    activeChatId = firstChat?.id ?: it.activeChatId,
                    todos = syncEngine.visibleTodos(),
                    documents = syncEngine.visibleDocuments(),
                    notes = syncEngine.visibleNotes(),
                )
            }
        } finally {
            state.update { it.copy(isBusy = false) }
        }
    }

    suspend fun streamLiveMessage(
        activeClient: TonaClient,
        prompt: String,
        state: MutableStateFlow<TonaUiState>,
        streamingText: MutableStateFlow<String>,
    ) {
        val chatId = ensureLiveChat(activeClient, prompt, state) ?: return
        val stamp = System.currentTimeMillis().toString()
        val userMsg = ChatMessage(id = "u-$stamp", role = "user", text = prompt)
        val draftMsg = ChatMessage(id = "a-$stamp", role = "assistant", streaming = true)
        streamingText.value = ""
        state.update {
            TonaStateReducers.appendMessages(it, chatId, listOf(userMsg, draftMsg)).copy(isStreaming = true)
        }
        try {
            val full = activeClient.streamMessage(chatId, prompt) { snapshot ->
                streamingText.value = snapshot
            }
            streamingText.value = ""
            state.update {
                TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, full, false).copy(isStreaming = false)
            }
            suspendRunCatching { activeClient.getChat(chatId) }.onSuccess { synced ->
                state.update { cur -> cur.copy(chats = cur.chats.map { if (it.id == synced.id) synced else it }) }
            }
        } catch (err: CancellationException) {
            val partial = streamingText.value
            streamingText.value = ""
            state.update {
                TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, partial, false).copy(isStreaming = false)
            }
            throw err
        } catch (err: Exception) {
            val msg = err.message ?: "Could not reach server."
            streamingText.value = ""
            state.update {
                TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, msg, false).copy(isStreaming = false)
            }
        }
    }

    private suspend fun ensureLiveChat(
        activeClient: TonaClient,
        prompt: String,
        state: MutableStateFlow<TonaUiState>,
    ): String? {
        state.value.activeChatId?.let { return it }
        return suspendRunCatching { activeClient.createChat(prompt.take(48)) }.onSuccess { created ->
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
        try {
            suspendRunCatching { activeClient.uploadDocument(filename, bytes) }.onSuccess { doc ->
                state.update {
                    it.copy(
                        documents = listOf(doc) + it.documents,
                        activeTab = MainTab.DOCS,
                        selectedDocFolder = doc.folder,
                    )
                }
            }.onFailure {
                syncEngine.queueUpload(filename, mimeType, bytes, suggestedFolder = "Inbox")
                state.update {
                    it.copy(
                        pendingUploads = syncEngine.snapshot.value.pendingUploads,
                        activeTab = MainTab.DOCS,
                        statusBanner = queuedBanner,
                    )
                }
            }
        } finally {
            state.update { it.copy(isBusy = false) }
        }
    }

    suspend fun signOutAndClear(
        activeClient: TonaClient?,
        revokeAll: Boolean,
        syncEngine: SyncEngine,
        store: SessionStore,
        state: MutableStateFlow<TonaUiState>,
        banner: String,
    ) {
        if (activeClient != null) {
            suspendRunCatching {
                if (revokeAll) activeClient.revokeAllSessions() else activeClient.signOut()
            }
        }
        syncEngine.clearLocalWorkspace()
        store.clearSessionAsync()
        state.update {
            it.copy(
                isInitializing = false,
                showOnboarding = true,
                offlineDemo = false,
                isStreaming = false,
                chats = emptyList(),
                activeChatId = null,
                todos = emptyList(),
                documents = emptyList(),
                pendingUploads = emptyList(),
                notes = emptyList(),
                searchQuery = "",
                searchHits = emptyList(),
                statusBanner = banner,
            )
        }
    }

    fun applySeededWorkspace(
        state: MutableStateFlow<TonaUiState>,
        syncEngine: SyncEngine,
        offlineDemo: Boolean,
        server: ServerProfile,
    ): Quad<List<TodoItem>, List<NoteItem>, List<DocumentItem>, List<ChatThread>> {
        val chats = DemoRepository.initialChats()
        val todos = DemoRepository.initialTodos()
        val docs = DemoRepository.initialDocuments()
        val notes = DemoRepository.initialNotes()
        state.update {
            it.copy(
                isInitializing = false,
                showOnboarding = false,
                offlineDemo = offlineDemo,
                activeTab = MainTab.CHAT,
                server = server,
                models = DemoRepository.demoModels,
                activeModel = DemoRepository.demoModels.first().name,
                chats = chats,
                activeChatId = chats.firstOrNull()?.id,
                todos = todos,
                documents = docs,
                pendingUploads = syncEngine.snapshot.value.pendingUploads,
                notes = notes,
                errorMessage = null,
            )
        }
        return Quad(todos, notes, docs, chats)
    }

    internal data class Quad<A, B, C, D>(val first: A, val second: B, val third: C, val fourth: D)

    fun buildInitialUiState(
        bootstrap: SessionBootstrap,
        syncEngine: SyncEngine,
        keystoreNotice: String,
    ): TonaUiState {
        val saved = bootstrap.session
        val keystoreErr = if (bootstrap.keystoreUnavailable) keystoreNotice else null
        if (saved == null) {
            return TonaUiState(
                isInitializing = false,
                showOnboarding = true,
                biometricEnabled = bootstrap.biometricEnabled,
                language = bootstrap.language,
                themeMode = bootstrap.themeMode,
                syncStatus = syncEngine.status.value,
                errorMessage = keystoreErr,
            )
        }
        val parsed = PairingUrl.parse(saved.baseUrl)
        val hostLabel = (parsed as? PairingParseResult.Valid)?.value?.hostLabel ?: saved.baseUrl
        return TonaUiState(
            isInitializing = false,
            showOnboarding = false,
            isLocked = bootstrap.biometricEnabled,
            biometricEnabled = bootstrap.biometricEnabled,
            language = bootstrap.language,
            themeMode = bootstrap.themeMode,
            server = ServerProfile(saved.serverName, saved.baseUrl, hostLabel, saved.transport),
            syncStatus = syncEngine.status.value,
            errorMessage = keystoreErr,
        )
    }
}
